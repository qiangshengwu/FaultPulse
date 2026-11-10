#!/usr/bin/env python3
"""把 CWRU 轴承数据集拉到本仓库期望的目录结构。

数据本体不进 git（见 .gitignore），仓库里只保留 `tools/cwru_manifest.json`：
160 个文件的相对路径、字节数与 md5。脚本按清单逐文件从 Zenodo 官方镜像下载并校验，
落到 `dataset.py` 期望的布局：

    Normal Baseline Data/0HP_1797/normal/97.mat
    48k Drive End Bearking Fault Data/Fault Diameter_007/Inner Race/0HP_1797/109.mat
    ...

数据来源：CWRU Bearing Data Center（https://engineering.case.edu/bearingdatacenter/download-data-file），
镜像：Zenodo 10.5281/zenodo.10986655（Normal + 12k 驱动端）、10.5281/zenodo.10987113（12k 风扇端 + 48k 驱动端），
许可：CC-BY-4.0。

常用命令：
    python tools/fetch_cwru_data.py                    # 拉取全部（约 680 MB）
    python tools/fetch_cwru_data.py --verify-only      # 只校验本地是否完整
    python tools/fetch_cwru_data.py --dry-run          # 只打印计划，不下载
    python tools/fetch_cwru_data.py --only "Normal Baseline Data"
    python tools/fetch_cwru_data.py --source-dir D:/downloads/cwru   # 从已有副本/压缩包铺开
    python tools/fetch_cwru_data.py --mirror-base "https://内网镜像/cwru/{name}"

断点续传：未完成的文件保留为 `<name>.part`，下次运行用 HTTP Range 接着下；
已下完并校验通过的文件直接跳过。

网络提示：Zenodo 在国内可能只有几十 KB/s，全量需要数小时。
可以只拉需要的子集（--only），或先用 --source-dir 从已有副本铺开。

退出码：0 全部就绪；1 有缺失或校验失败；接口/网络错误同样返回 1。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MANIFEST_NAME = "cwru_manifest.json"
CHUNK_SIZE = 1 << 20
USER_AGENT = "bearings-cwru-fetch/1.0"
MIRROR_URL = "https://zenodo.org/records/{record}/files/{name}?download=1"


class FetchError(RuntimeError):
    """单个文件无法获取（网络、镜像缺失或内容不一致）。"""


class PermanentFetchError(FetchError):
    """重试没有意义：镜像上没有该文件，或内容与清单不一致。"""


# --------------------------------------------------------------------------- #
# 清单与路径
# --------------------------------------------------------------------------- #
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_manifest() -> Dict[str, Any]:
    path = Path(__file__).resolve().parent / MANIFEST_NAME
    if not path.is_file():
        raise SystemExit(f"找不到清单文件：{path}")
    with path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    files = manifest.get("files") or []
    if not files:
        raise SystemExit(f"清单为空：{path}")
    manifest["files"] = files
    return manifest


def entry_targets(entry: Dict[str, Any], root: Path) -> Path:
    """把清单里的 POSIX 相对路径还原成绝对路径，并确认没有越出数据目录。"""
    parts = entry["path"].split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise FetchError(f"清单路径非法：{entry['path']}")
    target = root.joinpath(*parts).resolve()
    root_resolved = root.resolve()
    if root_resolved != target and root_resolved not in target.parents:
        raise FetchError(f"路径越界：{target}")
    return target


def basename_of(entry: Dict[str, Any]) -> str:
    return entry["path"].rsplit("/", 1)[-1]


# --------------------------------------------------------------------------- #
# 校验
# --------------------------------------------------------------------------- #
def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_existing(path: Path, entry: Dict[str, Any]) -> Optional[str]:
    """返回 None 表示文件就绪；否则返回问题描述。"""
    if not path.is_file():
        return "missing"
    if path.stat().st_size != entry["bytes"]:
        return "size"
    if md5_file(path) != entry["md5"]:
        return "md5"
    return None


def verify(root: Path, entries: List[Dict[str, Any]]) -> Tuple[List[Tuple[str, str]], List[str]]:
    problems: List[Tuple[str, str]] = []
    checked: List[str] = []
    for entry in entries:
        path = entry_targets(entry, root)
        checked.append(entry["path"])
        issue = check_existing(path, entry)
        if issue:
            problems.append((entry["path"], issue))
    return problems, checked


def find_extras(root: Path, entries: List[Dict[str, Any]], roots: List[str]) -> List[Path]:
    """数据目录里存在、但清单未收录的 .mat（多为用户自己的扩展数据，只提示不动）。"""
    expected = {entry["path"] for entry in entries}
    extras: List[Path] = []
    for name in roots:
        base = root / name
        if not base.is_dir():
            continue
        for path in base.rglob("*.mat"):
            rel = path.relative_to(root).as_posix()
            if rel not in expected:
                extras.append(path)
    return extras


# --------------------------------------------------------------------------- #
# 下载
# --------------------------------------------------------------------------- #
def _download_once(url: str, part: Path, expected_bytes: int, timeout: float) -> int:
    """下载到 part；已存在则以已有长度发起 Range 续传。返回文件最终字节数。"""
    offset = part.stat().st_size if part.is_file() else 0
    if offset >= expected_bytes:
        part.unlink()
        offset = 0

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if offset:
        request.add_header("Range", "bytes={}-".format(offset))
    with urllib.request.urlopen(request, timeout=timeout) as response:
        mode = "ab"
        if offset and response.status != 206:
            # 服务端不支持断点，只能整份重来
            offset = 0
            mode = "wb"
        with part.open(mode) as f:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                f.write(chunk)

    size = part.stat().st_size
    if size != expected_bytes:
        raise FetchError(f"已写入 {size} 字节，清单期望 {expected_bytes} 字节")
    return size


def download_entry(
    entry: Dict[str, Any], dest: Path, retries: int, timeout: float, mirror: str
) -> int:
    """下载并校验，成功后原子替换到目标位置；返回文件大小。"""
    url = mirror.format(record=entry["record"], name=basename_of(entry))
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Optional[Exception] = None

    for attempt in range(retries + 1):
        if attempt:
            time.sleep(min(2 ** attempt, 30))
        try:
            size = _download_once(url, part, entry["bytes"], timeout)
            if md5_file(part) != entry["md5"]:
                part.unlink(missing_ok=True)
                raise PermanentFetchError(
                    "md5 与清单不一致（镜像内容异常，可改用 --source-dir 铺开本地副本）"
                )
            os.replace(part, dest)
            return size
        except PermanentFetchError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                part.unlink(missing_ok=True)
                raise PermanentFetchError(f"镜像上不存在该文件（HTTP {exc.code}）：{url}")
            last_error = FetchError(f"HTTP {exc.code}：{url}")
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
            last_error = FetchError(f"网络错误：{exc}")
        except FetchError as exc:
            last_error = exc
    # 保留 .part 供下次续传，只报告失败
    raise FetchError(f"{last_error}（已重试 {retries} 次，可用 .part 续传）")


# --------------------------------------------------------------------------- #
# 本地已有副本（--source-dir）
# --------------------------------------------------------------------------- #
def index_source_dir(source: Path) -> Dict[str, Tuple[str, Path, Optional[str]]]:
    """扫描目录（含 zip 内成员）：文件名 -> (类型, 容器路径, zip 内成员名)。"""
    index: Dict[str, Tuple[str, Path, Optional[str]]] = {}
    for path in sorted(source.rglob("*.mat")):
        if path.is_file():
            index.setdefault(path.name, ("file", path, None))
    for archive in sorted(source.rglob("*.zip")):
        if not archive.is_file():
            continue
        try:
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    if not member.lower().endswith(".mat"):
                        continue
                    index.setdefault(Path(member).name, ("zip", archive, member))
        except zipfile.BadZipFile:
            print(f"跳过损坏的压缩包：{archive}", file=sys.stderr)
    return index


def copy_entry(entry: Dict[str, Any], dest: Path, index: dict) -> str:
    name = basename_of(entry)
    if name not in index:
        raise FetchError(f"本地副本中缺少 {name}")
    kind, container, member = index[name]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        if kind == "file":
            with container.open("rb") as src, part.open("wb") as dst:
                for chunk in iter(lambda: src.read(CHUNK_SIZE), b""):
                    dst.write(chunk)
        else:
            with zipfile.ZipFile(container) as zf, zf.open(member) as src, part.open("wb") as dst:
                for chunk in iter(lambda: src.read(CHUNK_SIZE), b""):
                    dst.write(chunk)
        if part.stat().st_size != entry["bytes"] or md5_file(part) != entry["md5"]:
            raise FetchError(f"{name} 与清单不一致（大小或 md5 不同）")
        os.replace(part, dest)
        return entry["bytes"]
    finally:
        part.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def human_bytes(size: float) -> str:
    """按十进制换算，与文档里的 MB 口径一致。"""
    if size < 1000:
        return f"{int(size)} B"
    for unit in ("KB", "MB", "GB"):
        size /= 1000.0
        if size < 1000 or unit == "GB":
            return f"{size:.1f} {unit}"
    return f"{size:.1f} GB"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按 tools/cwru_manifest.json 拉取 CWRU 轴承数据到本地目录结构",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python tools/fetch_cwru_data.py\n"
            "  python tools/fetch_cwru_data.py --verify-only\n"
            "  python tools/fetch_cwru_data.py --source-dir D:/downloads/cwru\n"
        ),
    )
    parser.add_argument("--data-root", type=Path, default=None,
                        help="数据落盘目录，默认是仓库根目录")
    parser.add_argument("--only", action="append", metavar="ROOT",
                        help="只处理指定数据集目录，可重复")
    parser.add_argument("--source-dir", type=Path, default=None,
                        help="从本地目录/压缩包铺开，不联网")
    parser.add_argument("--verify-only", action="store_true",
                        help="只校验现有文件，不下载")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印需要拉取的文件")
    parser.add_argument("--force", action="store_true",
                        help="即使本地文件已校验通过也重新拉取")
    parser.add_argument("--jobs", type=int, default=4,
                        help="并发下载数，默认 4")
    parser.add_argument("--retries", type=int, default=3,
                        help="单文件重试次数，默认 3")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="单次请求超时秒数，默认 60")
    parser.add_argument("--mirror-base", default=None,
                        metavar="TEMPLATE",
                        help="镜像地址模板，可用 {record} 与 {name}；默认 Zenodo")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

    args = parse_args(argv)
    manifest = load_manifest()
    root = (args.data_root or repo_root()).resolve()
    entries: List[Dict[str, Any]] = manifest["files"]

    known_roots = sorted(manifest.get("expected_files_per_root", {}) or
                         {entry["path"].split("/")[0] for entry in entries})
    if args.only:
        unknown = [name for name in args.only if name not in known_roots]
        if unknown:
            print(f"未知数据集目录：{', '.join(unknown)}", file=sys.stderr)
            print(f"可选：{', '.join(known_roots)}", file=sys.stderr)
            return 2
        entries = [entry for entry in entries if entry["path"].split("/")[0] in args.only]

    selected_roots = sorted({entry["path"].split("/")[0] for entry in entries})
    pending_bytes = sum(entry["bytes"] for entry in entries)
    mirror = args.mirror_base or MIRROR_URL

    print("CWRU 轴承数据集")
    print(f"  来源   {manifest['source_url']}")
    print(f"  镜像   {mirror}")
    print(f"  许可   {manifest['license']}")
    print(f"  目标   {root}")
    print(f"  规模   {len(entries)} 个文件，{human_bytes(pending_bytes)}")
    print()

    if args.verify_only:
        problems, checked = verify(root, entries)
        for path, issue in problems:
            label = {"missing": "缺失", "size": "大小不符", "md5": "校验失败"}[issue]
            print(f"[{label}] {path}")
        extras = find_extras(root, entries, selected_roots)
        for path in extras:
            print(f"[未收录] {path.relative_to(root)}（保留不动）")
        print()
        print(f"校验完成：{len(checked) - len(problems)}/{len(checked)} 就绪")
        if problems:
            print("运行 `python tools/fetch_cwru_data.py` 补齐缺失文件。")
            return 1
        return 0

    # 收集待办
    todo: List[Dict[str, Any]] = []
    ready = 0
    for entry in entries:
        dest = entry_targets(entry, root)
        issue = None if args.force else check_existing(dest, entry)
        if issue is None:
            ready += 1
        else:
            todo.append(entry)

    if args.dry_run:
        print(f"已就绪 {ready} 个，待拉取 {len(todo)} 个（{human_bytes(sum(e['bytes'] for e in todo))}）")
        for entry in todo:
            print(f"  - {entry['path']}  {human_bytes(entry['bytes'])}")
        return 0

    if not todo:
        print(f"全部 {len(entries)} 个文件已就绪（md5 校验通过）。")
        return 0

    source_index: Optional[dict] = None
    if args.source_dir is not None:
        if not args.source_dir.is_dir():
            print(f"本地副本目录不存在：{args.source_dir}", file=sys.stderr)
            return 2
        source_index = index_source_dir(args.source_dir)
        if not source_index:
            print(f"{args.source_dir} 下没有找到 .mat 或 .zip", file=sys.stderr)
            return 2

    total = len(todo)
    done = 0
    failed: List[Tuple[str, str]] = []
    started = time.time()

    def work(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], str, Optional[str], int]:
        dest = entry_targets(entry, root)
        try:
            if source_index is not None:
                copied = copy_entry(entry, dest, source_index)
                return entry, "本地", None, copied
            transferred = download_entry(entry, dest, args.retries, args.timeout, mirror)
            return entry, "下载", None, transferred
        except FetchError as exc:
            return entry, "失败", str(exc), 0

    jobs = max(1, min(args.jobs, total))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(work, entry): entry for entry in todo}
        for future in concurrent.futures.as_completed(futures):
            entry, action, error, transferred = future.result()
            done += 1
            if error is None:
                print(f"[{done}/{total}] {action} {entry['path']} ({human_bytes(entry['bytes'])})", flush=True)
            else:
                failed.append((entry["path"], error))
                print(f"[{done}/{total}] 失败 {entry['path']}：{error}", flush=True)

    elapsed = time.time() - started
    print()
    for name in selected_roots:
        expected = sum(1 for entry in entries if entry["path"].split("/")[0] == name)
        missing = sum(1 for path, _ in failed if path.split("/")[0] == name)
        print(f"  {name}: {expected - missing}/{expected} 就绪")
    if ready:
        print(f"  之前已就绪：{ready} 个")
    print(f"  耗时 {elapsed:.1f}s")

    if failed:
        print()
        print(f"{len(failed)} 个文件未就绪：", file=sys.stderr)
        for path, error in failed:
            print(f"  {path}：{error}", file=sys.stderr)
        print(
            "镜像不可达时可重试；若镜像确实缺少文件，请从官网或网盘取得同名 .mat/.zip，"
            "再用 --source-dir 指向该目录铺开。",
            file=sys.stderr,
        )
        return 1

    print()
    print("数据就绪。下一步可运行：")
    print('  python -m bearing_diag validate --root "48k Drive End Bearking Fault Data"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
