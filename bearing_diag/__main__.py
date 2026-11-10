"""``python -m bearing_diag`` 入口（转发到 `bearing_diag.cli.main`）。"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
