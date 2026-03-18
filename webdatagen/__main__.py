from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INNER = ROOT / "webdatagen"

pkg = sys.modules.get("webdatagen")
if pkg is not None and hasattr(pkg, "__path__"):
	pkg_paths = list(pkg.__path__)  # type: ignore[attr-defined]
	if str(INNER) not in pkg_paths:
		pkg.__path__.append(str(INNER))  # type: ignore[attr-defined]

TARGET = INNER / "__main__.py"
runpy.run_path(str(TARGET), run_name="__main__")
