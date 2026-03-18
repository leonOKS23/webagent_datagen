#!/usr/bin/env python3
"""Convenience launcher from repository root."""

from __future__ import annotations

import runpy
from pathlib import Path

TARGET = Path(__file__).resolve().parent.parent / "webdatagen" / "scripts" / "serve_local.py"
runpy.run_path(str(TARGET), run_name="__main__")
