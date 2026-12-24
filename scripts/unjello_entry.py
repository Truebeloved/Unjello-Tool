"""Frozen executable entry point for UnJello (supports both GUI double-click and CLI args)."""

from __future__ import annotations

import multiprocessing
import sys

from unjello.cli import main


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main(sys.argv[1:]))
