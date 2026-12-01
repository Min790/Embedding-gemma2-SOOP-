"""Entry point for Embedding gemma2 time line GUI application."""

from __future__ import annotations

import multiprocessing
import sys
from pathlib import Path

# Ensure project root is on sys.path even when invoked from another CWD
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import setup_portable_env


def main() -> None:
    multiprocessing.freeze_support()
    setup_portable_env()
    from app.gui import launch_gui

    launch_gui()


if __name__ == "__main__":
    main()
