"""Thin console-script entry points (declared in pyproject [project.scripts]).

These just delegate to the standalone scripts so the package is installable and
the scripts remain runnable directly with `python scripts/...`.
"""
from __future__ import annotations

import runpy
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def collect_main() -> None:
    runpy.run_path(str(_SCRIPTS / "collect_images.py"), run_name="__main__")


def prepare_main() -> None:
    runpy.run_path(str(_SCRIPTS / "prepare_dataset.py"), run_name="__main__")
