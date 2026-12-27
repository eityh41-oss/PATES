"""Where the paper data lives.

The data archive is unpacked into ``paper/data``; set ``PATES_PAPER_DATA`` to use
another directory. New figures and tables go to ``paper/output``.
"""
from __future__ import annotations

import os
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PATES_PAPER_DATA", PAPER / "data"))
OUTPUT = Path(os.environ.get("PATES_PAPER_OUTPUT", PAPER / "output"))

#: The two scenarios shown in detail in the paper.
REPRESENTATIVE = {"I": "fine528-v2-05-03", "II": "nanjing1099-v2-04-09"}


def system_of(scenario_id: str) -> str:
    """``"I"`` or ``"II"`` for a scenario id."""
    if scenario_id.startswith("fine528"):
        return "I"
    if scenario_id.startswith("nanjing1099"):
        return "II"
    raise ValueError(f"unknown scenario id {scenario_id!r}")


def data_file(*parts: str) -> Path:
    """Path of a data file; a missing one gives a hint instead of a bare error."""
    path = DATA.joinpath(*parts)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; unpack the paper data archive into {DATA} "
                                "(see paper/README.md)")
    return path


def output_file(*parts: str) -> Path:
    """Path of an output file; its directory is created."""
    path = OUTPUT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
