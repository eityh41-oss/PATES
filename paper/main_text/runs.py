"""Readers for the reference runs, the TAP-UE results and the archived PATES runs."""
from __future__ import annotations

import csv

import numpy as np

from paper.common.paths import data_file
from paper.common.series import load_series


def reference_status() -> list[dict]:
    """One row per scenario of ``reference/sumo_micro_status.csv``."""
    with open(data_file("reference", "sumo_micro_status.csv"), newline="") as f:
        return list(csv.DictReader(f))


def valid_scenarios() -> list[tuple[str, str]]:
    """``(scenario id, system)`` of the runs that drained without vehicle teleports."""
    return [(r["scenario_id"], r["system"]) for r in reference_status()
            if int(r["valid_reference"])]


def sumo(scenario_id: str) -> tuple[np.ndarray, float]:
    """Station load ``[S, T]`` (kW) and interval (s) of the microscopic reference."""
    return load_series(data_file("reference", "sumo_micro", f"{scenario_id}.npz"))


def sumo_extra(scenario_id: str, name: str) -> np.ndarray:
    with np.load(data_file("reference", "sumo_micro", f"{scenario_id}.npz")) as z:
        return np.asarray(z[name], float)


def pates(scenario_id: str) -> tuple[np.ndarray, float]:
    """Station load ``[S, T]`` (kW, 5-min means) of the archived PATES run."""
    return load_series(data_file("results", "pates", f"{scenario_id}.npz"))


def pates_system(scenario_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Total charging power (kW) and queued vehicle equivalents in 12-s steps."""
    with np.load(data_file("results", "pates", f"{scenario_id}.npz")) as z:
        return (np.asarray(z["system_load_kw_12s"], float),
                np.asarray(z["system_queue_veh_12s"], float))


def tap_hourly_kw(scenario_id: str) -> np.ndarray:
    """TAP-UE total charging power in each of the 24 hours (kW)."""
    with np.load(data_file("reference", "tap_ue", f"{scenario_id}.npz")) as z:
        return np.asarray(z["grid_power_kw"], float)
