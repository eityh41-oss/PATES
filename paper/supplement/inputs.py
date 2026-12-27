"""Readers of the station series and tables used by the supplement scripts.

A series is ``(load_kw [S, T], epoch_s)`` as in :mod:`paper.common.series`.
"""
from __future__ import annotations

import csv
from functools import cache

import numpy as np

from paper.common.paths import data_file
from paper.common.series import load_series

DRAINED = "drained"


def read_csv(*parts: str) -> list[dict]:
    """Rows of a CSV file of the data archive."""
    with open(data_file(*parts), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def supplement_series(*parts: str):
    """A station series stored for the supplement."""
    return load_series(data_file("supplement", *parts))


def vehicles(*parts: str) -> float:
    """Vehicles that entered a station, summed over stations and time."""
    with np.load(data_file(*parts)) as z:
        return float(np.asarray(z["arrivals_veh"], float).sum())


def pates(scenario_id: str):
    """PATES, performance setting."""
    return load_series(data_file("results", "pates", f"{scenario_id}.npz"))


def sumo_meso(scenario_id: str):
    """Mesoscopic SUMO."""
    return load_series(data_file("reference", "sumo_meso", f"{scenario_id}.npz"))


@cache
def micro_status() -> dict[str, dict]:
    """Outcome of every microscopic SUMO run, by scenario."""
    return {row["scenario_id"]: row for row in read_csv("reference", "sumo_micro_status.csv")}


def micro_path(scenario_id: str):
    """File of the microscopic reference (the rerun for stopped scenarios)."""
    folder = micro_status()[scenario_id]["series"]
    return data_file("reference", folder, f"{scenario_id}.npz")


def sumo_micro(scenario_id: str):
    """Microscopic SUMO."""
    return load_series(micro_path(scenario_id))


def scenarios_with_output() -> list[str]:
    """The 161 scenarios whose first microscopic run left output."""
    return sorted(s for s, row in micro_status().items() if row["series"] == "sumo_micro")


def valid_scenarios() -> list[str]:
    """The 154 microscopic runs that drained without a logged teleport."""
    return [s for s in scenarios_with_output() if micro_status()[s]["valid_reference"] == "1"]


def stopped_scenarios() -> list[str]:
    """The 39 runs stopped by collision teleports and rerun without the check."""
    return sorted(s for s, row in micro_status().items()
                  if row["series"] == "sumo_micro_teleport")


def tap_ue(scenario_id: str):
    """TAP-UE station power, one value per station and hour of the day."""
    with np.load(data_file("reference", "tap_ue", f"{scenario_id}.npz")) as z:
        return np.asarray(z["station_power_kw"], float), 3600.0


def tap_ue_grid(scenario_id: str) -> np.ndarray:
    """TAP-UE total charging power per hour."""
    with np.load(data_file("reference", "tap_ue", f"{scenario_id}.npz")) as z:
        return np.asarray(z["grid_power_kw"], float)


@cache
def variant_totals() -> dict[tuple, tuple[float, float]]:
    """``(experiment, scenario, width, variant, setting)`` -> (energy kWh, vehicles)."""
    return {(r["experiment"], r["scenario_id"], r["width"], r["variant"], r["setting"]):
            (float(r["energy_kwh"]), float(r["charging_veh"]))
            for r in read_csv("supplement", "variant_totals.csv")}
