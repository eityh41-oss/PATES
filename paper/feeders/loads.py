"""Readers for the station data of the feeder study.

Every load file holds 15-min mean grid-side station power in kW over 0-24 h, one
array ``[station, 96]`` per source. SUMO is the reference of the file.
"""
from __future__ import annotations

import csv
from functools import cache

import numpy as np

from paper.common.paths import data_file


@cache
def _station_rows() -> list[dict]:
    with open(data_file("feeders", "stations.csv"), newline="") as f:
        return list(csv.DictReader(f))


def stations(scenario_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates ``[S, 2]`` (m) and installed charging power ``[S]`` (kW)."""
    rows = sorted((r for r in _station_rows() if r["scenario_id"] == scenario_id),
                  key=lambda r: int(r["station_index"]))
    if not rows:
        raise KeyError(f"no stations for {scenario_id}")
    xy = np.array([[float(r["x_m"]), float(r["y_m"])] for r in rows])
    return xy, np.array([float(r["installed_kw"]) for r in rows])


def load_groups(file_name: str) -> dict[tuple[str, ...], np.ndarray]:
    """All arrays of a load file, keyed by the ``__``-separated parts of their names."""
    with np.load(data_file("feeders", file_name)) as z:
        return {tuple(key.split("__")): z[key] for key in z.files}


def base_loads(scenario_id: str) -> dict[str, np.ndarray]:
    """Loads of every source for one representative scenario."""
    with np.load(data_file("feeders", f"loads_base_{scenario_id}.npz")) as z:
        return {key: z[key] for key in z.files}
