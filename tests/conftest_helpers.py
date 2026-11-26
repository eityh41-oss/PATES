"""Shared helpers for the PATES test suite."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
ROAD = ROOT / "config/examples/pates_closed_loop.yaml"
STATIONS = ROOT / "config/examples/pates_closed_loop_stations.json"
SCENARIO = "closed_loop_demo"


def road() -> dict:
    """A fresh copy of the example road config."""
    return yaml.safe_load(ROAD.read_text())


def stations() -> dict:
    """A fresh copy of the example station config (schema v2)."""
    return json.loads(STATIONS.read_text())


def two_link_road(*, arrival_soc=0.25, rate=0.0, bins=10, dt_minutes=1.0, extra=None) -> dict:
    """One path l1 -> l2 with a station that can sit on l1."""
    cfg = {
        "energy": {"omega": [4.23e-7, -6.44e-5, 2.59e-3, -3.60e-3, 4.03e-2],
                   "L_max_km": 150.0, "v_floor_kmh": 1.0, "v_valid_max_kmh": 60.0},
        "numerics": {"dt_minutes": dt_minutes, "num_soc_bins": bins},
        "fd_default": {"vf": 60.0, "capacity": 1800.0, "kc": 30.0, "kj": 150.0},
        "observables": {"low_soc_threshold": 0.3},
        "scenarios": {"s": {
            "horizon_minutes": 10, "arrival_soc": arrival_soc,
            "network": {
                "links": [{"id": "l1", "from": "a", "to": "b", "length_km": 1.0, "lanes": 1},
                          {"id": "l2", "from": "b", "to": "c", "length_km": 1.0, "lanes": 1}],
                "paths": [{"id": "p", "links": ["l1", "l2"], "proportion": 1.0}],
                "arrivals": {"l1": rate}}}},
    }
    if extra:
        cfg["scenarios"]["s"].update(copy.deepcopy(extra))
    return cfg


def two_link_stations(*, trigger=0.3, target=0.35, plugs=100, power=60.0, eff=1.0) -> dict:
    return {
        "schema": "pates/station_config/v2",
        "stations": [{"station_index": 0, "plugs": plugs}],
        "paths": [{"path_id": "p", "charge_link_id": "l1", "station_index": 0}],
        "service": {"trigger_soc": trigger, "target_soc": target, "battery_kwh": 60.0,
                    "plug_power_kw": power, "efficiency": eff},
    }
