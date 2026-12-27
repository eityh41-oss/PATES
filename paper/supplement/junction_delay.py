"""Sec. "Junction Turn Delay": movements, speed error and step cost.

Movement delays are built with :func:`pates.turn_delays_from_sumo_net`. The
speed wMAPE covers the development scenario (System II), weighted by SUMO
vehicle-hours over link-intervals in use.
Inputs: ``supplement/junction/`` (the System II network reduced to lengths,
speeds and connections; 5-min link results of microscopic SUMO and of PATES
with and without delays; interleaved step times) and one System II
``scenarios/<id>/road.json``.
"""
from __future__ import annotations

import gzip
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from paper.common.paths import REPRESENTATIVE, data_file
from paper.supplement import inputs
from paper.supplement.report import Check, show
from pates import turn_delays_from_sumo_net


def movement_checks() -> list[Check]:
    road = json.loads(data_file("scenarios", REPRESENTATIVE["II"], "road.json")
                      .read_text(encoding="utf-8"))
    network = next(iter(road["scenarios"].values()))["network"]
    text = gzip.decompress(data_file("supplement", "junction",
                                     "system2_movements.net.xml.gz").read_bytes())
    root = ET.fromstring(text)
    # The road links are numbered in the order of the network file's edges.
    edges = [e.get("id") for e in root.findall("edge") if e.get("function") != "internal"]
    mapping = {row["id"]: edge for row, edge in zip(network["links"], edges, strict=False)}
    with tempfile.TemporaryDirectory() as folder:
        net = Path(folder) / "net.net.xml"
        net.write_bytes(text)
        rows = turn_delays_from_sumo_net(net, network["links"], mapping)
    delays = np.array([r["delay_s"] for r in rows])
    stored = {(r["from"], r["to"]): r["delay_s"] for r in network["turn_delays"]}
    built = {(r["from"], r["to"]): r["delay_s"] for r in rows}
    gap = max(abs(built.get(k, 0.0) - v) for k, v in stored.items())
    print(f"movements with a positive delay: {delays.size}; largest difference from the "
          f"{len(stored)} delays stored in the scenario: {gap:.1e} s")
    return [Check("movements with a delay", 1551, delays.size, 0),
            Check("mean delay of these movements (s)", 5.7, float(delays.mean()), 1)]


def speed_wmape(data, key: str) -> float:
    """Link speed wMAPE (%) over link-intervals with traffic in either model."""
    vehicle_h = np.asarray(data["sumo_vehicle_s"], float) / 3600.0
    ref = np.asarray(data["sumo_speed_kmh"], float)
    occupancy_h = np.asarray(data[f"{key}_occupancy_veh"], float) * 300.0 / 3600.0
    speed = np.asarray(data[f"{key}_speed_kmh"], float)
    active = ((vehicle_h * 3600 > 1e-12) | (occupancy_h * 3600 > 1e-12)) & np.isfinite(ref)
    error = np.where(active, np.abs(speed - ref), 0.0)
    return float(100 * (error * vehicle_h).sum() / (np.where(active, ref, 0.0) * vehicle_h).sum())


def speed_and_cost_checks() -> list[Check]:
    with np.load(data_file("supplement", "junction", "dev_links.npz")) as data:
        without, with_delay = (speed_wmape(data, k) for k in ("pates_no_delay", "pates_delay"))
    rows = inputs.read_csv("supplement", "junction", "step_time_interleaved.csv")
    median = {k: np.median([float(r[k]) for r in rows])
              for k in ("previous_engine_ms", "delay_on_ms")}
    cost = 100 * (median["delay_on_ms"] / median["previous_engine_ms"] - 1)
    return [Check("speed wMAPE without delay (%)", 22.5, without, 1),
            Check("speed wMAPE with delay (%)", 16.0, with_delay, 1),
            Check("step time increase (%)", 1.8, float(cost), 1)]


def main() -> list[Check]:
    checks = movement_checks() + speed_and_cost_checks()
    show("junction turn delay", checks)
    return checks


if __name__ == "__main__":
    main()
