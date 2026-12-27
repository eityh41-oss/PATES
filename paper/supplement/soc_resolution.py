"""Tables tab:bins and tab:near: SOC grid resolution and arrival SOC near 0.30.

tab:bins compares the two representative scenarios on different grids, without
junction delays, with mesoscopic SUMO. Its undervoltage columns use the base
synthetic feeders of :mod:`paper.feeders`.
Inputs: ``supplement/soc_grid_runs/``, ``reference/sumo_meso/``,
``feeders/`` and ``supplement/arrival_soc_near_threshold.csv`` (shares per
scenario among vehicles with a station event in mesoscopic SUMO).
"""
from __future__ import annotations

import numpy as np

from paper.common.paths import REPRESENTATIVE, data_file
from paper.common.series import energy_error, first_day, hourly_system_wmape, window_means, wmape
from paper.feeders.events import BASE, LOW_VOLTAGE, compare, place_stations, violations
from paper.feeders.network import Feeder
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

RUNS = {"60": "b60_dt3", "60*": "b60_dt12", "120": "b120_dt3", "300": "b300_dt3"}
#: energy error, H, S15 (percent), PATES and SUMO charging counts.
PAPER = {
    ("I", "60"): (0.141, 1.239, 7.877, 2610.90, 2608),
    ("I", "60*"): (0.168, 1.240, 7.864, 2611.55, 2608),
    ("I", "120"): (0.745, 1.303, 7.901, 2634.20, 2608),
    ("I", "300"): (-0.121, 1.289, 7.774, 2603.59, 2608),
    ("II", "60"): (-0.008, 0.847, 19.772, 7022.14, 7021),
    ("II", "60*"): (0.294, 1.042, 21.449, 7022.67, 7021),
    ("II", "120"): (-0.153, 0.854, 19.771, 7023.02, 7021),
    ("II", "300"): (-0.014, 0.847, 19.770, 7021.62, 7021),
}
#: Undervoltage miss rate and false-alarm share, System II.
PAPER_EVENTS = {"60": (0.245, 0.196), "60*": (0.245, 0.213), "120": (0.245, 0.196),
                "300": (0.245, 0.196)}
#: delta -> median, min, max (two sided), median, min, max (upper), pooled upper.
PAPER_NEAR = {
    ("I", "0.01"): (10.7, 0.0, 28.2, 7.2, 0.0, 19.2, 7.5),
    ("I", "0.02"): (19.6, 0.0, 49.7, 9.5, 0.0, 28.2, 10.3),
    ("I", "0.05"): (51.8, 0.6, 92.7, 24.4, 0.0, 67.5, 23.4),
    ("II", "0.01"): (11.7, 0.0, 30.6, 7.4, 0.0, 19.5, 7.8),
    ("II", "0.02"): (19.4, 0.0, 49.0, 8.8, 0.0, 26.5, 10.0),
    ("II", "0.05"): (52.3, 0.8, 93.0, 24.3, 0.0, 67.3, 23.7),
}


def low_voltage(feeder: Feeder, scenario_id: str, series) -> set:
    """Low-voltage events of one station series on the base synthetic feeders."""
    placement = place_stations(feeder, scenario_id, BASE)
    loads = first_day(*series, 900)
    return violations(feeder, placement, loads, BASE)[0][LOW_VOLTAGE]


def bins_checks() -> list[Check]:
    feeder = Feeder()
    checks = []
    for (system, label), paper in PAPER.items():
        sid = REPRESENTATIVE[system]
        parts = ("supplement", "soc_grid_runs", sid, f"{RUNS[label]}.npz")
        load, dt = inputs.load_series(data_file(*parts))
        ref, ref_dt = inputs.sumo_meso(sid)
        values = (100 * energy_error(load, dt, ref, ref_dt),
                  100 * hourly_system_wmape(load, dt, ref, ref_dt),
                  100 * wmape(window_means(load, dt, 900), window_means(ref, ref_dt, 900)))
        name = f"{system} B={label}"
        checks += check_row(name, paper[:3], values, 3)
        checks.append(Check(f"{name} PATES vehicles", paper[3], inputs.vehicles(*parts)))
        checks.append(Check(f"{name} SUMO vehicles", paper[4],
                            inputs.vehicles("reference", "sumo_meso", f"{sid}.npz"), 0))
        if system == "II":
            reference = low_voltage(feeder, sid, (ref, ref_dt))
            rates = compare(reference, low_voltage(feeder, sid, (load, dt)))
            checks += check_row(f"{name} miss, false", PAPER_EVENTS[label], rates, 3)
    return checks


def near_checks() -> list[Check]:
    rows = inputs.read_csv("supplement", "arrival_soc_near_threshold.csv")
    checks = [Check("scenarios", 200, len(rows), 0)]
    for (system, delta), paper in PAPER_NEAR.items():
        mine = [r for r in rows if r["system"] == system]
        values = []
        for column in (f"frac_pm{delta}", f"frac_above{delta}"):
            share = 100 * np.array([float(r[column]) for r in mine])
            values += [np.median(share), share.min(), share.max()]
        with_event = sum(int(r["n_vehicles"]) for r in mine)
        values.append(100 * sum(int(r[f"n_above{delta}"]) for r in mine) / with_event)
        checks += check_row(f"{system} delta={delta}", paper, values, 1)
    return checks


def main() -> list[Check]:
    checks = bins_checks() + near_checks()
    show("tab:bins and tab:near", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
