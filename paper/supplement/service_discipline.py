"""Table tab:s5: three admission rules at one isolated charging station.

P is the proportional pool of ``pates``, F fluid first-in-first-out and D
whole-vehicle first-in-first-out (:mod:`paper.supplement.fifo_station`).
10 chargers of 120 kW, efficiency 0.95, 60 SOC bins, 3-s step, 10 h. No input
files. Writes ``tab_service_discipline.csv``.
"""
from __future__ import annotations

import csv

import numpy as np

from paper.common.paths import output_file
from paper.common.series import window_means, wmape
from paper.supplement.fifo_station import run_fifo
from paper.supplement.report import Check, check_row, show
from pates._core.closed_loop.station_pool import FluidStationPool
from pates._core.closed_loop.station_service import ServiceSchedule

STEP_S, BINS, PLUGS = 3, 60, 10
PER_MIN = 60 // STEP_S
HORIZON = 10 * 3600 // STEP_S
SERVICE = dict(soc_bins=BINS, trigger_soc=0.3, target_soc=0.8, battery_kwh=84.7,
               plug_power_kw=120.0, efficiency=0.95, dt_s=STEP_S)
#: P/F, F/D, P/D wMAPE (percent) and mean waiting time P minus D (min).
PAPER = {"A": (0.00, 0.00, 0.00, 0.00), "B": (1.31, 0.00, 1.31, -0.16),
         "C": (0.24, 0.41, 0.21, 0.73), "D": (1.43, 0.17, 1.29, -12.71)}


def soc_bin(soc: float) -> int:
    return int(np.clip(round(soc * BINS - 0.5), 0, BINS - 1))


def events(case: str) -> list[tuple[int, int, int]]:
    """``(step, SOC bin, vehicles)`` of one arrival pattern."""
    if case == "A":  # one vehicle every 5 min for 150 min
        rng = np.random.default_rng(1)
        return [(k * 5 * PER_MIN, soc_bin(rng.uniform(0.10, 0.29)), 1) for k in range(30)]
    if case == "B":  # every 1.5 min for 60 min, then every 10 min
        rng = np.random.default_rng(2)
        first = [(int(k * 1.5 * PER_MIN), soc_bin(rng.uniform(0.10, 0.29)), 1) for k in range(40)]
        return first + [(60 * PER_MIN + k * 10 * PER_MIN, soc_bin(rng.uniform(0.10, 0.29)), 1)
                        for k in range(6)]
    if case == "C":  # five vehicles every 5 min for 180 min
        rng = np.random.default_rng(3)
        return [(k * 5 * PER_MIN, soc_bin(rng.uniform(0.02, 0.29)), 1)
                for k in range(36) for _ in range(5)]
    # D: six vehicles a step, low SOC for ten steps, then higher SOC for ten
    low = [(t, soc_bin(s), 2) for t in range(10) for s in (0.03, 0.05, 0.07)]
    return low + [(t, soc_bin(s), 2) for t in range(10, 20) for s in (0.25, 0.27, 0.29)]


def run_pool(arrivals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Power and queue of the proportional pool."""
    pool = FluidStationPool(station_of_path=np.array([0]), plugs=np.array([float(PLUGS)]),
                            **SERVICE)
    for t in range(HORIZON):
        pool.admit(t, arrivals[t][None])
        pool.release(None)
    report = pool.report(HORIZON)
    if report["waiting_mass"] + report["charging_mass"] > 1e-6 * arrivals.sum():
        raise RuntimeError("station not empty at the end of the horizon")
    return (pool.load_curve_by_station(HORIZON).sum(axis=0),
            pool.queue_by_station_curve(HORIZON)[0])


def compare_case(case: str) -> list[float]:
    arrivals = np.zeros((HORIZON, BINS))
    for t, b, vehicles in events(case):
        arrivals[t, b] += vehicles
    schedule = ServiceSchedule(**SERVICE)
    results = {"P": run_pool(arrivals),
               "F": run_fifo(arrivals, PLUGS, schedule, whole_vehicles=False),
               "D": run_fifo(arrivals, PLUGS, schedule, whole_vehicles=True)}
    power = {k: window_means(load, STEP_S, 300) for k, (load, _) in results.items()}
    wait = {k: queue.sum() * STEP_S / 60.0 / arrivals.sum() for k, (_, queue) in results.items()}
    pairs = (("P", "F"), ("F", "D"), ("P", "D"))
    return [100 * wmape(power[a], power[b]) for a, b in pairs] + [wait["P"] - wait["D"]]


def main() -> list[Check]:
    rows = {case: compare_case(case) for case in PAPER}
    with open(output_file("tab_service_discipline.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("case", "pf_wmape_pct", "fd_wmape_pct", "pd_wmape_pct",
                         "wait_p_minus_d_min"))
        writer.writerows((case, *(f"{v:.6f}" for v in row)) for case, row in rows.items())
    checks = []
    for case, paper in PAPER.items():
        checks += check_row(f"case {case} (P/F, F/D, P/D, P-D)", paper, rows[case])
    show("tab:s5", checks)
    return checks


if __name__ == "__main__":
    main()
