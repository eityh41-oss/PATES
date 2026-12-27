"""Table tab:local: station-level accuracy over the 161 runs with output.

wMAPE pools absolute errors over stations and time before dividing by the total
reference power; "24 h" limits it to the first day. Peaks are 15-min means of
stations supplying at least 1% of the microscopic SUMO energy.
Inputs: ``results/pates/``, ``reference/sumo_micro/``, ``reference/tap_ue/``.
"""
from __future__ import annotations

import numpy as np

from paper.common.paths import system_of
from paper.common.series import first_day, window_means, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

#: (median, 95th percentile) for System I, then System II.
PAPER = {
    "PATES, 15 min": (14.90, 42.85, 17.70, 54.44),
    "PATES, 60 min": (6.06, 24.08, 7.31, 29.80),
    "PATES, 60 min (24 h)": (5.95, 23.90, 7.18, 29.71),
    "TAP-UE, 60 min (24 h)": (19.85, 33.70, 29.06, 45.30),
    "Peak, signed median": (-6.50, -0.58, -2.68, -0.08),
    "Peak, absolute 95th": (18.06, 35.39, 18.77, 39.25),
}


def scenario_metrics(sid: str) -> dict[str, float]:
    load, dt = inputs.pates(sid)
    ref, ref_dt = inputs.sumo_micro(sid)
    tap, tap_dt = inputs.tap_ue(sid)
    out = {}
    for name, window in (("15 min", 900), ("60 min", 3600)):
        out[f"PATES, {name}"] = wmape(window_means(load, dt, window),
                                      window_means(ref, ref_dt, window))
    for label, series in (("PATES", (load, dt)), ("TAP-UE", (tap, tap_dt))):
        out[f"{label}, 60 min (24 h)"] = wmape(first_day(*series, 3600),
                                               first_day(ref, ref_dt, 3600))
    model, truth = window_means(load, dt, 900), window_means(ref, ref_dt, 900)
    energy = ref.sum(axis=1)
    keep = energy >= 0.01 * energy.sum()
    relative = (model.max(axis=1)[keep] - truth.max(axis=1)[keep]) / truth.max(axis=1)[keep]
    out["Peak, signed median"] = float(np.median(relative))
    out["Peak, absolute 95th"] = float(np.percentile(np.abs(relative), 95))
    return {k: 100 * v for k, v in out.items()}


def main() -> list[Check]:
    metrics = {sid: scenario_metrics(sid) for sid in inputs.scenarios_with_output()}
    checks = []
    for system, n in (("I", 100), ("II", 61)):
        count = sum(system_of(s) == system for s in metrics)
        checks.append(Check(f"runs, System {system}", n, count, 0))
    for name, paper in PAPER.items():
        row = []
        for system in ("I", "II"):
            values = [m[name] for s, m in metrics.items() if system_of(s) == system]
            row += [np.median(values), np.percentile(values, 95)]
        checks += check_row(name, paper, row)
    show("tab:local (columns: I median, I 95th, II median, II 95th)", checks)
    return checks


if __name__ == "__main__":
    main()
