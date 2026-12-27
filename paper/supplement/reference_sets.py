"""Table tab:micro and "Reference Choice and Sensitivity Sets".

Inputs: ``results/pates/``, ``reference/`` (microscopic and mesoscopic SUMO,
TAP-UE and the run status list).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from paper.common.paths import system_of
from paper.common.series import energy_error, first_day, hourly_system_wmape, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

#: n, then median and 95th percentile of H, |energy error|, S15, S60.
PAPER = {
    ("I", "PATES"): (100, 1.98, 13.54, 0.93, 12.06, 14.87, 42.66, 5.95, 23.90),
    ("II", "PATES"): (61, 1.14, 5.48, 0.27, 3.95, 17.68, 54.35, 7.18, 29.71),
    ("I", "TAP-UE"): (100, 8.24, 19.22, None, None, None, None, 19.85, 33.70),
    ("II", "TAP-UE"): (61, 11.42, 28.35, None, None, None, None, 29.06, 45.30),
    ("I", "Meso"): (100, 0.96, 9.64, 0.93, 6.29, 1.44, 11.98, 1.10, 11.03),
    ("II", "Meso"): (61, 2.25, 16.91, 2.32, 16.93, 5.31, 21.90, 2.94, 17.96),
}
MODELS = {"PATES": inputs.pates, "Meso": inputs.sumo_meso}
COLUMNS = ("H", "energy", "S15", "S60")


def metrics(sid: str, model: str) -> dict[str, float]:
    """Errors against microscopic SUMO in percent."""
    ref, ref_dt = inputs.sumo_micro(sid)
    if model == "TAP-UE":
        tap, tap_dt = inputs.tap_ue(sid)
        hourly = first_day(ref, ref_dt, 3600)
        return {"H": 100 * wmape(inputs.tap_ue_grid(sid)[None], hourly.sum(0, keepdims=True)),
                "S60": 100 * wmape(first_day(tap, tap_dt, 3600), hourly)}
    load, dt = MODELS[model](sid)
    out = {"H": 100 * hourly_system_wmape(load, dt, ref, ref_dt),
           "energy": 100 * abs(energy_error(load, dt, ref, ref_dt))}
    for name, window in (("S15", 900), ("S60", 3600)):
        out[name] = 100 * wmape(first_day(load, dt, window), first_day(ref, ref_dt, window))
    return out


def table_checks(results: dict) -> list[Check]:
    checks = []
    for (system, model), paper in PAPER.items():
        rows = [m for (s, name), m in results.items() if name == model and system_of(s) == system]
        checks.append(Check(f"{system} {model} n", paper[0], len(rows), 0))
        for i, column in enumerate(COLUMNS):
            expected = paper[1 + 2 * i:3 + 2 * i]
            if expected[0] is None:
                continue
            values = [r[column] for r in rows]
            checks += check_row(f"{system} {model} {column}", expected,
                                [np.median(values), np.percentile(values, 95)])
    return checks


def text_checks(results: dict) -> list[Check]:
    all_output = inputs.scenarios_with_output()
    status = Counter((r["system"], r["outcome"]) for r in inputs.micro_status().values())
    outcomes = Counter(outcome for (_, outcome), n in status.items() for _ in range(n))

    def median_h(sids, model):
        return float(np.median([results[s, model]["H"] for s in sids]))

    def wins(sids):
        return sum(results[s, "PATES"]["H"] < results[s, "TAP-UE"]["H"] for s in sids)

    extended = inputs.valid_scenarios() + inputs.stopped_scenarios()
    return [Check("microscopic runs", 200, sum(outcomes.values()), 0),
            Check("drained", 154, outcomes["drained"], 0),
            Check("drained, System I", 94, status["I", "drained"], 0),
            Check("drained, System II", 60, status["II", "drained"], 0),
            Check("deadlocked", 5, outcomes["deadlock_time_limit"], 0),
            Check("failed numerically", 2, outcomes["numerical_failure"], 0),
            Check("stopped by teleports", 39, outcomes["stopped_collision_teleport"], 0),
            Check("161 runs: PATES median H", 1.56, median_h(all_output, "PATES")),
            Check("161 runs: TAP-UE median H", 9.47, median_h(all_output, "TAP-UE")),
            Check("161 runs: PATES lower", 158, wins(all_output), 0),
            Check("193 runs: count", 193, len(extended), 0),
            Check("193 runs: PATES median H", 1.34, median_h(extended, "PATES")),
            Check("193 runs: TAP-UE median H", 9.44, median_h(extended, "TAP-UE")),
            Check("193 runs: PATES lower", 191, wins(extended), 0)]


def main() -> list[Check]:
    all_output = inputs.scenarios_with_output()
    stopped = inputs.stopped_scenarios()
    results = {(s, m): metrics(s, m) for m in ("PATES", "TAP-UE", "Meso") for s in all_output}
    checks = table_checks(results)
    results.update({(s, m): metrics(s, m) for m in ("PATES", "TAP-UE") for s in stopped})
    checks += text_checks(results)
    show("tab:micro and reference sets", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
