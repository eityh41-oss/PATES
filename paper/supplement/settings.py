"""Tables tab:settings and tab:small, and the text around them.

tab:settings compares three settings with the 154 valid microscopic SUMO runs:
300 bins and 3-s step without and with junction delays, and the performance
setting (60 bins, 12 s, delays). Without delays in System I the first two are
the same run. tab:small varies bins and step on three System I scenarios.
Inputs: ``supplement/high_accuracy_hourly.csv``, ``supplement/variant_totals.csv``,
``supplement/coarse_settings_dev.csv``, ``results/pates/`` and ``reference/``.
"""
from __future__ import annotations

from functools import cache

import numpy as np

from paper.common.paths import system_of
from paper.common.series import energy_kwh, first_day, hourly_system_wmape, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

SETTINGS = ("delay off", "delay on", "performance")
SMALL = ("fine528-v2-01-15", "fine528-v2-01-07", "fine528-v2-05-03")


@cache
def high_accuracy() -> dict[tuple[str, str], tuple[float, np.ndarray]]:
    """``(scenario, setting)`` -> energy (kWh) and hourly system power (kW)."""
    return {(r["scenario_id"], r["setting"]):
            (float(r["energy_kwh"]), np.array([float(r[f"h{h:02d}_kw"]) for h in range(24)]))
            for r in inputs.read_csv("supplement", "high_accuracy_hourly.csv")}


@cache
def errors(sid: str, setting: str) -> tuple[float, float]:
    """Hourly system wMAPE and absolute energy error (%) against microscopic SUMO."""
    ref, ref_dt = inputs.sumo_micro(sid)
    ref_energy = energy_kwh(ref, ref_dt)
    if setting == "performance":
        load, dt = inputs.pates(sid)
        h, energy = hourly_system_wmape(load, dt, ref, ref_dt), energy_kwh(load, dt)
    else:
        delay = setting == "delay on" and system_of(sid) == "II"
        energy, hourly = high_accuracy()[sid, "B300_dt3_delay" if delay
                                         else "B300_dt3_no_delay"]
        h = wmape(hourly[None], first_day(ref, ref_dt, 3600).sum(0, keepdims=True))
    return 100 * h, 100 * abs(energy - ref_energy) / ref_energy


@cache
def tap_error(sid: str) -> float:
    ref, ref_dt = inputs.sumo_micro(sid)
    return 100 * wmape(inputs.tap_ue_grid(sid)[None],
                       first_day(ref, ref_dt, 3600).sum(0, keepdims=True))


def settings_checks() -> list[Check]:
    valid = inputs.valid_scenarios()
    groups = {"I": [s for s in valid if system_of(s) == "I"],
              "II": [s for s in valid if system_of(s) == "II"], "all": valid}
    checks = []
    for name, paper in (("I", (1.60, 1.60, 1.89)), ("II", (2.17, 2.15, 1.12)),
                        ("all", (1.74, 1.74, 1.46))):
        checks += check_row(f"median H, {name}", paper,
                            [np.median([errors(s, x)[0] for s in groups[name]]) for x in SETTINGS])
    checks += check_row("median |energy error|, all", (0.49, 0.49, 0.42),
                        [np.median([errors(s, x)[1] for s in valid]) for x in SETTINGS])
    for setting, paper in zip(SETTINGS, (154, 154, 152), strict=True):
        wins = sum(errors(s, setting)[0] < tap_error(s) for s in valid)
        checks.append(Check(f"lower H than TAP-UE, {setting}", paper, wins, 0))
    large = [s for s in groups["I"] if errors(s, "performance")[1] > 5]
    energies = [energy_kwh(*inputs.sumo_micro(s)) / 1000 for s in large]
    return [*checks,
            Check("System I valid scenarios", 94, len(groups["I"]), 0),
            Check("|energy error| > 5%, performance", 11, len(large), 0),
            Check("|energy error| > 5%, high accuracy", 0,
                  sum(errors(s, "delay off")[1] > 5 for s in groups["I"]), 0),
            Check("of these, below 30 MWh", 10, sum(e < 30 for e in energies), 0),
            Check("largest energy of the 11 (MWh)", 47.3, max(energies), 1)]


def small_checks() -> list[Check]:
    totals = inputs.variant_totals()

    def run(sid, setting):
        return totals["small", sid, "", "pates", setting]

    checks, changes = [], {}
    for sid, paper in zip(SMALL, ((57, 31.74, -1.84, 29.80, 1.291, 1.006),
                                  (71, 39.74, -2.57, 37.45, 1.367, 1.005),
                                  (2604, 0.26, -0.01, 0.29, 1.003, 1.000)), strict=True):
        energy, count = run(sid, "B300_dt3s")
        change = [100 * (run(sid, s)[0] / energy - 1)
                  for s in ("B60_dt3s", "B300_dt12s", "B60_dt12s")]
        ratios = {s: (run(sid, s)[1] / count, run(sid, s)[0] / energy / (run(sid, s)[1] / count))
                  for s in ("B60_dt3s", "B60_dt12s")}
        changes[sid] = (change, ratios)
        name = f"N0={paper[0]}"
        checks.append(Check(name, paper[0], count, 0))
        checks += check_row(f"{name} energy change", paper[1:4], change)
        checks += check_row(f"{name} ratios", paper[4:], ratios["B60_dt12s"], 3)
    for sid, paper in zip(SMALL[:2], (-3.6, -4.3), strict=True):
        ref_energy = energy_kwh(*inputs.sumo_micro(sid))
        checks.append(Check(f"300-bin energy error vs microscopic, {sid}", paper,
                            100 * (run(sid, "B300_dt3s")[0] / ref_energy - 1), 1))
    two = [r for s in SMALL[:2] for r in changes[s][1].values()]  # both road steps
    return [*checks,
            Check("count increase, low (%)", 29, 100 * (min(c for c, _ in two) - 1), 0),
            Check("count increase, high (%)", 39, 100 * (max(c for c, _ in two) - 1), 0),
            Check("energy per vehicle within (%)", 0.6,
                  100 * max(abs(e - 1) for _, e in two), 1, "<="),
            Check("large case energy change below (%)", 0.3,
                  max(abs(x) for x in changes[SMALL[2]][0]), 1, "<=")]


def coarse_checks() -> list[Check]:
    rows = inputs.read_csv("supplement", "coarse_settings_dev.csv")
    speedups = [float(r["speedup_vs_12s_60"]) for r in rows
                if (r["road_step_s"], r["soc_bins"]) != ("12", "60")]
    return [Check("coarse settings, smallest speedup", 1.8, min(speedups), 1),
            Check("coarse settings, largest speedup", 9.2, max(speedups), 1)]


def main() -> list[Check]:
    checks = settings_checks() + small_checks() + coarse_checks()
    show("tab:settings, tab:small and text", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
