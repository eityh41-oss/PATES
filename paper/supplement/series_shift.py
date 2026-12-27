"""Table tab:shift: hourly system wMAPE after shifting PATES one 12-s step.

Inputs: ``results/pates/`` (12-s total station power) and
``reference/sumo_micro/`` for the 154 valid scenarios.
"""
from __future__ import annotations

import numpy as np

from paper.common.paths import REPRESENTATIVE, data_file, system_of
from paper.common.series import hourly_system_wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show


def recorded_and_shifted(sid: str) -> tuple[float, float]:
    ref, ref_dt = inputs.sumo_micro(sid)
    with np.load(data_file("results", "pates", f"{sid}.npz")) as z:
        total = np.asarray(z["system_load_kw_12s"], float).reshape(1, -1)
    later = np.concatenate([np.zeros((1, 1)), total], axis=1)
    return tuple(100 * hourly_system_wmape(x, 12.0, ref, ref_dt) for x in (total, later))


def main() -> list[Check]:
    values = {sid: recorded_and_shifted(sid) for sid in inputs.valid_scenarios()}
    by_system = {s: np.array([v for sid, v in values.items() if system_of(sid) == s])
                 for s in ("I", "II")}
    checks = [Check("valid scenarios, I", 94, len(by_system["I"]), 0),
              Check("valid scenarios, II", 60, len(by_system["II"]), 0)]
    for system, paper in (("I", (1.890, 1.922)), ("II", (1.120, 1.138))):
        checks += check_row(f"System {system} median", paper,
                            np.median(by_system[system], axis=0), 3)
    for system, paper in (("I", (1.328, 1.286)), ("II", (0.990, 1.008))):
        checks += check_row(f"System {system} representative", paper,
                            values[REPRESENTATIVE[system]], 3)
    change = {s: np.abs(v[:, 1] - v[:, 0]) for s, v in by_system.items()}
    checks += [Check("median absolute change, I", 0.016, float(np.median(change["I"])), 3),
               Check("median absolute change, II", 0.022, float(np.median(change["II"])), 3),
               Check("largest absolute change", 0.127,
                     float(max(change["I"].max(), change["II"].max())), 3)]
    show("tab:shift and text", checks)
    return checks


if __name__ == "__main__":
    main()
