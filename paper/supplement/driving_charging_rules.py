"""Table tab:s1: alternative driving and charging rules, representative scenarios.

W1 uses a fixed speed of 40 km/h for energy use, W2 also admits every arrival
below the target SOC, W3 also charges to full. Reference: microscopic SUMO.
Inputs: ``supplement/representative/`` and ``reference/sumo_micro/``.
"""
from __future__ import annotations

from paper.common.paths import REPRESENTATIVE
from paper.common.series import energy_error, hourly_system_wmape, window_means, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

RULES = {"W1": "fixed-speed", "W2": "divert-all", "W3": "divert-all-full"}
#: H, S_h, S_5, E, N.
PAPER = {("I", "W1"): (1.58, 3.99, 10.01, -1.01, -0.67),
         ("I", "W2"): (14.87, 15.80, 19.40, 14.82, 18.84),
         ("I", "W3"): (51.10, 51.42, 52.10, 51.40, 18.84),
         ("II", "W1"): (0.98, 6.40, 26.76, -0.08, 0.01),
         ("II", "W2"): (1.00, 6.46, 26.79, -0.04, 0.13),
         ("II", "W3"): (30.57, 31.58, 42.33, 31.10, 0.13)}


def row(system: str, rule: str) -> list[float]:
    sid = REPRESENTATIVE[system]
    parts = ("supplement", "representative", sid, f"{RULES[rule]}.npz")
    load, dt = inputs.supplement_series(*parts[1:])
    ref, ref_dt = inputs.sumo_micro(sid)
    ref_count = inputs.vehicles("reference", "sumo_micro", f"{sid}.npz")
    stations = [wmape(window_means(load, dt, w), window_means(ref, ref_dt, w))
                for w in (3600, 300)]
    values = [hourly_system_wmape(load, dt, ref, ref_dt), *stations,
              energy_error(load, dt, ref, ref_dt),
              (inputs.vehicles(*parts) - ref_count) / ref_count]
    return [100 * v for v in values]


def main() -> list[Check]:
    checks = []
    for (system, rule), paper in PAPER.items():
        checks += check_row(f"System {system} {rule} (H, S_h, S_5, E, N)", paper,
                            row(system, rule))
    show("tab:s1", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
