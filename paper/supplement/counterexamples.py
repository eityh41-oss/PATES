"""Sec. S1, "Two Counterexamples": the arithmetic behind both examples.

No input files.
"""
from __future__ import annotations

import numpy as np

from paper.supplement.report import Check, show

BATTERY_KWH = 84.7
TRIGGER = 0.30
TARGET = 0.80


def request_mwh(vehicles: np.ndarray, soc: np.ndarray) -> float:
    """Battery-side energy requested by vehicles below the threshold."""
    need = np.where(soc < TRIGGER, (TARGET - soc) * BATTERY_KWH, 0.0)
    return float((vehicles * need).sum() / 1000.0)


def equal_means() -> list[Check]:
    """1000 vehicles at SOC 0.40 against 500 at 0.20 and 500 at 0.60."""
    soc = np.array([0.20, 0.40, 0.60])
    same = np.array([0, 1000, 0])
    spread = np.array([500, 0, 500])
    return [Check("mean SOC, concentrated", 0.40, float(same @ soc) / 1000),
            Check("mean SOC, spread", 0.40, float(spread @ soc) / 1000),
            Check("request, concentrated (MWh)", 0.0, request_mwh(same, soc)),
            Check("request per low-SOC vehicle (kWh)", 50.82,
                  1000 * request_mwh(np.array([1]), np.array([0.20]))),
            Check("request, spread (MWh)", 25.41, request_mwh(spread, soc))]


def equal_marginals() -> list[Check]:
    """Two paths to two stations with the same path and SOC totals in A and B."""
    soc = np.array([0.20, 0.60])
    a = np.array([[80, 20], [20, 80]])
    b = np.array([[20, 80], [80, 20]])
    independent = np.outer(a.sum(axis=1), a.sum(axis=0)) / a.sum()
    checks = [Check("row and column sums", 100, float(a.sum(axis=1)[0]), 0),
              Check("A and B differ after the projection", 0,
                    float(np.abs(independent - np.outer(b.sum(1), b.sum(0)) / b.sum()).max()), 0)]
    for name, table, paper in (("A", a, (4.0656, 1.0164)), ("B", b, (1.0164, 4.0656)),
                               ("independence", independent, (2.541, 2.541))):
        for station in (0, 1):
            checks.append(Check(f"{name}, station {station + 1} (MWh)", paper[station],
                                request_mwh(table[station], soc), 3 if name == "independence" else 4))
    return checks


def main() -> list[Check]:
    checks = equal_means() + equal_marginals()
    show("Sec. S1 counterexamples", checks)
    return checks


if __name__ == "__main__":
    main()
