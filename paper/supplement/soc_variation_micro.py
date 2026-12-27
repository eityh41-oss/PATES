"""Table tab:hetero and "Within-Path SOC Variation Against Microscopic SUMO".

Twenty scenarios, perturbation half-widths 0, 0.15 and 0.30. Errors of the
total charging energy and of the number of charging vehicles over the full run.
Inputs: the ``hetero_micro`` rows of ``supplement/variant_totals.csv``,
``supplement/soc_variation_micro_status.csv`` and, for the clipping shares,
``scenarios/<id>/{vehicles.csv.gz,road.json}``. Writes ``tab_within_path_soc.csv``.
"""
from __future__ import annotations

import csv
import gzip
import json

import numpy as np

from paper.common.paths import data_file, output_file, system_of
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

WIDTHS = ("0.00", "0.15", "0.30")
METHODS = ("pates", "pates-m", "pates-i")
#: (reference, system, width): n, then median and maximum of energy and vehicle errors.
PAPER = {
    ("sumo-micro", "I", "0.00"): (10, 1.49, 9.84, 1.11, 8.98, 15.94, 23.83, 1.59, 9.69, 1.27, 9.05, 15.68, 23.68),
    ("sumo-micro", "I", "0.15"): (10, 0.31, 1.10, 7.00, 37.18, 21.58, 25.65, 0.36, 1.22, 10.13, 36.42, 21.48, 25.52),
    ("sumo-micro", "I", "0.30"): (10, 0.29, 0.74, 7.84, 34.50, 22.64, 28.04, 0.37, 1.11, 10.11, 29.70, 22.56, 27.87),
    ("sumo-micro", "II", "0.00"): (10, 0.26, 26.67, 0.31, 1.08, 31.91, 33.27, 0.28, 26.02, 0.36, 1.26, 31.76, 33.14),
    ("sumo-micro", "II", "0.15"): (6, 0.68, 0.95, 2.63, 16.26, 32.85, 35.37, 0.67, 0.99, 2.99, 15.56, 32.72, 35.16),
    ("sumo-micro", "II", "0.30"): (4, 0.48, 0.52, 1.12, 1.58, 33.01, 33.45, 0.63, 0.68, 1.38, 3.37, 32.90, 33.50),
    ("sumo-meso", "I", "0.00"): (10, 2.90, 14.43, 2.44, 13.53, 15.05, 23.72, 2.98, 14.21, 2.56, 13.55, 14.84, 23.65),
    ("sumo-meso", "I", "0.15"): (10, 0.28, 0.69, 7.62, 36.48, 21.26, 24.81, 0.40, 0.67, 10.74, 35.71, 21.12, 24.69),
    ("sumo-meso", "I", "0.30"): (10, 0.16, 0.45, 7.87, 34.22, 22.42, 27.73, 0.29, 0.77, 10.27, 29.43, 22.38, 27.59),
    ("sumo-meso", "II", "0.00"): (10, 4.34, 75.30, 4.36, 38.90, 30.00, 84.33, 4.37, 74.49, 4.45, 38.77, 29.83, 83.30),
    ("sumo-meso", "II", "0.15"): (10, 0.89, 1.87, 2.04, 13.88, 31.73, 34.22, 0.68, 1.64, 2.88, 13.31, 31.71, 34.15),
    ("sumo-meso", "II", "0.30"): (10, 0.48, 0.67, 1.59, 10.04, 32.67, 35.54, 0.20, 0.45, 2.15, 8.01, 32.80, 35.50),
}


def scenarios() -> list[str]:
    return sorted({k[1] for k in inputs.variant_totals() if k[0] == "hetero_micro"})


def valid_micro() -> set[tuple[str, str]]:
    """``(scenario, width)`` of the microscopic runs used as reference."""
    return {(r["scenario_id"], f"{float(r['w']):.2f}")
            for r in inputs.read_csv("supplement", "soc_variation_micro_status.csv")
            if r["object"] == "micro" and r["valid"] == "1"}


def total(sid: str, width: str, variant: str) -> tuple[float, float]:
    """Totals of one run; three unperturbed runs are shared with the Fig. S2 sample."""
    totals = inputs.variant_totals()
    key = ("hetero_micro", sid, width, variant, "")
    return totals[key] if key in totals else totals["sample20", sid, width, variant, ""]


def signed_errors(reference: str) -> dict:
    """``(scenario, width, method) -> (energy error %, vehicle error %)``."""
    valid = valid_micro()
    out = {}
    for sid in scenarios():
        for width in WIDTHS:
            if reference == "sumo-micro" and (sid, width) not in valid:
                continue
            ref = total(sid, width, reference)
            for method in METHODS:
                value = total(sid, width, method)
                out[sid, width, method] = tuple(100 * (v - r) / r
                                                for v, r in zip(value, ref, strict=True))
    return out


def table_row(errors: dict, system: str, width: str) -> list[float]:
    sids = sorted({k[0] for k in errors if k[1] == width and system_of(k[0]) == system})
    row = [len(sids)]
    for quantity in (0, 1):
        for method in METHODS:
            values = np.abs([errors[s, width, method][quantity] for s in sids])
            row += [np.median(values), values.max()]
    return row


def table() -> tuple[list[Check], list[dict]]:
    checks, rows = [], []
    errors = {ref: signed_errors(ref) for ref in ("sumo-micro", "sumo-meso")}
    for (reference, system, width), paper in PAPER.items():
        values = table_row(errors[reference], system, width)
        name = f"{reference} {system} w={width}"
        checks.append(Check(f"{name} n", paper[0], values[0], 0))
        checks += check_row(name, paper[1:], values[1:])
        columns = [f"{q}_{m}_{s}" for q in ("energy", "vehicles") for m in METHODS
                   for s in ("median", "max")]
        rows.append({"reference": reference, "system": system, "width": width, "n": values[0],
                     **{c: f"{v:.4f}" for c, v in zip(columns, values[1:], strict=True)}})
    return checks, rows


def smaller(errors: dict, keys, a: str, b: str) -> int:
    """Number of runs in which method ``a`` has the smaller absolute energy error."""
    return sum(abs(errors[s, w, a][0]) < abs(errors[s, w, b][0]) for s, w in keys)


def text_checks() -> list[Check]:
    micro, meso = signed_errors("sumo-micro"), signed_errors("sumo-meso")
    keys = sorted({k[:2] for k in micro})
    unperturbed = [k for k in keys if k[1] == "0.00"]
    perturbed = [k for k in keys if k[1] != "0.00"]
    spread = [micro[s, w, "pates-m"][0] for s, w in perturbed]
    checks = [Check("w=0: scenarios where PATES-M has the smaller error", 15,
                    smaller(micro, unperturbed, "pates-m", "pates"), 0),
              Check("perturbed valid runs", 30, len(perturbed), 0),
              Check("perturbed runs where PATES has the smaller error", 29,
                    smaller(micro, perturbed, "pates", "pates-m"), 0),
              Check("PATES largest error, perturbed", 1.10,
                    max(abs(micro[s, w, "pates"][0]) for s, w in perturbed)),
              Check("PATES-M most negative error", -37.18, min(spread)),
              Check("PATES-M most positive error", 9.25, max(spread))]
    for width in WIDTHS[1:]:
        second = [(s, width) for s in scenarios() if system_of(s) == "II"]
        checks.append(Check(f"II, meso reference, w={width}: PATES smaller of 10", 9,
                            smaller(meso, second, "pates", "pates-m"), 0))
    return checks + largest_case(micro)


def largest_case(micro: dict) -> list[Check]:
    """The System II scenario with the largest PATES error at width 0."""
    sid = max((k[0] for k in micro if k[1] == "0.00" and system_of(k[0]) == "II"),
              key=lambda s: abs(micro[s, "0.00", "pates"][0]))
    fleet = len(driving_vehicles(sid))
    return [Check("largest case: vehicles", 18114, fleet, 0),
            Check("largest case: charging in microscopic SUMO", 306,
                  total(sid, "0.00", "sumo-micro")[1], 0),
            Check("largest case: charging in PATES", 386, total(sid, "0.00", "pates")[1], 0)]


def driving_vehicles(sid: str) -> list[dict]:
    """Vehicles with a path in the network (trips within one road node are left out)."""
    road = json.loads(data_file("scenarios", sid, "road.json").read_text(encoding="utf-8"))
    scenario = next(iter(road["scenarios"].values()))
    paths = {p["id"] for p in scenario["network"]["paths"]}
    with gzip.open(data_file("scenarios", sid, "vehicles.csv.gz"), "rt") as f:
        return [r for r in csv.DictReader(f) if r["path"] in paths]


def clipped_share(sid: str, width: float) -> float:
    """Share of vehicles clipped to [0.05, 0.95] by the perturbation rule."""
    soc = [float(r["initial_soc"]) for r in sorted(driving_vehicles(sid), key=lambda r: r["id"])]
    shifted = np.array(soc) + np.random.default_rng(20261214).uniform(-width, width, len(soc))
    return float(np.mean((shifted < 0.05) | (shifted > 0.95)))


def main() -> list[Check]:
    checks, rows = table()
    checks += text_checks()
    for width, bound in ((0.15, 6), (0.30, 25)):
        share = 100 * max(clipped_share(s, width) for s in scenarios())
        checks.append(Check(f"largest clipped share, w={width} (%)", bound, share, 0, "<="))
    with open(output_file("tab_within_path_soc.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    show("tab:hetero and text", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
