"""Table S12 and the text of "Detection Under Within-Path SOC Variation".

Reads ``feeders/loads_soc_variation.npz`` (two representative scenarios, widths
0.03-0.15, mesoscopic SUMO as reference) and
``feeders/loads_soc_variation_micro.npz`` (System II scenarios with a valid
microscopic run, widths 0.15 and 0.30, microscopic SUMO as reference).
Run as ``python -m paper.feeders.soc_variation``.
"""
from __future__ import annotations

import csv

from paper.common.paths import REPRESENTATIVE, output_file
from paper.common.report import Report
from paper.feeders.events import HEAD_OVERLOAD, LOW_VOLTAGE, place_stations, violations
from paper.feeders.loads import load_groups
from paper.feeders.network import Feeder

METHODS = ("PATES", "PATES-M", "PATES-I", "W1")
WIDTHS = ("0.03", "0.06", "0.09", "0.12", "0.15")
#: Table S12: reference events, then (miss, false alarm) of PATES, PATES-M, PATES-I, W1.
PAPER_TABLE_S3 = {
    "0.03": ("300", ".247 .201", ".247 .201", ".440 .120", ".247 .204"),
    "0.06": ("290", ".228 .185", ".224 .191", ".441 .095", ".228 .185"),
    "0.09": ("267", ".247 .173", ".232 .193", ".453 .064", ".243 .179"),
    "0.12": ("207", ".266 .244", ".246 .291", ".527 .222", ".261 .250"),
    "0.15": ("181", ".271 .237", ".265 .307", ".552 .257", ".271 .237"),
}
#: Microscopic check: scenarios, events and (miss, false alarm) of PATES, PATES-M, PATES-I.
PAPER_MICRO = {
    (LOW_VOLTAGE, "0.15"): (6, 4835, ".161 .120", ".150 .141", ".564 .079"),
    (LOW_VOLTAGE, "0.30"): (4, 2155, ".140 .130", ".139 .160", ".624 .081"),
    (HEAD_OVERLOAD, "0.15"): (6, 55, ".236 .208", ".236 .311", None),
    (HEAD_OVERLOAD, "0.30"): (4, 26, ".346 .190", ".269 .208", None),
}


def pair(miss: float, false_alarm: float) -> str:
    return f"{miss:.3f} {false_alarm:.3f}".replace("0.", ".")


def pooled_events(file_name: str) -> list[dict]:
    """Event counts per scenario, width, method and event type on base feeders."""
    feeder = Feeder()
    loads: dict[tuple[str, str], dict] = {}
    for (scenario, width, source), power in load_groups(file_name).items():
        loads.setdefault((scenario, width.removeprefix("w")), {})[source] = power
    rows, placements = [], {}
    for (scenario, width), sources in sorted(loads.items()):
        if scenario not in placements:
            placements[scenario] = place_stations(feeder, scenario)
        found = {s: violations(feeder, placements[scenario], p)[0] for s, p in sources.items()}
        for kind in (LOW_VOLTAGE, HEAD_OVERLOAD):
            reference = found["SUMO"][kind]
            for method in METHODS:
                if method in found:
                    model = found[method][kind]
                    rows.append(dict(scenario=scenario, width=width, event_type=kind,
                                     method=method, reference_events=len(reference),
                                     events=len(model), hits=len(reference & model)))
    return rows


def representative_report(rows: list[dict]) -> Report:
    report = Report("Table S12 (within-path SOC variation, mesoscopic reference)")
    system2 = {(r["width"], r["method"]): r for r in rows
               if r["scenario"] == REPRESENTATIVE["II"] and r["event_type"] == LOW_VOLTAGE}
    for width in WIDTHS:
        events, *cells = PAPER_TABLE_S3[width]
        report.add(f"w={width} reference events", events,
                   system2[width, "PATES"]["reference_events"])
        for method, cell in zip(METHODS, cells, strict=True):
            r = system2[width, method]
            miss = 1 - r["hits"] / r["reference_events"]
            false_alarm = 1 - r["hits"] / r["events"]
            report.add(f"w={width} {method} miss, FA", cell, pair(miss, false_alarm))
    report.add("w=0.15 hits PATES / PATES-M", "132 / 133",
               f"{system2['0.15', 'PATES']['hits']} / {system2['0.15', 'PATES-M']['hits']}")
    report.add("System I reference violations, all widths", 0,
               sum(r["reference_events"] for r in rows
                   if r["scenario"] == REPRESENTATIVE["I"] and r["method"] == "PATES"))
    return report


def microscopic_report(rows: list[dict]) -> Report:
    report = Report("Within-path SOC variation, microscopic reference (System II, pooled)")
    for (kind, width), (n, events, *cells) in PAPER_MICRO.items():
        for method, cell in zip(METHODS[:3], cells, strict=True):
            group = [r for r in rows
                     if (r["event_type"], r["width"], r["method"]) == (kind, width, method)]
            reference = sum(r["reference_events"] for r in group)
            hits = sum(r["hits"] for r in group)
            total = sum(r["events"] for r in group)
            label = f"{kind} w={width}"
            if method == "PATES":
                report.add(f"{label} scenarios", n, len(group))
                report.add(f"{label} reference events", events, reference)
            if cell is not None:
                report.add(f"{label} {method} miss, FA", cell,
                           pair((reference - hits) / reference, (total - hits) / total))
    return report


def main() -> list[Report]:
    representative = pooled_events("loads_soc_variation.npz")
    microscopic = pooled_events("loads_soc_variation_micro.npz")
    for name, rows in (("soc_variation_events", representative),
                       ("soc_variation_micro_events", microscopic)):
        with open(output_file("feeders", f"{name}.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return [representative_report(representative).finish("table_s3"),
            microscopic_report(microscopic).finish("soc_variation_micro")]


if __name__ == "__main__":
    main()
