"""Feeder hosting capacity under fleet growth: hosting figure and Table tab:hosting.

Reads ``feeders/loads_hosting_<scenario>.npz`` (15-min station loads of
mesoscopic SUMO, PATES, PATES-I, PATES-M and TAP-UE at every fleet scale) on the
base feeders. The hosting capacity of a feeder is the largest tested scale with no
violation at that or any smaller scale: 0 if the smallest scale violates, the
largest scale (right-censored) if none does. Run as ``python -m paper.feeders.hosting``.
"""
from __future__ import annotations

import csv
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper.common.paths import REPRESENTATIVE, output_file
from paper.common.report import Report
from paper.feeders.events import compare, place_stations, violations
from paper.feeders.loads import load_groups
from paper.feeders.network import Feeder

SOURCES = ("SUMO", "PATES", "PATES-M", "PATES-I", "TAP-UE")
METHODS = SOURCES[1:]
#: Table: over, under, equal, mean, max, missed pairs, extra pairs, nonmonotone.
PAPER_TABLE = {
    "PATES": ("6", "0", "18", "0.375", "4", "9", "1", "5"),
    "PATES-M": ("6", "0", "18", "0.375", "4", "9", "1", "5"),
    "PATES-I": ("11", "0", "13", "1.708", "9", "40", "0", "3"),
    "TAP-UE": ("14", "0", "10", "1.750", "7", "38", "0", "3"),
}


@cache
def results() -> dict:
    """Per system: scales, violating flags ``[scale, feeder]`` and event sets."""
    feeder = Feeder()
    out = {}
    for system, scenario in REPRESENTATIVE.items():
        placement = place_stations(feeder, scenario)
        loads = load_groups(f"loads_hosting_{scenario}.npz")
        scales = sorted({float(t[1:]) for t, _ in loads})
        tags = {float(t[1:]): t for t, _ in loads}
        events = {(s, m): violations(feeder, placement, loads[tags[s], m])[0]
                  for s in scales for m in SOURCES}
        violating = {m: np.zeros((len(scales), placement.n_feeders), bool) for m in SOURCES}
        for i, s in enumerate(scales):
            for m in SOURCES:
                for kind_events in events[s, m].values():
                    for f, _bus, _t in kind_events:
                        violating[m][i, f] = True
        power = {(s, m): loads[tags[s], m] for s in scales for m in SOURCES}
        out[system] = dict(scales=scales, events=events, violating=violating, power=power,
                           n_feeders=placement.n_feeders)
    return out


def capacity(scales: list[float], violating: np.ndarray) -> tuple[float, int, bool]:
    """Hosting capacity, its step on the grid (-1 for 0) and a nonmonotone flag."""
    if not violating.any():
        return scales[-1], len(scales) - 1, False
    first = int(np.argmax(violating))
    nonmonotone = bool((~violating[first + 1:]).any())
    return (scales[first - 1] if first else 0.0), first - 1, nonmonotone


def capacities(system: str, source: str) -> list[tuple[float, int, bool]]:
    r = results()[system]
    return [capacity(r["scales"], r["violating"][source][:, f]) for f in range(r["n_feeders"])]


def pooled(events: dict[str, set]) -> set:
    """Undervoltage and overload events in one set."""
    return {(kind, *e) for kind, found in events.items() for e in found}


def scale_metrics(system: str) -> list[dict]:
    r = results()[system]
    rows = []
    for i, scale in enumerate(r["scales"]):
        reference = pooled(r["events"][scale, "SUMO"])
        for m in SOURCES:
            miss, false_alarm = compare(reference, pooled(r["events"][scale, m]))
            ref_energy = r["power"][scale, "SUMO"].sum()
            rows.append(dict(
                system=system, scale=scale, source=m,
                feeders_violating=int(r["violating"][m][i].sum()), miss_rate=miss,
                false_alarm_share=false_alarm,
                energy_error=float((r["power"][scale, m].sum() - ref_energy) / ref_energy)))
    return rows


def table() -> dict[str, tuple]:
    """Columns of the hosting table for System II."""
    violating = results()["II"]["violating"]
    reference = capacities("II", "SUMO")
    out = {}
    for m in METHODS:
        own = capacities("II", m)
        steps = np.array([a[1] - b[1] for a, b in zip(own, reference, strict=True)])
        out[m] = (str((steps > 0).sum()), str((steps < 0).sum()), str((steps == 0).sum()),
                  f"{np.abs(steps).mean():.3f}", str(np.abs(steps).max()),
                  str((violating["SUMO"] & ~violating[m]).sum()),
                  str((~violating["SUMO"] & violating[m]).sum()),
                  str(sum(c[2] for c in own)))
    return out


def table_report() -> Report:
    report = Report("Hosting capacity table (System II)")
    names = ("over", "under", "equal", "mean steps", "max steps", "missed pairs",
             "extra pairs", "nonmonotone")
    recomputed = table()
    for m, paper in PAPER_TABLE.items():
        for name, a, b in zip(names, paper, recomputed[m], strict=True):
            report.add(f"{m} {name}", a, b)
    report.add("SUMO nonmonotone feeders", 4, sum(c[2] for c in capacities("II", "SUMO")))
    return report


def span(values) -> str:
    return f"{min(values):.2f}-{max(values):.2f}"


def text_report(rows: list[dict]) -> Report:
    report = Report("Hosting capacity text")
    r = results()
    second, first = r["II"], r["I"]
    report.add("SUMO violating feeder-scale pairs", "89 of 288",
               f"{second['violating']['SUMO'].sum()} of {second['violating']['SUMO'].size}")
    at_top = {m: int(second["violating"][m][-1].sum()) for m in SOURCES}
    report.add("feeders violating at s=2 (SUMO/PATES/PATES-I/TAP-UE)", "16/14/10/12",
               "/".join(str(at_top[m]) for m in ("SUMO", "PATES", "PATES-I", "TAP-UE")))

    def series(source, column, system="II", above=0.0):
        return [x[column] for x in rows if (x["system"], x["source"]) == (system, source)
                and x["scale"] >= above and x[column] == x[column]]

    report.add("PATES miss rate, s>=0.375", "0.14-0.38",
               span(series("PATES", "miss_rate", above=0.375)))
    report.add("PATES miss rate at s=0.25", "0.60", f"{series('PATES', 'miss_rate')[0]:.2f}")
    for m, paper in (("PATES-I", "0.30-0.80"), ("TAP-UE", "0.28-1.00")):
        report.add(f"{m} miss rate, all scales", paper, span(series(m, "miss_rate")))
    for m, paper in (("PATES", "0.11-0.33"), ("PATES-I", "0.03-0.33"), ("TAP-UE", "0.23-0.42")):
        report.add(f"{m} false-alarm share, all scales", paper,
                   span(series(m, "false_alarm_share")))
    identical = sum(int((x["violating"]["PATES"] == x["violating"]["PATES-M"]).sum())
                    for x in r.values())
    report.add("identical PATES / PATES-M decisions", "358 of 358",
               f"{identical} of {sum(x['violating']['PATES'].size for x in r.values())}")
    largest = {s: np.abs(x["power"][1.0, "PATES"] - x["power"][1.0, "PATES-M"]).max()
               for s, x in r.items()}
    report.add("largest PATES - PATES-M station power at s=1, both systems (kW)", "34.0",
               f"{max(largest.values()):.1f}")
    for m, paper in (("PATES", "+0.03..+0.16"), ("PATES-I", "-31.65..-19.69"),
                     ("TAP-UE", "+0.48..+2.54")):
        error = [100 * v for v in series(m, "energy_error")]
        report.add(f"{m} energy error range (%)", paper, f"{min(error):+.2f}..{max(error):+.2f}")
    minimum = {m: min(c[0] for c in capacities("II", m)) for m in SOURCES}
    report.add("System II minimum capacity (SUMO/3 PATES/TAP-UE)", "0/0/0/0/0.25",
               "/".join(f"{minimum[m]:g}" for m in SOURCES))
    censored = {m: sum(not first["violating"][m][:, f].any()
                       for f in range(first["n_feeders"])) for m in SOURCES}
    report.add("System I censored feeders (SUMO/PATES/PATES-M/PATES-I)", "10/10/10/10",
               "/".join(str(censored[m]) for m in SOURCES[:4]))
    top = first["scales"][-1]
    tap = pooled(first["events"][top, "TAP-UE"])
    report.add("System I TAP-UE events at s=2 (feeders)", "16 (1)",
               f"{len(tap)} ({len({e[1] for e in tap})})")
    reduced = [c[0] for c in capacities("I", "TAP-UE") if c[0] < top]
    report.add("System I TAP-UE reduced capacity", "1.5",
               " ".join(f"{v:g}" for v in reduced))
    return report


def figure(rows: list[dict]) -> None:
    style = {"SUMO": ("#000000", None), "PATES": ("#1f77b4", "o"),
             "PATES-M": ("#9467bd", "s"), "PATES-I": ("#ff7f0e", "^"),
             "TAP-UE": ("#7f7f7f", "D")}
    ticks = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    panels = (("feeders_violating", "Feeders with a violation", SOURCES),
              ("miss_rate", "Miss rate", METHODS),
              ("false_alarm_share", "False-alarm share", METHODS))
    with plt.rc_context({
            "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
            "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
            "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
            "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False}):
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.25))
        for k, (ax, (column, label, sources)) in enumerate(zip(axes, panels, strict=True)):
            for m in sources:
                points = [(x["scale"], x[column]) for x in rows
                          if (x["system"], x["source"]) == ("II", m)]
                color, marker = style[m]
                if m == "SUMO":
                    ax.plot(*zip(*points, strict=True), color=color, lw=1.6, label="SUMO (reference)",
                            zorder=5)
                    continue
                hollow = m == "PATES-M"
                ax.plot(*zip(*points, strict=True), color=color, marker=marker, lw=1.0, label=m,
                        ms=5.2 if hollow else 3.6, ls=":" if hollow else "-",
                        markerfacecolor="none" if hollow else color, zorder=6 if hollow else 4)
            ax.set(xlabel="Fleet scale $s$", ylabel=label)
            ax.set_xticks(ticks, labels=[f"{t:g}" for t in ticks])
            ax.grid(axis="y", color="0.9", lw=0.6)
            if k:
                ax.set_ylim(0, 1.02)
            ax.text(-0.02, 1.02, f"({'abc'[k]})", transform=ax.transAxes, ha="right",
                    va="bottom", fontweight="bold", fontsize=9)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5,
                   bbox_to_anchor=(0.5, 1.07))
        fig.tight_layout(w_pad=1.2)
        for ext in ("pdf", "png"):
            fig.savefig(output_file("feeders", f"fig_hosting.{ext}"), dpi=200,
                        bbox_inches="tight")
        plt.close(fig)


def main() -> list[Report]:
    rows = scale_metrics("I") + scale_metrics("II")
    with open(output_file("feeders", "hosting_per_scale.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(output_file("feeders", "hosting_capacity.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "feeder", "source", "capacity_scale", "nonmonotone"])
        for system in REPRESENTATIVE:
            for m in SOURCES:
                for k, (value, _step, nonmonotone) in enumerate(capacities(system, m)):
                    writer.writerow([system, k, m, value, int(nonmonotone)])
    figure(rows)
    return [table_report().finish("table_hosting"), text_report(rows).finish("hosting_text")]


if __name__ == "__main__":
    main()
