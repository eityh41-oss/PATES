"""Table S11, Fig. S3 and the Miss/FA columns of Table I: undervoltage detection.

Reads ``feeders/loads_base_<scenario>.npz`` (15-min station loads of microscopic
SUMO, PATES, PATES-I, PATES-M, TAP-UE and the rule variants W1-W3 in the two
representative scenarios), ``feeders/stations.csv`` and the 33-bus feeder files.
Run as ``python -m paper.feeders.detection``.
"""
from __future__ import annotations

import csv
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper.common.paths import REPRESENTATIVE, output_file
from paper.common.report import Report
from paper.feeders.events import (
    EVENT_TYPES,
    HEAD_OVERLOAD,
    LOW_VOLTAGE,
    SETTINGS,
    compare,
    place_stations,
    violations,
)
from paper.feeders.loads import base_loads
from paper.feeders.network import Feeder

SOURCES = ("SUMO", "PATES", "PATES-I", "PATES-M", "TAP-UE", "W1", "W2", "W3")
#: Table S11: events, miss rate, false-alarm share.
PAPER_TABLE_S2 = {
    "SUMO": ("299", "0.000", "0.000"), "PATES": ("286", "0.227", "0.192"),
    "PATES-I": ("191", "0.441", "0.126"), "PATES-M": ("286", "0.227", "0.192"),
    "TAP-UE": ("229", "0.498", "0.345"), "W1": ("286", "0.227", "0.192"),
    "W2": ("286", "0.227", "0.192"), "W3": ("603", "0.087", "0.547"),
}


@cache
def results() -> list[dict]:
    """One row per system, setting, source and event type."""
    feeder = Feeder()
    rows = []
    for system, scenario in REPRESENTATIVE.items():
        loads = base_loads(scenario)
        for name, setting in SETTINGS.items():
            placement = place_stations(feeder, scenario, setting)
            found = {s: violations(feeder, placement, loads[s], setting)
                     for s in SOURCES if s in loads}
            background_only = violations(feeder, placement, None, setting)[0]
            for source, (events, failed) in found.items():
                for kind in EVENT_TYPES:
                    reference = found["SUMO"][0][kind]
                    miss, false_alarm = compare(reference, events[kind])
                    rows.append(dict(
                        system=system, setting=name, feeders=placement.n_feeders,
                        source=source, event_type=kind, reference_events=len(reference),
                        events=len(events[kind]), miss_rate=miss,
                        false_alarm_share=false_alarm, unconverged_intervals=failed,
                        background_only_events=len(background_only[kind])))
    return rows


def select(system: str, kind: str = LOW_VOLTAGE, setting: str = "base") -> dict[str, dict]:
    return {r["source"]: r for r in results()
            if (r["system"], r["event_type"], r["setting"]) == (system, kind, setting)}


def figure(rows: list[dict]) -> None:
    """Fig. S3: one row per source, base setting filled, seven alternatives open."""
    order = ["PATES", "PATES-M", "PATES-I", "W1", "W2", "W3", "TAP-UE"]
    style = {"PATES": ("#1f77b4", "o"), "PATES-M": ("#9467bd", "s"),
             "PATES-I": ("#ff7f0e", "^"), "W1": ("#2ca02c", "v"), "W2": ("#2ca02c", "<"),
             "W3": ("#2ca02c", ">"), "TAP-UE": ("#7f7f7f", "D")}
    jitter = np.linspace(-0.27, 0.27, 7)
    with plt.rc_context({
            "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
            "ytick.labelsize": 8, "axes.linewidth": 0.7, "pdf.fonttype": 42,
            "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7}):
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=True)
        panels = (("miss_rate", "Miss rate", "(a)"),
                  ("false_alarm_share", "False-alarm share", "(b)"))
        for ax, (column, label, tag) in zip(axes, panels, strict=True):
            for i, source in enumerate(order):
                color, marker = style[source]
                values = {r["setting"]: r[column] for r in rows
                          if (r["system"], r["event_type"], r["source"])
                          == ("II", LOW_VOLTAGE, source)}
                others = [v for s, v in values.items() if s != "base" and v == v]
                ax.scatter(others, i + jitter[:len(others)], s=16, marker=marker,
                           facecolor="none", edgecolor=color, linewidth=0.8,
                           alpha=0.45 if source == "W3" else 0.7, zorder=2)
                ax.scatter([values["base"]], [i], s=62, marker=marker, facecolor=color,
                           edgecolor="black", linewidth=0.8,
                           alpha=0.75 if source == "W3" else 1.0, zorder=4)
            ax.set(xlim=(-0.03, 1.0), ylim=(len(order) - 0.4, -0.6), xlabel=label)
            ax.set_xticks(np.arange(0, 1.01, 0.2))
            ax.set_yticks(range(len(order)), labels=order)
            ax.grid(axis="x", color="#e7e7e7", lw=0.8)
            ax.grid(axis="y", color="#f0f0f0", lw=0.6)
            ax.set_axisbelow(True)
            ax.text(-0.20 if tag == "(a)" else -0.02, 1.04, tag, transform=ax.transAxes,
                    fontweight="bold", va="bottom")
        handles = [
            Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor="#555555",
                   markeredgecolor="black", label="Base setting"),
            Line2D([], [], marker="o", ls="", markersize=4, markerfacecolor="none",
                   markeredgecolor="#555555", label="7 sensitivity settings")]
        axes[1].legend(handles=handles, loc="upper right", frameon=True)
        fig.text(0.985, 0.01, "Synthetic feeders; System II only", ha="right", va="bottom",
                 fontsize=6.5, style="italic", color="#444444")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        for ext in ("pdf", "png"):
            fig.savefig(output_file("feeders", f"figS3_feeder_risk.{ext}"), dpi=200)
        plt.close(fig)


def table_report() -> Report:
    report = Report("Table S11 and Table I (Miss, FA)")
    base = select("II")
    for source, (events, miss, false_alarm) in PAPER_TABLE_S2.items():
        row = base[source]
        report.add(f"{source} events", events, row["events"])
        report.add(f"{source} miss rate", miss, f"{row['miss_rate']:.3f}")
        report.add(f"{source} false-alarm share", false_alarm,
                   f"{row['false_alarm_share']:.3f}")
    return report


def text_report() -> Report:
    """Statements of the feeder-construction and event-detection text."""
    rows = results()
    report = Report("Feeder construction and sensitivity text")
    feeder = Feeder()
    report.add("feeders, System I / II", "10 / 24",
               " / ".join(str(place_stations(feeder, s).n_feeders)
                          for s in REPRESENTATIVE.values()))
    report.add("nominal load S0 (MVA)", "4.369", f"{feeder.nominal_mva:.3f}")
    report.add("background-only events, all settings", 0,
               sum(r["background_only_events"] for r in rows))
    report.add("base reference undervoltages, System I", 0,
               select("I")["SUMO"]["events"])
    report.add("base reference overloads, System I / II", "0 / 1",
               f"{select('I', HEAD_OVERLOAD)['SUMO']['events']} / "
               f"{select('II', HEAD_OVERLOAD)['SUMO']['events']}")
    report.add("base unconverged intervals", 0,
               sum(r["unconverged_intervals"] for r in rows if r["setting"] == "base"))
    failed = sorted({(r["system"], r["setting"]) for r in rows if r["unconverged_intervals"]})
    # "largest cluster count" is n/2 stations per feeder; "highest capacity share" is 100%
    report.add("settings with non-convergence",
               "II capacity share 100%, II clusters n/2",
               ", ".join(f"{s} {n}" for s, n in failed))
    report.add("System I settings with reference undervoltages", "3 of 8",
               f"{sum(select('I', setting=n)['SUMO']['events'] > 0 for n in SETTINGS)} of 8")

    per_setting = [select("II", setting=n) for n in SETTINGS]
    miss_i = [s["PATES-I"]["miss_rate"] for s in per_setting]
    report.add("PATES-I miss rate, range over settings", "0.392-0.838",
               f"{min(miss_i):.3f}-{max(miss_i):.3f}")

    def count(condition):
        return f"{sum(condition(s) for s in per_setting)} of 8"

    report.add("settings: PATES-I misses more, fewer false alarms", "8 of 8", count(
        lambda s: s["PATES-I"]["miss_rate"] > s["PATES"]["miss_rate"]
        and s["PATES-I"]["false_alarm_share"] < s["PATES"]["false_alarm_share"]))
    report.add("settings: W3 misses less, more false alarms", "8 of 8", count(
        lambda s: s["W3"]["miss_rate"] < s["PATES"]["miss_rate"]
        and s["W3"]["false_alarm_share"] > s["PATES"]["false_alarm_share"]))
    report.add("settings: PATES below TAP-UE in both metrics", "8 of 8", count(
        lambda s: s["PATES"]["miss_rate"] < s["TAP-UE"]["miss_rate"]
        and s["PATES"]["false_alarm_share"] < s["TAP-UE"]["false_alarm_share"]))
    for name, settings in (("W1", "6 of 8"), ("W2", "8 of 8")):
        report.add(f"settings: {name} miss rate equals PATES (3 decimals)", settings, count(
            lambda s, name=name: f"{s[name]['miss_rate']:.3f}" == f"{s['PATES']['miss_rate']:.3f}"))
    return report


def main() -> list[Report]:
    rows = results()
    with open(output_file("feeders", "detection_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(rows)
    return [table_report().finish("table_s2"), text_report().finish("feeder_detection_text")]


if __name__ == "__main__":
    main()
