"""Fig. 4 and its statistics: PATES and TAP-UE against microscopic SUMO.

Reads ``reference/sumo_micro_status.csv``, ``reference/sumo_micro``,
``reference/tap_ue`` and ``results/pates``. Errors use hourly total power over the
first 24 h; energies of PATES and SUMO cover the complete runs.
Run as ``python -m paper.main_text.fig4_accuracy``.
"""
from __future__ import annotations

import csv
from collections import Counter
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from paper.common.paths import output_file
from paper.common.report import Report
from paper.common.series import energy_kwh, first_day
from paper.main_text import runs
from paper.main_text.style import figure_style, save


@cache
def metrics() -> list[dict]:
    """One row per valid scenario and method."""
    rows = []
    for scenario, system in runs.valid_scenarios():
        ref_kw, ref_epoch = runs.sumo(scenario)
        reference = first_day(ref_kw, ref_epoch, 3600).sum(axis=0)
        energy_mwh = energy_kwh(ref_kw, ref_epoch) / 1000.0
        common = dict(
            scenario_id=scenario, system=system, reference_energy_mwh=energy_mwh,
            reference_mean_power_mw=energy_mwh / 24.0,  # complete run, per day
            reference_charging_vehicles=float(runs.sumo_extra(scenario, "arrivals_veh").sum()))
        load, epoch = runs.pates(scenario)
        tap = runs.tap_hourly_kw(scenario)
        estimates = (("PATES", first_day(load, epoch, 3600).sum(axis=0), energy_kwh(load, epoch)),
                     ("TAP-UE", tap, tap.sum()))
        for method, hourly, total_kwh in estimates:
            error = np.abs(hourly - reference)
            rows.append(dict(
                common, method=method, estimated_energy_mwh=total_kwh / 1000.0,
                hourly_mae_kw=error.mean(),
                hourly_wmape_percent=100.0 * error.sum() / reference.sum()))
    return rows


def figure(rows: list[dict]) -> None:
    styles = {"I": ("#0072B2", "System I"), "II": ("#D55E00", "System II")}
    markers = {"PATES": "o", "TAP-UE": "^"}
    columns = [("reference_energy_mwh", "estimated_energy_mwh"),
               ("reference_mean_power_mw", "hourly_mae_kw"),
               ("reference_charging_vehicles", "hourly_wmape_percent")]
    counts = Counter((r["system"], r["method"]) for r in rows)
    with figure_style(**{"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8}):
        fig = plt.figure(figsize=(150 / 25.4, 145 / 25.4))
        grid = fig.add_gridspec(2, 2, left=.115, right=.98, bottom=.085, top=.875,
                                hspace=.77, wspace=.55, height_ratios=[1.12, 1])
        axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]),
                fig.add_subplot(grid[1, 1])]
        fig.text(.115, .965, "Daily load comparison", fontsize=10, fontweight="bold", va="top")
        fig.text(.115, .447, "Hourly load comparison", fontsize=10, fontweight="bold",
                 va="bottom")
        for system, (color, _) in styles.items():
            for method, marker in markers.items():
                chosen = [r for r in rows if (r["system"], r["method"]) == (system, method)]
                for ax, (x, y) in zip(axes, columns, strict=True):
                    ax.scatter([r[x] for r in chosen], [r[y] for r in chosen], s=13,
                               marker=marker, alpha=.78, edgecolors=color, linewidths=.55,
                               facecolors=color if method == "PATES" else "none", zorder=3)
        high = 1.2 * max(r[k] for r in rows for k in columns[0])
        axes[0].set_xscale("symlog", linthresh=1)
        axes[0].set_yscale("symlog", linthresh=1)
        axes[0].set(xlim=(0, high), ylim=(0, high), xlabel="SUMO total energy (MWh)",
                    ylabel="Estimated total energy (MWh)")
        axes[0].plot([0, high], [0, high], color="#686868", linestyle=(0, (4, 3)), lw=.8,
                     zorder=1)
        axes[0].text(.07, .91, "Equality", transform=axes[0].transAxes, color="#606060",
                     fontsize=7)
        axes[1].set_xscale("symlog", linthresh=.1)
        axes[1].set(xlabel="SUMO mean power (MW)", ylabel="Hourly mean absolute error (kW)",
                    ylim=(0, max(r["hourly_mae_kw"] for r in rows) * 1.12))
        axes[2].set_xscale("symlog", linthresh=10)
        axes[2].set(xlabel="Charging vehicles (SUMO)", ylabel="Hourly load wMAPE (%)",
                    ylim=(0, 45))
        axes[2].set_yticks([0, 10, 20, 30, 40])
        ticks = [[0, 1, 10, 100, 1000], [.1, .3, 1, 3, 10, 30], [100, 300, 1000, 3000, 10000]]
        titles = ["Total energy", "Absolute deviation", "Relative deviation"]
        for ax, wanted, letter, title in zip(axes, ticks, "abc", titles, strict=True):
            low, top = ax.get_xlim()
            shown = [v for v in wanted if low <= v <= top]
            ax.set_xticks(shown, labels=[f"{v:g}" for v in shown])
            ax.xaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_title(title, loc="left", pad=8)
            ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-25, 8),
                        textcoords="offset points", fontsize=9, fontweight="bold",
                        color="#272727", va="bottom", annotation_clip=False)
        shown = [v for v in ticks[0] if v <= high]
        axes[0].set_yticks(shown, labels=[f"{v:g}" for v in shown])
        handles = [Line2D([], [], linestyle="none", marker=marker, markersize=4, color=color,
                          markerfacecolor=color if method == "PATES" else "none",
                          label=f"{label} ({counts[system, method]}) · {method}")
                   for system, (color, label) in styles.items()
                   for method, marker in markers.items()]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.99, .98), ncol=2,
                   fontsize=6.3, columnspacing=1.0, handletextpad=.4)
        save(fig, "fig4_accuracy")


def report(rows: list[dict]) -> Report:
    out = Report("Fig. 4 and the statistics around it")
    status = runs.reference_status()
    valid = Counter(system for _, system in runs.valid_scenarios())
    outcomes = Counter(r["outcome"] for r in status)
    out.add("scenarios", 200, len(status))
    out.add("valid references", 154, sum(valid.values()))
    out.add("valid System I / II", "94 / 60", f"{valid['I']} / {valid['II']}")
    out.add("stopped by collision teleports", 39, outcomes["stopped_collision_teleport"])
    out.add("deadlocked at the time limit", 5, outcomes["deadlock_time_limit"])
    out.add("numerical failures", 2, outcomes["numerical_failure"])
    out.add("estimates per panel", 308, len(rows))

    def median(method, system=None):
        return f"{np.median([r['hourly_wmape_percent'] for r in rows if r['method'] == method and system in (None, r['system'])]):.2f}"

    for method, paper in (("PATES", ("1.89", "1.12", "1.46")),
                          ("TAP-UE", ("8.20", "11.43", "9.26"))):
        for system, value in zip(("I", "II", None), paper, strict=True):
            name = f"System {system}" if system else "pooled"
            out.add(f"median hourly wMAPE, {method}, {name} (%)", value, median(method, system))
    by_key = {(r["scenario_id"], r["method"]): r for r in rows}
    losses = [by_key[s, "PATES"] for s, m in by_key if m == "PATES"
              and by_key[s, "PATES"]["hourly_wmape_percent"]
              >= by_key[s, "TAP-UE"]["hourly_wmape_percent"]]
    losses.sort(key=lambda r: r["reference_charging_vehicles"])
    out.add("scenarios where PATES has lower error", 152, len(rows) // 2 - len(losses))
    out.add("charging vehicles of the exceptions", "59 and 74",
            " and ".join(f"{r['reference_charging_vehicles']:.0f}" for r in losses))
    out.add("energy of the exceptions (MWh)", "2.7 and 3.4",
            " and ".join(f"{r['reference_energy_mwh']:.1f}" for r in losses))
    smallest = sorted((r for r in rows if r["system"] == "I" and r["method"] == "PATES"),
                      key=lambda r: r["reference_charging_vehicles"])[:2]
    out.add("exceptions are the two smallest System I cases", True,
            {r["scenario_id"] for r in smallest} == {r["scenario_id"] for r in losses})
    return out


def main() -> list[Report]:
    rows = metrics()
    with open(output_file("main_text", "fig4_source_data.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure(rows)
    return [report(rows).finish("fig4")]


if __name__ == "__main__":
    main()
