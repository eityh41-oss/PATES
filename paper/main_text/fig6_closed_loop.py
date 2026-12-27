"""Fig. 6: closed-loop runtime and paired accuracy over 30 h of simulated time.

Reads ``main_text/closed_loop``: measured PATES solve times (``pates_timing.csv``),
SUMO wall times at 30 h taken from the progress logs (``sumo_walltime.csv``) and
the 12-s system load and queue of every run (``series_12s.npz``). Runtimes are
recorded measurements; energies, queues and speedups are recomputed.
Run as ``python -m paper.main_text.fig6_closed_loop``.
"""
from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import LogLocator, NullFormatter

from paper.common.paths import data_file, output_file
from paper.common.report import Report
from paper.main_text.style import COLUMN_IN, figure_style, outward_axis, panel_letter, save

PATES, PATES_LIGHT = "#0F4D92", "#B4C0E4"
SUMO, MESO_LIGHT = "#606060", "#B8B8B8"
FLEETS = tuple(range(10000, 100001, 10000))
LABELLED = (10000, 50000, 100000)
WALL_CAP_S = 14400.0  # microscopic runs were given 4 h


def read(name: str) -> list[dict]:
    with open(data_file("main_text", "closed_loop", name), newline="") as f:
        return list(csv.DictReader(f))


@cache
def table() -> dict[int, dict]:
    """Per fleet: runtimes, speedups, energies, energy errors and queues."""
    timing = read("pates_timing.csv")
    wall = {int(r["fleet_veh"]): r for r in read("sumo_walltime.csv")}
    out = {}
    with np.load(data_file("main_text", "closed_loop", "series_12s.npz")) as z:
        for n in FLEETS:
            status = wall[n]["micro_status"]
            done = status == "completed"
            solve = [float(r["solve_s"]) for r in timing if int(r["fleet_veh"]) == n]
            row = dict(fleet=n, micro_status=status, pates_s=round(float(np.median(solve)), 3),
                       meso_wall_s=float(wall[n]["meso_wall_30h_s"]),
                       micro_wall_s=float(wall[n]["micro_wall_30h_s"] or "nan"))
            row["speedup_micro"] = row["micro_wall_s"] / row["pates_s"] if done else np.nan
            row["speedup_meso"] = row["meso_wall_s"] / row["pates_s"]
            for model in ("pates", "micro", "meso"):
                key = f"n{n}__{model}_load_kw"
                present = key in z.files
                row[f"energy_{model}_kwh"] = (float(np.asarray(z[key], float).sum() * 12 / 3600)
                                              if present else np.nan)
                queue = z[f"n{n}__{model}_queue_veh"] if present else np.array([np.nan])
                row[f"peak_queue_{model}"] = float(queue.max())
                row[f"end_queue_{model}"] = float(queue[-1])
            pates = row["energy_pates_kwh"]
            row["error_vs_meso_pct"] = 100 * (pates / row["energy_meso_kwh"] - 1)
            row["error_vs_micro_pct"] = (100 * (pates / row["energy_micro_kwh"] - 1)
                                         if done else np.nan)
            out[n] = row
    return out


def runtime_panel(ax, rows: dict) -> None:
    x = np.array(FLEETS) / 1000.0
    done = {n: rows[n]["micro_status"] == "completed" for n in FLEETS}
    micro = {n: WALL_CAP_S if rows[n]["micro_status"] == "not_reached_30h_in_4h"
             else rows[n]["micro_wall_s"] for n in FLEETS}
    pates = float(np.median([rows[n]["pates_s"] for n in FLEETS]))
    ax.plot(x, [rows[n]["meso_wall_s"] for n in FLEETS], color=MESO_LIGHT, lw=1.3, marker="o",
            ms=3.4, mec="white", mew=0.4, zorder=2, ls="--")
    ax.plot(x, [micro[n] if done[n] else np.nan for n in FLEETS], color=SUMO, lw=1.8,
            marker="o", ms=4.4, mec="white", mew=0.45, zorder=3)
    ax.plot(x, [micro[n] if not done[n] else np.nan for n in FLEETS], color=SUMO, lw=0,
            marker="o", ms=5.2, mfc="white", mec=SUMO, mew=1.1, zorder=3)
    ax.plot(x, [rows[n]["pates_s"] for n in FLEETS], color=PATES, lw=1.8, marker="^", ms=4.8,
            mec="white", mew=0.45, zorder=5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8.6, 112)
    ax.set_ylim(15, 130000)
    ax.set_xticks([10, 20, 50, 100], labels=["10", "20", "50", "100"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.set_xlabel("Fleet size (k vehicles)")
    ax.set_ylabel("Time (s)")
    ax.set_title("Runtime for 30 h of simulated time", loc="left", pad=5)
    for n in LABELLED:
        ax.annotate(f"{micro[n]:,.0f}", (n / 1000, micro[n]),
                    xytext=(4, 5) if n == 10000 else (0, 5), textcoords="offset points",
                    ha="left" if n == 10000 else "center", va="bottom", fontsize=6.0,
                    color=SUMO)
    ax.annotate(f"{pates:,.1f} s", (20, pates), xytext=(0, -6), textcoords="offset points",
                ha="center", va="top", fontsize=5.8, color=PATES)
    white = dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6)
    for n, align in zip(LABELLED, ("left", "center", "right"), strict=True):
        label = f"{rows[n]['speedup_micro']:.1f}× / {rows[n]['speedup_meso']:.1f}×"  # noqa: RUF001
        ax.annotate(label, (n / 1000, pates), xytext=(0, 3), textcoords="offset points",
                    ha=align, va="bottom", fontsize=5.8, color=PATES, fontweight="bold",
                    bbox=white if n != 10000 else None)
    ax.annotate("not at 30 h within 4 h", (80, WALL_CAP_S), xytext=(0, 9),
                textcoords="offset points", ha="center", va="bottom", fontsize=4.8, color=SUMO)
    ax.annotate("gridlocked", (80, micro[80000]), xytext=(0, -7), textcoords="offset points",
                ha="center", va="top", fontsize=4.6, color=SUMO)
    box = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.4)
    legend = [(0.975, "SUMO micro (measured)", SUMO, 5.8, "bold"),
              (0.90, "SUMO meso (measured)", MESO_LIGHT, 5.5, "bold"),
              (0.825, "PATES (measured)", PATES, 5.5, "bold"),
              (0.75, "speedup labels: micro / meso", PATES, 5.0, "normal")]
    for y, text, color, size, weight in legend:
        ax.text(0.015, y, text, color=color, fontsize=size, fontweight=weight, ha="left",
                va="top", transform=ax.transAxes, bbox=box)


def energy_panel(ax, rows: dict) -> None:
    x = np.array(FLEETS) / 1000.0
    meso = np.array([rows[n]["error_vs_meso_pct"] for n in FLEETS])
    micro = np.array([rows[n]["error_vs_micro_pct"] for n in FLEETS])
    ax.plot(x, meso, color=PATES_LIGHT, lw=1.1, marker="o", ms=3.2, mec="white", mew=0.4,
            zorder=2, ls="--")
    ax.plot(x, micro, color=PATES, lw=1.25, marker="o", ms=3.6, mec="white", mew=0.4, zorder=3)
    ax.set_xlim(7, 103)
    low = float(np.nanmin(np.concatenate([meso, micro])))
    ax.set_ylim(min(-0.5, low * 1.3), 0)
    ax.set_xticks([10, 40, 70, 100], labels=["10k", "40k", "70k", "100k"])
    ax.set_xlabel("Fleet size")
    ax.set_ylabel("Energy error (%)")
    ax.set_title("Energy over 30 h", loc="left", pad=4)
    ax.text(0.04, 0.12, "vs micro (solid), vs meso (light)", transform=ax.transAxes,
            ha="left", va="bottom", color=PATES, fontsize=4.8)


def queue_panel(ax, rows: dict) -> None:
    x = np.array(FLEETS) / 1000.0
    for model, color, width, marker, size, order, style in (
            ("meso", MESO_LIGHT, 1.1, "o", 3.0, 2, "--"), ("micro", SUMO, 1.2, "o", 3.2, 3, "-"),
            ("pates", PATES, 1.25, "^", 3.6, 4, "-")):
        ax.plot(x, [rows[n][f"peak_queue_{model}"] for n in FLEETS], color=color, lw=width,
                marker=marker, ms=size, mec="white", mew=0.4, zorder=order, ls=style)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(8.6, 112)
    ax.set_xticks([10, 20, 50, 100], labels=["10k", "20k", "50k", "100k"], fontsize=5.6)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Fleet size")
    ax.set_ylabel("Peak queue (veh.)")
    ax.set_title("Queue peak over 30 h", loc="left", pad=4)


def figure(rows: dict) -> None:
    with figure_style():
        fig = plt.figure(figsize=(COLUMN_IN, 3.35))
        grid = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.62, wspace=0.62,
                        left=0.14, right=0.985, bottom=0.105, top=0.925)
        axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]),
                fig.add_subplot(grid[1, 1])]
        for ax, draw, letter in zip(axes, (runtime_panel, energy_panel, queue_panel), "abc", strict=True):
            draw(ax, rows)
            outward_axis(ax)
            panel_letter(ax, letter, -0.12)
        save(fig, "fig6_closed_loop", dpi=400, bbox_inches="tight", pad_inches=0.03)


def half_up(value: float, digits: int = 0) -> str:
    """Round halves upwards, as in the paper (a recorded 304.5 s is printed as 305)."""
    step = Decimal(1).scaleb(-digits)
    return str(Decimal(str(round(float(value), 2))).quantize(step, rounding=ROUND_HALF_UP))


def report(rows: dict) -> Report:
    out = Report("Fig. 6 and the closed-loop text")
    timing = read("pates_timing.csv")
    solve = np.array([float(r["solve_s"]) for r in timing])
    out.add("PATES solve time (s)", "76.9",
            " ".join(sorted({f"{rows[n]['pates_s']:.1f}" for n in FLEETS})))
    out.add("PATES timing runs", 30, len(solve))
    out.add("all runs within 0.2% of one another", True, bool(solve.max() / solve.min() < 1.002))
    for label, key, paper in (("micro", "micro_wall_s", ("408", "1824", "3001")),
                              ("meso", "meso_wall_s", ("305", "1272", "2230"))):
        for n, value in zip(LABELLED, paper, strict=True):
            out.add(f"SUMO {label} wall time, {n // 1000}k (s)", value, half_up(rows[n][key]))
    for label, paper in (("micro", ("5.3", "23.7", "39.0")), ("meso", ("4.0", "16.5", "29.0"))):
        for n, value in zip(LABELLED, paper, strict=True):
            out.add(f"speedup vs {label}, {n // 1000}k", value,
                    f"{rows[n][f'speedup_{label}']:.1f}")
    out.add("completed microscopic levels", 7,
            sum(rows[n]["micro_status"] == "completed" for n in FLEETS))
    for label, paper in (("micro", "-0.415..-0.092"), ("meso", "-0.415..-0.118")):
        errors = np.array([rows[n][f"error_vs_{label}_pct"] for n in FLEETS])
        out.add(f"energy error vs {label}, range (%)", paper,
                f"{np.nanmin(errors):.3f}..{np.nanmax(errors):.3f}")
    for model, paper in (("pates", ("7.6", "5549", "29995")), ("micro", ("10", "5625", "30179"))):
        for n, value in zip(LABELLED, paper, strict=True):
            digits = len(value.partition(".")[2])
            out.add(f"peak queue {model}, {n // 1000}k", value,
                    half_up(rows[n][f"peak_queue_{model}"], digits))
    for model in ("pates", "micro"):
        out.add(f"queued at 30 h, 100k, {model} (thousand)", "23",
                f"{rows[100000][f'end_queue_{model}'] / 1000:.0f}")
    return out


def main() -> list[Report]:
    rows = table()
    with open(output_file("main_text", "fig6_table.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[FLEETS[0]]))
        writer.writeheader()
        writer.writerows(rows.values())
    figure(rows)
    return [report(rows).finish("fig6")]


if __name__ == "__main__":
    main()
