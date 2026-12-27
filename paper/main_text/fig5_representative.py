"""Fig. 5: load profiles and station power deviations in the two representative scenarios.

Reads ``reference/sumo_micro``, ``reference/tap_ue`` and ``results/pates``. Upper
row: total power in 12-s steps (hourly for TAP-UE) with the queues of System II;
lower row: 5-min station deviations, PATES minus SUMO, stations ranked by SUMO
energy. Run as ``python -m paper.main_text.fig5_representative``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from paper.common.paths import REPRESENTATIVE
from paper.common.report import Report
from paper.common.series import energy_kwh, hourly_system_wmape, window_means, wmape
from paper.main_text import runs
from paper.main_text.style import figure_style, save

COLORS = {"pates": "#0072B2", "sumo": "#D55E00", "tap": "#666666"}
#: Hourly wMAPE (%) of TAP-UE and PATES stated in the text.
PAPER_WMAPE = {"I": ("9.33", "1.33"), "II": ("4.48", "0.99")}


def scenario_data(scenario: str) -> dict:
    ref_kw, ref_epoch = runs.sumo(scenario)
    load, epoch = runs.pates(scenario)
    power, queue = runs.pates_system(scenario)
    five = {"sumo": window_means(ref_kw, ref_epoch, 300), "pates": window_means(load, epoch, 300)}
    n = max(a.shape[1] for a in five.values())
    five = {k: np.pad(a, ((0, 0), (0, n - a.shape[1]))) for k, a in five.items()}
    order = np.argsort(-ref_kw.sum(axis=1), kind="stable")
    return dict(
        power={"sumo": window_means(ref_kw, ref_epoch, 12).sum(axis=0), "pates": power},
        queue={"sumo": runs.sumo_extra(scenario, "queue_veh").sum(axis=0), "pates": queue},
        tap=runs.tap_hourly_kw(scenario), error=(five["pates"] - five["sumo"])[order])


def figure(data: dict[str, dict]) -> None:
    # Show up to the hour in which both simulators have finished charging.
    end = 24.0
    for d in data.values():
        for power in d["power"].values():
            active = np.flatnonzero(power > max(power.max() * 1e-8, 1e-8))
            end = max(end, (active[-1] + 1) * 12 / 3600)
    end = float(np.ceil(end))
    limit = float(np.ceil(max(np.abs(d["error"]).max() for d in data.values()) / 50) * 50)
    with figure_style(**{"font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.titlesize": 10}):
        fig = plt.figure(figsize=(183 / 25.4, 124 / 25.4))
        grid = GridSpec(3, 2, figure=fig, height_ratios=[1.15, 1, .065], left=.085,
                        right=.905, top=.89, bottom=.115, hspace=.38, wspace=.27)
        top = []
        for i, (system, d) in enumerate(data.items()):
            ax = fig.add_subplot(grid[0, i])
            top.append(ax)
            ax.stairs(d["tap"] / 1000, np.arange(25), baseline=None, color=COLORS["tap"],
                      lw=1.15, linestyle="--", zorder=2)
            for method in ("sumo", "pates"):
                hours = (np.arange(len(d["power"][method])) + .5) * 12 / 3600
                ax.plot(hours, d["power"][method] / 1000, color=COLORS[method], alpha=.9,
                        lw=.55 if method == "sumo" else .85,
                        ls="-" if method == "sumo" else (0, (3.2, 1.4)), zorder=3)
            ax.set_title(f"({'ab'[i]}) System {system}", loc="left", fontweight="bold", pad=8)
            ax.set_xlim(0, end)
            ax.set_ylim(bottom=0)
            ax.set_xticks(np.arange(0, end + .1, 4))
            ax.set_ylabel("Charging power (MW)" if i == 0 else "")
            ax.grid(axis="y", color="#e5e5e5", lw=.4)
            ax.set_axisbelow(True)
        queue_ax = top[1].twinx()
        queue_ax.set_zorder(top[1].get_zorder() - 1)
        top[1].patch.set_visible(False)
        queues = data["II"]["queue"]
        for method in ("pates", "sumo"):
            hours = (np.arange(len(queues[method])) + .5) * 12 / 3600
            queue_ax.plot(hours, queues[method], color=COLORS[method], ls=(0, (1, 1.8)),
                          lw=.75, alpha=.65)
        queue_ax.set_ylabel("Queue (vehicles)", fontsize=8)
        queue_ax.set_ylim(0, max(q.max() for q in queues.values()) * 1.5)
        queue_ax.spines["right"].set_visible(True)
        queue_ax.tick_params(labelsize=7)
        top[1].text(.02, .97, "Dotted: queue (right axis)", transform=top[1].transAxes,
                    va="top", fontsize=6.8, color=".35",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1})
        for i, d in enumerate(data.values()):
            ax = fig.add_subplot(grid[1, i], sharex=top[i])
            error = d["error"]
            n = len(error)
            mesh = ax.pcolormesh(np.arange(error.shape[1] + 1) / 12, np.arange(n + 1) + .5,
                                 error, cmap="RdBu_r", vmin=-limit, vmax=limit,
                                 rasterized=True, shading="flat")
            ax.set_ylim(n + .5, .5)
            ax.set_xlim(0, end)
            ax.set_xlabel("Time (h)")
            ax.set_ylabel("Station rank (SUMO)" if i == 0 else "")
            ax.set_yticks([1, (n + 1) // 2, n])
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_title(f"({'cd'[i]}) Station power deviation", loc="left",
                         fontweight="bold", pad=7)
        bar = fig.colorbar(mesh, cax=fig.add_subplot(grid[2, :]), orientation="horizontal")
        bar.set_label("PATES − SUMO station power (kW; 5-min averages)", fontsize=8)  # noqa: RUF001
        bar.ax.tick_params(labelsize=7)
        handles = [
            Line2D([], [], color=COLORS["tap"], lw=1.1, ls="--", label="Threshold TAP-UE (1 h)"),
            Line2D([], [], color=COLORS["sumo"], lw=.8, label="SUMO (12 s)"),
            Line2D([], [], color=COLORS["pates"], lw=.9, ls=(0, (3.2, 1.4)),
                   label="PATES (12 s)")]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .995), ncol=3,
                   fontsize=8)
        save(fig, "fig5_representative")


def report() -> Report:
    out = Report("Fig. 5 (hourly wMAPE of total power over 24 h)")
    for system, scenario in REPRESENTATIVE.items():
        ref_kw, ref_epoch = runs.sumo(scenario)
        hourly = window_means(ref_kw, ref_epoch, 3600).sum(axis=0)[:24]
        hourly = np.pad(hourly, (0, 24 - len(hourly)))
        tap, pates = PAPER_WMAPE[system]
        out.add(f"System {system} TAP-UE (%)", tap,
                f"{100 * wmape(runs.tap_hourly_kw(scenario), hourly):.2f}")
        load, epoch = runs.pates(scenario)
        out.add(f"System {system} PATES (%)", pates,
                f"{100 * hourly_system_wmape(load, epoch, ref_kw, ref_epoch):.2f}")
        total = runs.pates_system(scenario)[0].sum() * 12 / 3600
        out.add(f"System {system} 12-s and 5-min PATES energy agree", True,
                bool(np.isclose(total, energy_kwh(load, epoch), rtol=1e-9)))
    return out


def main() -> list[Report]:
    figure({system: scenario_data(s) for system, s in REPRESENTATIVE.items()})
    return [report().finish("fig5")]


if __name__ == "__main__":
    main()
