"""Fig. 7: road traffic flow of PATES and microscopic SUMO on System II, 10k-60k vehicles.

Reads ``main_text/traffic_flow.npz``: for every fleet size the 30-h cumulative
outflow of each of the 1,618 ordinary links, the total outflow of the links in
5-min intervals and, per interval, the two sums of the active-link speed wMAPE
(vehicle-hour weighted absolute error and reference speed, weights from SUMO).
``delay`` is PATES with junction turn delays (the paper's runs), ``nodelay``
without. Run as ``python -m paper.main_text.fig7_traffic``.
"""
from __future__ import annotations

import csv
from functools import cache

import matplotlib.pyplot as plt
import numpy as np

from paper.common.paths import data_file
from paper.common.report import Report
from paper.main_text.style import COLUMN_IN, TEXT, figure_style, outward_axis, panel_letter, save

BLUE, GRAY, RED = "#0F4D92", "#656565", "#B64342"
FLEETS = (10000, 20000, 30000, 40000, 50000, 60000)
SHOWN = 20000  # fleet size of panels (a) and (b)


@cache
def arrays() -> dict[str, np.ndarray]:
    with np.load(data_file("main_text", "traffic_flow.npz")) as z:
        return {key: z[key] for key in z.files}


def wmape_pct(reference: np.ndarray, estimate: np.ndarray) -> float:
    return float(100 * np.abs(estimate - reference).sum() / np.abs(reference).sum())


@cache
def errors(n: int, model: str = "delay") -> dict[str, float]:
    a = arrays()
    ref, got = a[f"n{n}__sumo_link_volume"], a[f"n{n}__{model}_link_volume"]

    def top(volume):
        return set(np.argsort(-volume)[:50].tolist())

    return dict(
        volume=wmape_pct(ref, got),
        profile=wmape_pct(a[f"n{n}__sumo_flow"], a[f"n{n}__{model}_flow"]),
        speed=float(100 * a[f"n{n}__{model}_speed_abs_error"].sum()
                    / a[f"n{n}__{model}_speed_weight"].sum()),
        pearson=float(np.corrcoef(ref, got)[0, 1]),
        top50=100 * len(top(ref) & top(got)) / 50)


def span(values, digits: int) -> str:
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low}–{high}"  # noqa: RUF001


def volume_panel(ax) -> None:
    ref = arrays()[f"n{SHOWN}__sumo_link_volume"]
    got = arrays()[f"n{SHOWN}__delay_link_volume"]
    active = (ref > 0) & (got > 0)
    ax.scatter(ref[active], got[active], s=5.5, color=BLUE, alpha=0.40, edgecolors="none",
               rasterized=True)
    low = min(ref[active].min(), got[active].min())
    high = max(ref[active].max(), got[active].max())
    ax.plot([low, high], [low, high], color=RED, lw=0.9, ls=(0, (3, 2)))
    ax.set(xscale="log", yscale="log", xlim=(low * 0.8, high * 1.25),
           ylim=(low * 0.8, high * 1.25), xlabel="SUMO volume", ylabel="PATES volume")
    ax.set_title("Link volumes, 20k", loc="left", pad=5)
    e = errors(SHOWN)
    ax.text(0.04, 0.97, f"$r$ = {e['pearson']:.3f}\nwMAPE = {e['volume']:.2f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, linespacing=1.25,
            color=TEXT)


def profile_panel(ax) -> None:
    hours = np.arange(360) * 300 / 3600
    ref = arrays()[f"n{SHOWN}__sumo_flow"] / 1000.0
    got = arrays()[f"n{SHOWN}__delay_flow"] / 1000.0
    ax.plot(hours, ref, color=GRAY, lw=1.25, label="SUMO")
    ax.plot(hours, got, color=BLUE, lw=1.35, label="PATES")
    ax.set(xlim=(0, 30), ylim=(0, max(ref.max(), got.max()) * 1.46), xlabel="Time (h)",
           ylabel="Link departures\n($10^3$ veh h$^{-1}$)")
    ax.set_title("Flow profile, 20k", loc="left", pad=5)
    ax.legend(loc="upper right", fontsize=5.6, handlelength=1.2, borderaxespad=0.15,
              bbox_to_anchor=(1.02, 0.5))
    r = np.corrcoef(ref, got)[0, 1]
    ax.text(0.03, 0.99, f"$r$ = {r:.3f}\nwMAPE = {errors(SHOWN)['profile']:.2f}%",
            transform=ax.transAxes, ha="left", va="top", fontsize=5.8, linespacing=1.25,
            color=TEXT)


def trend_panel(ax) -> None:
    x = np.arange(len(FLEETS))
    top = 0.0
    for key, color, width, marker, size, label in (
            ("volume", BLUE, 1.35, "o", 4.2, "Link volume"),
            ("profile", GRAY, 1.2, "s", 3.8, "Flow profile"),
            ("speed", RED, 1.2, "^", 4.0, "Active-link speed")):
        values = [errors(n)[key] for n in FLEETS]
        ax.plot(x, values, color=color, lw=width, marker=marker, ms=size, label=label)
        top = max(top, *values)
    ax.set_xticks([0, 2, 5], labels=[f"{FLEETS[i] // 1000}k" for i in (0, 2, 5)])
    ax.set(xlabel="Fleet size", ylabel="wMAPE (%)", ylim=(0, top * 1.30))
    ax.set_title("Road-side error across demand", loc="left", pad=4)
    ax.legend(loc="center", fontsize=5.4, handlelength=1.1, columnspacing=0.8,
              labelspacing=0.3, handletextpad=0.5, bbox_to_anchor=(3.5, 10.5),
              bbox_transform=ax.transData)
    pearson = span([errors(n)["pearson"] for n in FLEETS], 3)
    overlap = span([errors(n)["top50"] for n in FLEETS], 0)
    ax.text(0.985, 0.96, f"Link-volume $r$ = {pearson}, top-50 overlap {overlap}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=TEXT)


def figure() -> None:
    with figure_style():
        fig = plt.figure(figsize=(COLUMN_IN, 3.15))
        grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.86], left=0.155, right=0.985,
                                bottom=0.105, top=0.925, hspace=0.66, wspace=0.60)
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
                fig.add_subplot(grid[1, :])]
        for ax, draw, letter in zip(axes, (volume_panel, profile_panel, trend_panel), "abc", strict=True):
            draw(ax)
            outward_axis(ax)
            panel_letter(ax, letter, -0.14)
        save(fig, "fig7_traffic_flow", dpi=400, bbox_inches="tight", pad_inches=0.03)


def teleports() -> str:
    """Teleports logged by the microscopic runs at 10k-60k (recorded values)."""
    with open(data_file("main_text", "closed_loop", "sumo_walltime.csv"), newline="") as f:
        logged = {int(r["fleet_veh"]): r["micro_teleports_before_30h"] for r in csv.DictReader(f)}
    return " ".join(logged[n] for n in FLEETS)


def report() -> Report:
    out = Report("Fig. 7 and the road traffic-flow text")
    out.add("teleports logged at 10k-60k", "0 1 1 3 1 6", teleports())
    out.add("matched ordinary links", 1618, len(arrays()[f"n{SHOWN}__sumo_link_volume"]))
    volume = [errors(n)["volume"] for n in FLEETS]
    out.add("link-volume wMAPE within 0.1 points of 3.0%, 10k-60k", True,
            all(abs(v - 3.0) <= 0.1 for v in volume))
    for n, profile, speed in ((10000, "7.3", "16.6"), (60000, "3.9", "15.0")):
        out.add(f"flow-profile wMAPE, {n // 1000}k (%)", profile, f"{errors(n)['profile']:.1f}")
        out.add(f"active-link speed wMAPE, {n // 1000}k (%)", speed,
                f"{errors(n)['speed']:.1f}")
    out.add("speed wMAPE without junction delay (%)", "22-23",
            span([errors(n, "nodelay")["speed"] for n in FLEETS], 0).replace("–", "-"))  # noqa: RUF001
    for key, label in (("volume", "link-volume"), ("profile", "flow-profile")):
        change = max(abs(errors(n)[key] - errors(n, "nodelay")[key]) for n in FLEETS)
        out.add(f"delay changes {label} wMAPE by under 0.1 points", True, change < 0.1)
    return out


def main() -> list[Report]:
    figure()
    return [report().finish("fig7")]


if __name__ == "__main__":
    main()
