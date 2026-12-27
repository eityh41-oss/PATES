"""Fig. 3: road networks and fast charging station clusters of the two systems.

Draws the SUMO networks used in the runs, ``networks/system1.net.xml.gz`` and
``networks/system2.net.xml.gz``, and the station clusters in
``main_text/topology/stations.csv`` (projected coordinates in metres).
Run as ``python -m paper.main_text.fig3_topology``.
"""
from __future__ import annotations

import csv
import gzip
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from paper.common.paths import data_file
from paper.common.report import Report
from paper.main_text.style import COLUMN_IN, figure_style, save

ROAD_COLOR, NODE_COLOR, FCS_COLOR = "#A8A8A8", "#484878", "#B64342"
PAPER_COUNTS = {"I": ("180", "435", "30"), "II": ("1099", "1618", "71")}


@dataclass(frozen=True)
class Topology:
    """Node positions, link shapes and station clusters of one system."""

    nodes: list[tuple[float, float]]
    links: list[list[tuple[float, float]]]
    stations: list[dict]


def load(system: str) -> Topology:
    number = {"I": 1, "II": 2}[system]
    with gzip.open(data_file("networks", f"system{number}.net.xml.gz")) as f:
        root = ET.parse(f).getroot()
    nodes = [(float(j.get("x")), float(j.get("y"))) for j in root.iter("junction")
             if j.get("type") != "internal"]
    links = [[tuple(map(float, point.split(",")[:2]))
              for point in edge.find("lane").get("shape").split()]
             for edge in root.iter("edge") if edge.get("function") != "internal"]
    with open(data_file("main_text", "topology", "stations.csv"), newline="") as f:
        stations = [r for r in csv.DictReader(f) if r["system"] == system]
    return Topology(nodes, links, stations)


def scale_bar(ax, span: float, x0: float, y0: float) -> None:
    length, tick = 2000.0, span * 0.006
    ax.plot([x0, x0 + length], [y0, y0], color="black", lw=1.1, solid_capstyle="butt",
            zorder=8)
    for x in (x0, x0 + length):
        ax.plot([x, x], [y0 - tick, y0 + tick], color="black", lw=0.8, zorder=8)
    ax.text(x0 + length / 2, y0 + span * 0.014, "2 km", ha="center", va="bottom",
            fontsize=6.0)


def draw_panel(ax, topology: Topology, title: str, letter: str, road_width: float,
               node_size: float) -> None:
    nodes, links, stations = topology.nodes, topology.links, topology.stations
    xs, ys = zip(*nodes, strict=True)
    ax.set_facecolor("#FAFAFB")
    ax.add_collection(LineCollection(links, colors=ROAD_COLOR, linewidths=road_width,
                                     alpha=0.72, capstyle="round", zorder=1))
    ax.scatter(xs, ys, s=node_size, c=NODE_COLOR, alpha=0.72, linewidths=0, zorder=2)
    ax.scatter([float(r["x_m"]) for r in stations], [float(r["y_m"]) for r in stations],
               s=[7.0 + 2.6 * math.sqrt(int(r["source_station_count"])) for r in stations],
               marker="^", c=FCS_COLOR, edgecolors="white", linewidths=0.3, zorder=5)
    xpad, ypad = (max(xs) - min(xs)) * 0.035, (max(ys) - min(ys)) * 0.035
    ax.set_xlim(min(xs) - xpad, max(xs) + xpad)
    ax.set_ylim(min(ys) - ypad, max(ys) + ypad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_color("#C7CFD4")
        spine.set_linewidth(0.55)
    ax.set_title(title, pad=3.0, fontsize=7.0, fontweight="bold")
    ax.text(0.028, 0.972, letter, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold")
    ax.text(0.5, -0.035, f"{len(nodes):,} nodes, {len(links):,} links\n{len(stations)} FCS clusters",
            transform=ax.transAxes, ha="center", va="top", fontsize=6.0, linespacing=1.25,
            clip_on=False, zorder=9)
    ax.annotate("N", xy=(0.20, 0.955), xytext=(0.20, 0.855), xycoords="axes fraction",
                textcoords="axes fraction", ha="center", va="center", fontsize=6.3,
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
    scale_bar(ax, max(xs) - min(xs), min(xs) + xpad * 0.5,
              min(ys) + (max(ys) - min(ys)) * 0.035)


def figure(systems: dict[str, Topology]) -> None:
    with figure_style():
        fig, axes = plt.subplots(1, 2, figsize=(COLUMN_IN, 63 / 25.4))
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.205, top=0.945, wspace=0.06)
        draw_panel(axes[0], systems["I"], "System I: coarse-grained", "a", 0.40, 2.6)
        draw_panel(axes[1], systems["II"], "System II: thousand-node", "b", 0.28, 1.1)
        handles = [
            Line2D([0], [0], color=ROAD_COLOR, lw=1.1, label="road link"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=NODE_COLOR,
                   markeredgewidth=0, markersize=3.2, label="road node"),
            Line2D([0], [0], marker="^", color="none", markerfacecolor=FCS_COLOR,
                   markeredgecolor="white", markeredgewidth=0.4, markersize=4.6,
                   label="FCS cluster")]
        fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005),
                   handlelength=1.3, columnspacing=1.1, handletextpad=0.4, fontsize=6.2)
        save(fig, "fig3_topology", dpi=400)


def main() -> list[Report]:
    systems = {system: load(system) for system in PAPER_COUNTS}
    figure(systems)
    report = Report("Fig. 3 network sizes")
    for system, (nodes, links, stations) in PAPER_COUNTS.items():
        topology = systems[system]
        report.add(f"System {system} nodes", nodes, len(topology.nodes))
        report.add(f"System {system} directed links", links, len(topology.links))
        report.add(f"System {system} station clusters", stations, len(topology.stations))
    return [report.finish("fig3")]


if __name__ == "__main__":
    main()
