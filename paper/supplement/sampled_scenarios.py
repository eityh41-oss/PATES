"""Fig. S2 and "Twenty Sampled Scenarios": drained-energy error of 20 scenarios.

Reference: mesoscopic SUMO. Input: the ``sample20`` rows of
``supplement/variant_totals.csv`` (total energy and charging vehicles of each
run). Writes ``figS2_sampled_scenarios.pdf/png``.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

from paper.common.paths import REPRESENTATIVE, output_file, system_of
from paper.supplement import inputs
from paper.supplement.report import Check, show

#: Demand family of the scenario-number block ``v2-0X``.
FAMILIES = {"05": "Charging stress", "03": "Commute stress", "04": "Event pulse",
            "01": "Weekday mixed", "02": "Weekend dispersed"}
STYLE = {"pates": ("PATES", "#1f77b4", "o", True), "pates-i": ("PATES-I", "#ff7f0e", "^", True),
         "pates-m": ("PATES-M", "#9467bd", "s", False)}


def family_of(scenario_id: str) -> str:
    return FAMILIES[scenario_id.split("-v2-")[1][:2]]


def energy_errors() -> dict[str, dict[str, float]]:
    """``scenario -> variant -> signed energy error (%)``."""
    totals = inputs.variant_totals()
    sids = sorted({k[1] for k in totals if k[0] == "sample20"},
                  key=lambda s: (system_of(s), list(FAMILIES).index(s.split("-v2-")[1][:2]), s))
    out = {}
    for sid in sids:
        ref = totals["sample20", sid, "0.00", "sumo-meso", ""][0]
        out[sid] = {v: 100 * (totals["sample20", sid, "0.00", v, ""][0] - ref) / ref for v in STYLE}
    return out


def checks_of(errors: dict) -> list[Check]:
    independent = {s: [-e["pates-i"] for sid, e in errors.items() if system_of(sid) == s]
                   for s in ("I", "II")}
    everything = independent["I"] + independent["II"]
    return [Check("scenarios", 20, len(errors), 0),
            Check("PATES-I smallest deficit, I", 8.51, min(independent["I"])),
            Check("PATES-I largest deficit, I", 26.29, max(independent["I"])),
            Check("PATES-I smallest deficit, II", 27.25, min(independent["II"])),
            Check("PATES-I largest deficit, II", 32.71, max(independent["II"])),
            Check("PATES-I deficit, both systems, low (rounded)", 9, min(everything), 0),
            Check("PATES-I deficit, both systems, high (rounded)", 33, max(everything), 0),
            Check("PATES largest |energy error|", 6.2,
                  max(abs(e["pates"]) for e in errors.values()), 1),
            Check("largest |PATES - PATES-M| (points)", 0.93,
                  max(abs(e["pates"] - e["pates-m"]) for e in errors.values()))]


def row_positions(sids: list[str]):
    """Vertical position of each scenario, with gaps between families and systems."""
    y, previous, rows = 0.0, None, []
    for sid in sids:
        key = (system_of(sid), family_of(sid))
        if previous is not None:
            y += 1.0 if previous == key else (1.6 if previous[0] == key[0] else 2.6)
        rows.append((sid, y, key))
        previous = key
    return rows


def label_groups(fig, ax, rows) -> None:
    """Family names with a bar and system names left of the scenario numbers."""
    base = ax.get_yaxis_transform()

    def offset(inches):
        return base + ScaledTranslation(inches, 0, fig.dpi_scale_trans)

    for key in dict.fromkeys(k for _, _, k in rows):
        ys = [y for _, y, k in rows if k == key]
        ax.text(0, sum(ys) / len(ys), key[1], transform=offset(-0.72), ha="right", va="center",
                fontsize=6.8, color="#444444")
        ax.plot([0, 0], [min(ys) - 0.4, max(ys) + 0.4], transform=offset(-0.64), color="0.45",
                lw=0.7, clip_on=False)
    for system in ("I", "II"):
        ys = [y for _, y, k in rows if k[0] == system]
        ax.text(0, sum(ys) / len(ys), f"System {system}", transform=offset(-1.68), rotation=90,
                ha="center", va="center", fontweight="bold", fontsize=8.5)


def figure(errors: dict) -> None:
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 7, "axes.linewidth": 0.7, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})
    rows = row_positions(list(errors))
    others = [e[v] for e in errors.values() for v in ("pates", "pates-m")]
    independent = [e["pates-i"] for e in errors.values()]
    width = 3.7
    fig = plt.figure(figsize=(width, 4.6))
    left = fig.add_axes([1.80 / width, 0.095, 0.80 / width, 0.80])
    right = fig.add_axes([2.72 / width, 0.095, 0.88 / width, 0.80], sharey=left)
    left.set_xlim(min(independent) - 2.5, max(independent) + 2.0)
    right.set_xlim(min(-2.4, min(others) - 0.4), max(2.2, max(others) + 1.0))
    for ax in (left, right):
        ax.set_ylim(rows[-1][1] + 0.8, -0.8)
        ax.grid(axis="y", color="#e7e7e7", lw=0.6)
        ax.set_axisbelow(True)
    right.spines["left"].set_visible(False)
    right.tick_params(left=False, labelleft=False)
    right.axvline(0, color="#7a6c9c", lw=0.7, ls="--", zorder=1)
    for sid, y, _ in rows:
        for variant, (_, color, marker, filled) in STYLE.items():
            ax = left if variant == "pates-i" else right
            ax.scatter([errors[sid][variant]], [y], s=22, marker=marker, edgecolor=color,
                       facecolor=color if filled else "white", linewidth=1.0, zorder=3)
    left.set_yticks([y for _, y, _ in rows])
    left.set_yticklabels([s.split("v2-")[1] + ("*" if s == REPRESENTATIVE["I"] else "")
                          for s, _, _ in rows])
    left.tick_params(axis="y", length=0)
    left.spines["left"].set_visible(False)
    last_of_first = max(y for _, y, k in rows if k[0] == "I")
    first_of_second = min(y for _, y, k in rows if k[0] == "II")
    for ax in (left, right):
        ax.axhline((last_of_first + first_of_second) / 2, color="0.45", lw=0.7)
    label_groups(fig, left, rows)
    for ax, x in ((left, 1.0), (right, 0.0)):
        ax.plot([x - 0.03, x + 0.03], [-0.02, 0.02], transform=ax.transAxes, color="k", lw=0.8,
                clip_on=False)
    fig.text(0.66, 0.035, "Drained-energy error (%)", ha="center", va="center", fontsize=8.5)
    handles = [Line2D([], [], marker=m, ls="", markersize=5.5, markeredgecolor=c,
                      markerfacecolor=c if f else "white", label=label)
               for label, c, m, f in STYLE.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.66, 1.0), ncol=3,
               fontsize=7.5, handletextpad=0.2, columnspacing=1.0)
    fig.text(0.03, 0.002, "* also the representative scenario of System I", fontsize=6.5,
             va="bottom", color="#444444")
    for ext in ("pdf", "png"):
        fig.savefig(output_file(f"figS2_sampled_scenarios.{ext}"), dpi=300)
    plt.close(fig)


def main() -> list[Check]:
    errors = energy_errors()
    figure(errors)
    checks = checks_of(errors)
    show("Fig. S2 and the twenty sampled scenarios", checks)
    return checks


if __name__ == "__main__":
    main()
