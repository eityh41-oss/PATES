"""Figure style of the main text: Times, drawn at the IEEE column width."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper.common.paths import output_file

COLUMN_IN = 252.0 / 72.27  # \columnwidth of the IEEE journal class
TEXT = "#272727"
SERIF = ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "Liberation Serif",
         "DejaVu Serif"]
RC = {
    "font.family": "serif", "font.serif": SERIF, "mathtext.fontset": "stix",
    "font.size": 7.0, "axes.labelsize": 7.0, "axes.titlesize": 7.2,
    "axes.titleweight": "bold", "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
    "legend.fontsize": 6.3, "axes.grid": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.minor.size": 1.3,
    "ytick.minor.size": 1.3, "lines.linewidth": 1.2, "legend.frameon": False,
    "legend.handlelength": 1.5, "legend.handletextpad": 0.45,
    "legend.labelspacing": 0.30, "legend.borderpad": 0.2, "legend.columnspacing": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 300,
    "savefig.facecolor": "white",
}


def figure_style(**overrides):
    """Context manager that installs the style for one figure."""
    return plt.rc_context({**RC, **overrides})


def save(fig, name: str, dpi: int = 300, **kwargs) -> None:
    """Write ``<name>.pdf`` and ``<name>.png`` to the output folder and close."""
    for ext in ("pdf", "png"):
        fig.savefig(output_file("main_text", f"{name}.{ext}"), dpi=dpi, **kwargs)
    plt.close(fig)


def outward_axis(ax) -> None:
    ax.tick_params(direction="out", length=3.0, pad=2.0)
    ax.spines["left"].set_color(TEXT)
    ax.spines["bottom"].set_color(TEXT)


def panel_letter(ax, letter: str, x: float) -> None:
    ax.text(x, 1.04, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color=TEXT)
