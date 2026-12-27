"""Fig. S1 and "Within-Path SOC Variation": the two representative scenarios.

Reference: mesoscopic SUMO run on the same perturbed initial SOC.
Inputs: ``supplement/hetero/<scenario>_w<width>/`` (width > 0),
``supplement/representative/<scenario>/``, ``results/pates/`` and
``reference/sumo_meso/`` (width 0). Writes ``figS1_within_path_soc.pdf/png``.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paper.common.paths import REPRESENTATIVE, data_file, output_file
from paper.common.series import energy_error, hourly_system_wmape, window_means, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, show

WIDTHS = (0.0, 0.03, 0.06, 0.09, 0.12, 0.15)
METHODS = {"pates": ("PATES", "#1f77b4", "o"), "pates-m": ("PATES-M", "#9467bd", "s"),
           "pates-i": ("PATES-I", "#ff7f0e", "^")}


def series_of(scenario_id: str, width: float, variant: str):
    """Series and vehicle count of one run."""
    if width > 0:
        parts = ("supplement", "hetero", f"{scenario_id}_w{width:.2f}", f"{variant}.npz")
    elif variant == "pates":
        parts = ("results", "pates", f"{scenario_id}.npz")
    elif variant == "sumo-meso":
        parts = ("reference", "sumo_meso", f"{scenario_id}.npz")
    else:
        parts = ("supplement", "representative", scenario_id, f"{variant}.npz")
    return inputs.load_series(data_file(*parts)), inputs.vehicles(*parts)


def errors(scenario_id: str, width: float, variant: str) -> dict[str, float]:
    """Errors against mesoscopic SUMO, in percent."""
    (load, dt), count = series_of(scenario_id, width, variant)
    (ref, ref_dt), ref_count = series_of(scenario_id, width, "sumo-meso")
    return {"energy": 100 * energy_error(load, dt, ref, ref_dt),
            "count": 100 * (count - ref_count) / ref_count,
            "station5": 100 * wmape(window_means(load, dt, 300), window_means(ref, ref_dt, 300)),
            "hourly": 100 * hourly_system_wmape(load, dt, ref, ref_dt)}


def results() -> dict[tuple[str, str, float], dict[str, float]]:
    return {(system, variant, w): errors(sid, w, variant)
            for system, sid in REPRESENTATIVE.items() for variant in METHODS for w in WIDTHS}


def checks_of(r: dict) -> list[Check]:
    out = [Check("PATES-I energy, I, w=0", -21.98, r["I", "pates-i", 0.0]["energy"]),
           Check("PATES-I energy, II, w=0", -29.83, r["II", "pates-i", 0.0]["energy"]),
           Check("PATES-M energy, I, w=0.15", 4.67, r["I", "pates-m", 0.15]["energy"]),
           Check("PATES-M energy, II, w=0.15", 3.58, r["II", "pates-m", 0.15]["energy"]),
           Check("PATES largest |energy|, I", 0.28,
                 max(abs(r["I", "pates", w]["energy"]) for w in WIDTHS), relation="<="),
           Check("PATES largest energy, II", 0.70,
                 max(r["II", "pates", w]["energy"] for w in WIDTHS)),
           Check("PATES station 5-min, II, w=0", 27.77, r["II", "pates", 0.0]["station5"]),
           Check("PATES station 5-min, II, w=0.15", 31.21, r["II", "pates", 0.15]["station5"])]
    fixed = errors(REPRESENTATIVE["II"], 0.0, "fixed-speed")
    out += [Check("W1 station 5-min, II, w=0", 27.79, fixed["station5"]),
            Check("PATES hourly system, II, w=0", 1.05, r["II", "pates", 0.0]["hourly"]),
            Check("W1 hourly system, II, w=0", 1.06, fixed["hourly"])]
    counts = {"pates-i": (-22.06, -29.01), "pates-m": (6.90, 4.50), "pates": (0.19, 0.58)}
    for variant, paper in counts.items():
        for system, value in zip(("I", "II"), paper, strict=True):
            out.append(Check(f"{METHODS[variant][0]} vehicles, {system}, w=0.15", value,
                             r[system, variant, 0.15]["count"]))
    return out


def figure(r: dict) -> None:
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5,
                         "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.5, "lines.linewidth": 1.3, "lines.markersize": 4.5,
                         "axes.linewidth": 0.7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False})
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 4.4), sharex=True)
    for j, system in enumerate(("I", "II")):
        for variant, (label, color, marker) in METHODS.items():
            for i, key in enumerate(("energy", "station5")):
                ax[i, j].plot(WIDTHS, [r[system, variant, w][key] for w in WIDTHS],
                              color=color, marker=marker, label=label)
        ax[0, j].axhline(0, color="0.6", lw=0.6)
        ax[0, j].set_title(f"({'ab'[j]}) System {system}: energy error")
        ax[1, j].set_title(f"({'cd'[j]}) System {system}: 5-min station wMAPE")
        ax[1, j].set_xlabel("SOC perturbation half-width $w$")
        ax[0, j].set_ylabel("Signed energy error (%)")
        ax[1, j].set_ylabel("5-min station wMAPE (%)")
    ax[0, 0].legend(loc="center left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(output_file(f"figS1_within_path_soc.{ext}"), dpi=300)
    plt.close(fig)


def main() -> list[Check]:
    r = results()
    figure(r)
    checks = checks_of(r)
    show("Fig. S1 and within-path SOC variation", checks)
    return checks


if __name__ == "__main__":
    main()
