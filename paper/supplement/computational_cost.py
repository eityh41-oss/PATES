"""Fig. S6 and "Step Time and Memory", from the stored measurements.

Inputs: ``supplement/step_benchmark.csv`` (one row per timed repetition, idle
A100 and Xeon 8473C; see :mod:`paper.supplement.benchmark_steps`) and
``supplement/closed_loop/eight_gpu_campaign.csv``. Writes
``figS6_step_cost.pdf/png``.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper.common.paths import REPRESENTATIVE, output_file
from paper.supplement import inputs
from paper.supplement.report import Check, show

BINS = (60, 150, 300)
BACKENDS = {"cpu": ("CPU (NumPy)", "#7f7f7f", "D"), "eager": ("GPU eager", "#ff7f0e", "^"),
            "graph": ("GPU CUDA Graph", "#1f77b4", "o")}


def measurements() -> dict[tuple[str, str, int], dict[str, np.ndarray]]:
    """``(system, backend, B)`` -> step times, capture times and peak memory."""
    system_of = {sid: system for system, sid in REPRESENTATIVE.items()}
    out: dict = {}
    for r in inputs.read_csv("supplement", "step_benchmark.csv"):
        entry = out.setdefault((system_of[r["scenario"]], r["backend"], int(r["B"])),
                               {"per_step_ms": [], "capture_s": [], "peak_mem_gb": []})
        for column, values in entry.items():
            if r[column]:
                values.append(float(r[column]))
    return {k: {c: np.array(v) for c, v in e.items()} for k, e in out.items()}


def checks_of(data: dict) -> list[Check]:
    def step_ms(system, backend, bins):
        return float(np.median(data[system, backend, bins]["per_step_ms"]))

    cpu_over_graph = [step_ms(s, "cpu", b) / step_ms(s, "graph", b)
                      for s in REPRESENTATIVE for b in BINS]
    eager = {s: [step_ms(s, "eager", b) / step_ms(s, "graph", b) for b in BINS]
             for s in REPRESENTATIVE}
    spread = {backend: max(100 * (np.max(e["per_step_ms"]) / np.min(e["per_step_ms"]) - 1)
                           for key, e in data.items() if key[1] == backend)
              for backend in BACKENDS}
    capture = [float(np.median(data[s, "graph", b]["capture_s"]))
               for s in REPRESENTATIVE for b in BINS]
    rows = inputs.read_csv("supplement", "closed_loop", "eight_gpu_campaign.csv")
    one = min(float(r["wall_s"]) for r in rows if r["gpus"] == "1")
    eight = min(float(r["wall_s"]) for r in rows if r["gpus"] == "8")
    return [Check("CPU / graph step time, low", 50, min(cpu_over_graph), 0),
            Check("CPU / graph step time, high", 225, max(cpu_over_graph), 0),
            Check("eager / graph, I, B=60", 1.89, eager["I"][0]),
            Check("eager / graph, I, B=300", 1.24, eager["I"][2]),
            Check("eager / graph, II, B=60", 1.26, eager["II"][0]),
            Check("eager / graph, II, B=300", 1.04, eager["II"][2]),
            Check("peak memory, I, B=300 (GB)", 5.14,
                  float(data["I", "graph", 300]["peak_mem_gb"].max())),
            Check("peak memory, II, B=300 (GB)", 13.46,
                  float(data["II", "graph", 300]["peak_mem_gb"].max())),
            Check("graph capture, shortest (s)", 0.30, min(capture)),
            Check("graph capture, longest (s)", 0.48, max(capture)),
            Check("difference between repeats, graph (%)", 0.2, spread["graph"], 1, "<="),
            Check("difference between repeats, eager (%)", 25, spread["eager"], 0),
            Check("difference between repeats, CPU (%)", 16, spread["cpu"], 0),
            Check("eight scenarios, one GPU (s)", 549.14, one),
            Check("eight scenarios, eight GPUs (s)", 73.56, eight),
            Check("speedup on eight GPUs", 7.47, one / eight),
            Check("parallel efficiency (%)", 93.3, 100 * one / eight / 8, 1)]


def figure(data: dict) -> None:
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.7, "pdf.fonttype": 42,
                         "legend.frameon": False, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.5, 4.2), sharex=True)
    for backend, (_, color, marker) in BACKENDS.items():
        for system, line, face in (("I", "-", color), ("II", "--", "white")):
            style = {"color": color, "marker": marker, "ls": line, "mfc": face, "ms": 4,
                     "lw": 1.0}
            top.plot(BINS, [np.median(data[system, backend, b]["per_step_ms"]) for b in BINS],
                     **style)
            if backend != "cpu":
                bottom.plot(BINS, [data[system, backend, b]["peak_mem_gb"].max()
                                   for b in BINS], **style)
    top.set_yscale("log")
    top.set_ylabel("Time per step (ms)")
    top.set_title("(a)", loc="left", fontsize=8)
    bottom.set_ylabel("Peak GPU memory (GB)")
    bottom.set_title("(b)", loc="left", fontsize=8)
    bottom.set_xlabel("Number of SOC bins $B$")
    bottom.set_xticks(BINS)
    bottom.set_ylim(0, 15)
    bottom.text(0.02, 0.97, "Filled: System I; hollow: System II\n"
                "GPU eager and CUDA Graph overlap\nCPU backend: no GPU memory",
                transform=bottom.transAxes, va="top", fontsize=6.5)
    handles = [Line2D([], [], color=c, marker=m, label=label, ms=4)
               for label, c, m in BACKENDS.values()]
    handles += [Line2D([], [], color="black", ls=ls, label=f"System {s}")
                for s, ls in (("I", "-"), ("II", "--"))]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    for ext in ("pdf", "png"):
        fig.savefig(output_file(f"figS6_step_cost.{ext}"), dpi=300)
    plt.close(fig)


def main() -> list[Check]:
    data = measurements()
    figure(data)
    checks = checks_of(data)
    show("Fig. S6 and step cost", checks)
    return checks


if __name__ == "__main__":
    main()
