"""Table tab:closed-speed and "Closed-Loop Speed Benchmark", from stored timings.

System II, 10,000 to 100,000 vehicles, 30 h. Inputs in
``supplement/closed_loop/``: SUMO wall times on the two servers, the A100
timing runs of PATES (with delays, and two controls), its runs without delays
on an idle RTX 4090 and on shared A100s, the energy check of the timed runs
against Fig. 6 and hourly system power of the three methods. Writes ``tab_closed_loop_speed.csv``.
"""
from __future__ import annotations

import csv

import numpy as np

from paper.common.paths import output_file
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

FLEETS = tuple(range(10000, 100001, 10000))
STEPS_30H = 9000
#: fleet -> SUMO micro, meso (s); speedup micro, meso; same micro, meso; shared micro, meso.
PAPER = {
    10000: (408, 305, 5.30, 3.96, 2.2, 1.8, 3.5, 2.6),
    20000: (788, 581, 10.25, 7.56, 4.6, 3.3, 4.3, 3.2),
    30000: (1157, 802, 15.04, 10.42, 8.2, 5.4, 10.6, 7.4),
    40000: (1466, 1074, 19.05, 13.96, 11.2, 7.0, 9.8, 7.2),
    50000: (1824, 1272, 23.71, 16.53, 13.9, 8.8, 9.4, 6.5),
    60000: (2029, 1504, 26.38, 19.55, 17.7, 10.6, 7.8, 5.8),
    70000: (None, 1722, None, 22.39, None, 12.4, None, 9.7),
    80000: (8830, 1836, None, 23.88, None, 14.3, None, 7.7),
    90000: (None, 2071, None, 26.93, None, 17.9, None, 10.4),
    100000: (3001, 2230, 39.03, 29.00, 31.1, 19.5, 10.8, 8.0),
}
DECIMALS = (0, 0, 2, 2, 1, 1, 1, 1)


def read(name: str) -> list[dict]:
    return inputs.read_csv("supplement", "closed_loop", name)


def by_fleet(name: str) -> dict[int, dict]:
    return {int(r["fleet"]): r for r in read(name)}


def a100_times(variant: str, column: str) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for r in read("pates_a100_timing.csv"):
        if r["variant"] == variant:
            out.setdefault(int(r["fleet"]), []).append(float(r[column]))
    return out


def no_delay_runs(gpu: str) -> dict[int, list[tuple[float, int]]]:
    """``fleet -> [(solve time s, steps)]`` of the runs without junction delays."""
    out: dict[int, list] = {}
    for r in read("pates_no_delay_timing.csv"):
        if r["gpu"] == gpu:
            out.setdefault(int(r["fleet"]), []).append((float(r["solve_s"]), int(r["steps"])))
    return out


def table() -> dict[int, list]:
    """The rows of tab:closed-speed; ``None`` where no value is reported."""
    first, second = by_fleet("sumo_wall_time.csv"), by_fleet("sumo_wall_time_second_server.csv")
    solve = a100_times("main", "solve_s")
    best = {}
    for gpu in ("rtx4090_idle", "a100_shared"):
        runs = no_delay_runs(gpu)
        best[gpu] = {n: STEPS_30H * min(v)[0] / min(v)[1] for n, v in runs.items()}

    def ratio(value: str, seconds: float):
        return float(value) / seconds if value else None

    rows = {}
    for n in FLEETS:
        row = first[n]
        completed = row["micro_status"] == "completed"
        micro = row["micro_wall_30h_s"] if completed else ""
        median = float(np.median(solve[n]))
        rows[n] = [float(row["micro_wall_30h_s"]) if row["micro_wall_30h_s"] else None,
                   float(row["meso_wall_30h_s"]),
                   ratio(micro, median), ratio(row["meso_wall_30h_s"], median),
                   ratio(second[n]["micro_wall_30h_s_server2"], best["rtx4090_idle"][n]),
                   ratio(second[n]["meso_wall_30h_s_server2"], best["rtx4090_idle"][n]),
                   ratio(micro, best["a100_shared"][n]),
                   ratio(row["meso_wall_30h_s"], best["a100_shared"][n])]
    return rows


def table_checks(rows: dict) -> list[Check]:
    checks = []
    for n, paper in PAPER.items():
        for i, (expected, value) in enumerate(zip(paper, rows[n], strict=True)):
            if expected is not None and value is not None:
                checks.append(Check(f"{n // 1000}k column {i + 1}", expected, value, DECIMALS[i]))
    return checks


def timing_checks() -> list[Check]:
    solve, process = a100_times("main", "solve_s"), a100_times("main", "process_s")
    every = np.concatenate(list(solve.values()))
    process_median = {n: np.median(v) for n, v in process.items()}
    first = by_fleet("sumo_wall_time.csv")
    micro = [float(r["micro_wall_30h_s"]) / process_median[n] for n, r in first.items()
             if r["micro_status"] == "completed"]
    meso = [float(r["meso_wall_30h_s"]) / process_median[n] for n, r in first.items()]
    checks = [Check("A100 runs", 30, every.size, 0),
              Check("median solve time, lowest fleet (s)", 76.9,
                    min(np.median(v) for v in solve.values()), 1),
              Check("median solve time, highest fleet (s)", 76.9,
                    max(np.median(v) for v in solve.values()), 1),
              Check("shortest run (s)", 76.87, every.min()),
              Check("longest run (s)", 76.98, every.max()),
              *check_row("process time, range of medians (s)", (85.6, 86.9),
                         (min(process_median.values()), max(process_median.values())), 1),
              *check_row("speedup on process time, micro", (4.8, 34.5), (min(micro), max(micro)), 1),
              *check_row("speedup on process time, meso", (3.6, 25.7), (min(meso), max(meso)), 1)]
    nosta, off = a100_times("nosta", "solve_s"), a100_times("off", "solve_s")
    plain = [np.median(v) for v in nosta.values()]
    main_plain = [np.median(solve[n]) / np.median(v) for n, v in nosta.items()]
    return [*checks,
            Check("no station recording, low (s)", 63.7, min(plain), 1),
            Check("no station recording, high (s)", 63.8, max(plain), 1),
            Check("recording adds (%)", 21, 100 * (float(np.median(main_plain)) - 1), 0),
            Check("no recording, no delay, 10k (s)", 62.6, float(np.median(off[10000])), 1),
            Check("delays add (%)", 1.7,
                  100 * (np.median(nosta[10000]) / np.median(off[10000]) - 1), 1)]


def other_gpu_checks() -> list[Check]:
    idle = no_delay_runs("rtx4090_idle")
    per_step = [1000 * np.median([w / s for w, s in v]) for v in idle.values()]
    spread = max((max(w for w, _ in v) - min(w for w, _ in v)) / min(w for w, _ in v)
                 for v in idle.values())
    total = [STEPS_30H * min(v)[0] / min(v)[1] for v in idle.values()]
    steps = [v[0][1] for v in idle.values()]
    idle_a100_step = 62.7 / STEPS_30H
    shared = [w / n / idle_a100_step for v in no_delay_runs("a100_shared").values() for w, n in v]
    return [Check("runs on shared A100s", 30, len(shared), 0),
            *check_row("shared A100 step time over idle", (1.7, 5.4),
                       (min(shared), max(shared)), 1),
            Check("RTX 4090, 9,000 steps (about, s)", 95, float(np.median(total)), 0),
            *check_row("RTX 4090 step cost range (ms)", (10.56, 10.59),
                       (min(per_step), max(per_step))),
            Check("variation of step cost (%)", 0.4,
                  100 * (max(per_step) / min(per_step) - 1), 1, "<="),
            Check("difference between repeats (%)", 0.3, 100 * spread, 1, "<="),
            Check("fewest steps (thousands)", 7, min(steps) / 1000, 0),
            Check("most steps (thousands)", 53, max(steps) / 1000, 0)]


def energy_checks() -> list[Check]:
    """30-h grid energy: timed runs against Fig. 6, and PATES against the SUMO modes."""
    difference = max(float(r["relative_difference_to_fig6_run"])
                     for r in read("pates_a100_energy_check.csv"))
    energy: dict = {}
    for r in read("energy_30h_hourly.csv"):
        key = r["method"], int(r["fleet"])
        energy[key] = energy.get(key, 0.0) + float(r["system_load_kw"])
    status = by_fleet("sumo_wall_time.csv")
    errors = {mode: [100 * (energy["pates", n] / energy[mode, n] - 1) for n in FLEETS
                     if (mode, n) in energy
                     and (mode == "sumo-meso" or status[n]["micro_status"] == "completed")]
              for mode in ("sumo-micro", "sumo-meso")}
    return [Check("energy difference to Fig. 6 below (1e-14 units)", 1, difference / 1e-14, 0,
                  "<="),
            *check_row("energy error range, micro (%)", (-0.415, -0.092),
                       (min(errors["sumo-micro"]), max(errors["sumo-micro"])), 3),
            *check_row("energy error range, meso (%)", (-0.415, -0.118),
                       (min(errors["sumo-meso"]), max(errors["sumo-meso"])), 3)]


def seed_section_check(rows: dict) -> list[Check]:
    """Sec. "Station Energy Timing" says mesoscopic SUMO ran 4 to 29 times slower."""
    meso = [row[3] for row in rows.values()]
    return check_row("meso slower over 30 h (seed-test text)", (4, 29), (min(meso), max(meso)), 0)


def main() -> list[Check]:
    rows = table()
    with open(output_file("tab_closed_loop_speed.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("fleet", "sumo_micro_s", "sumo_meso_s", "speedup_micro",
                         "speedup_meso", "same_micro", "same_meso", "shared_micro",
                         "shared_meso"))
        writer.writerows((n, *("" if v is None else f"{v:.4f}" for v in r))
                         for n, r in rows.items())
    checks = (table_checks(rows) + timing_checks() + other_gpu_checks() + energy_checks()
              + seed_section_check(rows))
    show("tab:closed-speed and text", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
