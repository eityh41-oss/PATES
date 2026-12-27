"""Fig. S4 and Table tab:s4: SOC discretisation on one deterministic path.

A pulse of 1000 vehicles crosses 50 links of 0.4 km at 40 km/h. The road
engine of ``pates`` is stepped directly; vehicles leaving the path are sorted by
SOC bin and tested against the station admission rule of ``pates``. No input
files. Writes ``figS4_soc_grid.pdf/png`` and ``tab_soc_discretization.csv``.

``dN`` is the diverted minus the true number of vehicles, ``D`` the energy error
with the nominal target SOC, ``T`` the error added by the target bin centre.
"""
from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from paper.common.paths import output_file
from paper.supplement.report import Check, show
from pates._core.closed_loop.station_service import ServiceSchedule
from pates._core.state_env import TrafficEnergyStateEnv

#: Energy use of this experiment at the path speed (kWh/km): 0.10 for rolling,
#: 4 kW of auxiliaries and 6e-6 v^2 for drag.
KWH_PER_KM = 0.10 + 4.0 / 40.0 + 6.0e-6 * 40.0 ** 2
BATTERY_KWH, TRIGGER, TARGET = 84.7, 0.3, 0.8
LINKS, LINK_KM, SPEED = 50, 0.4, 40.0
LANES = 1000  # keeps the pulse in the free-flow branch
VEHICLES, UNIFORM_WIDTH = 1000.0, 0.10
BINS = (20, 50, 60, 100, 200, 300, 400)
STEPS_S = (3, 6, 12, 24)
#: case -> (true arrival SOC, uniform)
CASES = {"a": (0.31, False), "b": (0.40, False), "c": (0.31, True)}
#: (case, B) -> dN, D, T at a 12-s step.
PAPER = {("a", 60): (345.95, 15340.05, 244.18), ("a", 300): (246.18, 10613.21, 34.75),
         ("b", 60): (3.97, 173.05, 2.80), ("b", 300): (0.00, 0.00, 0.00),
         ("c", 60): (-0.34, 359.78, 282.09), ("c", 300): (0.00, 77.35, 56.47)}


def xi_ref() -> float:
    """Battery fraction used per hour at the path speed."""
    return KWH_PER_KM * SPEED / BATTERY_KWH


def energy_config() -> dict:
    """A constant efficiency that gives :func:`xi_ref` at the path speed."""
    return {"model": "polynomial", "omega": [0.0, 0.0, 0.0, 0.0, 1.0],
            "L_max_km": SPEED / xi_ref(), "battery_kwh": BATTERY_KWH}


def configuration(bins: int, dt_s: int, soc0: float, uniform: bool, folder: Path) -> dict:
    """Road configuration of the single path, with the pulse as its demand."""
    numerics = {"dt_minutes": dt_s / 60.0, "num_soc_bins": bins, "boundary_mode": "deplete"}
    links = [{"id": f"L{i}", "from": i, "to": i + 1, "length_km": LINK_KM, "lanes": LANES,
              "vf": SPEED} for i in range(LINKS)]
    scenario = {
        "horizon_minutes": 600.0, "numerics": numerics, "arrival_soc": soc0,
        "energy_speed_mode": "fixed", "energy_speed_ref_kmh": SPEED,
        "network": {"links": links,
                    "paths": [{"id": "p1", "links": [x["id"] for x in links],
                               "proportion": 1.0}],
                    "arrivals": {"L0": VEHICLES / (dt_s / 3600.0)}},
    }
    if uniform:  # a normal this wide, truncated, is a uniform distribution
        table = folder / f"soc_{bins}_{dt_s}.csv"
        table.write_text("path_id,mean_soc,std_soc,lower_soc,upper_soc\n"
                         f"1,{soc0},1000000.0,{soc0 - UNIFORM_WIDTH / 2},"
                         f"{soc0 + UNIFORM_WIDTH / 2}\n", encoding="utf-8")
        scenario["per_path_soc_distribution"] = {"enabled": True, "file": str(table),
                                                 "path_id_prefix": "p"}
    fd = {"vf": SPEED, "capacity": 1474.0, "kc": 46.1, "kj": 143.0}
    return {"energy": energy_config(), "numerics": numerics, "fd_default": fd,
            "observables": {"low_soc_threshold": 0.85}, "scenarios": {"path": scenario}}


def drain(composition: np.ndarray, courant: float) -> np.ndarray:
    """One upwind step of consumption: a share ``courant`` of each bin moves down."""
    moved = courant * composition
    out = composition - moved
    out[:-1] += moved[1:]
    return out


def exit_by_bin(env: TrafficEnergyStateEnv, dt_h: float, max_steps: int) -> np.ndarray:
    """Vehicles leaving the path per SOC bin, over the whole pulse.

    The engine books exit totals only, so the split by bin is rebuilt from the
    flows of the step with the engine's own transport update and checked
    against the totals.
    """
    last = env.net.link_index[f"L{LINKS - 1}"]
    leaving = np.zeros(env.B)
    for step in range(max_steps):
        before = env.x.copy()
        env.step()
        if step == 0:
            env.arrival_scale[:] = 0.0  # the pulse lasts one step
        flows = env._last_flows
        courant = float(env._net_drift_courant(flows["xi"])[last])
        moved = drain(before[last, 0, :].copy(), -courant)
        rate = float(flows["out_flux_r"][env.net.row_of[(last, 0)]].sum())
        total = float(moved.sum())
        share = (min(rate * dt_h, total) * (moved / total)
                 if rate > 0.0 and total > 0.0 else np.zeros(env.B))
        if abs(share.sum() - env.last_exit_count) > 1e-9 * VEHICLES:
            raise RuntimeError("exit split disagrees with the engine")
        leaving += share
        if leaving.sum() >= VEHICLES * (1 - 1e-10):
            break
    return leaving


def true_values(arrival: float, uniform: bool) -> tuple[float, float]:
    """Vehicles below the threshold and their energy request (kWh)."""
    if not uniform:
        below = VEHICLES if arrival < TRIGGER else 0.0
        return below, BATTERY_KWH * below * (TARGET - arrival)
    low, high = arrival - UNIFORM_WIDTH / 2, arrival + UNIFORM_WIDTH / 2
    top = min(TRIGGER, high)
    below = VEHICLES * float(np.clip((TRIGGER - low) / (high - low), 0.0, 1.0))
    energy = (BATTERY_KWH * VEHICLES / (high - low)
              * ((TARGET * top - top ** 2 / 2) - (TARGET * low - low ** 2 / 2)))
    return below, energy if top > low else 0.0


def run(case: str, bins: int, dt_s: int, folder: Path) -> tuple[float, float, float]:
    """``(dN, D, T)`` of one run."""
    arrival, uniform = CASES[case]
    dt_h = dt_s / 3600.0
    travel_h = LINKS * LINK_KM / SPEED
    soc0 = arrival + xi_ref() * travel_h
    cfg = configuration(bins, dt_s, soc0, uniform, folder)
    env = TrafficEnergyStateEnv(cfg, "path")
    leaving = exit_by_bin(env, dt_h, round(3.0 * travel_h / dt_h) + 50)
    station = ServiceSchedule(soc_bins=bins, trigger_soc=TRIGGER, target_soc=TARGET,
                              battery_kwh=BATTERY_KWH, plug_power_kw=120.0, efficiency=0.95,
                              dt_s=dt_s, soc_centers=env.soc_centers)
    centres, admitted = station.centers, station.diverts_bin
    release = float(centres[station.release_bin])
    below, energy = true_values(arrival, uniform)
    diverted = float(leaving[admitted].sum())
    nominal = BATTERY_KWH * float((leaving[admitted] * (TARGET - centres[admitted])).sum())
    return diverted - below, nominal - energy, BATTERY_KWH * diverted * (release - TARGET)


def results() -> dict[tuple[str, int, int], tuple[float, float, float]]:
    with tempfile.TemporaryDirectory() as folder:
        return {(c, b, dt): run(c, b, dt, Path(folder))
                for c in CASES for b in BINS for dt in STEPS_S}


def figure(values: dict) -> None:
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.linewidth": 0.7,
                         "pdf.fonttype": 42, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    styles = {3: ("#1f77b4", "o"), 6: ("#ff7f0e", "^"), 12: ("#9467bd", "s"),
              24: ("#7f7f7f", "D")}
    notes = {"a": "(a) Point arrival SOC 0.31", "b": "(b) Point arrival SOC 0.40",
             "c": "(c) Uniform arrival SOC 0.26\u20130.36"}
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 4.6), sharex=True)
    for ax, case in zip(axes, CASES, strict=True):
        for dt, (color, marker) in styles.items():
            ax.plot(BINS, [values[case, b, dt][0] for b in BINS], color=color, marker=marker,
                    ms=3.5, mfc="white", lw=1.0, label=f"$\\Delta t$ = {dt} s")
        for grid in (60, 300):
            ax.axvline(grid, color="0.85", lw=3, zorder=0)
        ax.axhline(0, color="0.5", lw=0.7, ls="--")
        ax.set_title(notes[case], fontsize=8, loc="left")
        ax.set_ylabel("Trigger error (veh)")
    axes[0].legend(ncol=2, fontsize=7)
    axes[2].set_xscale("log")
    axes[2].set_xticks(BINS)
    axes[2].set_xticklabels([str(b) for b in BINS], fontsize=7)
    axes[2].minorticks_off()
    axes[2].set_xlabel("Number of SOC bins $B$")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(output_file(f"figS4_soc_grid.{ext}"), dpi=300)
    plt.close(fig)


def main() -> list[Check]:
    values = results()
    figure(values)
    with open(output_file("tab_soc_discretization.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("case", "soc_bins", "road_step_s", "dN_veh", "D_kwh", "T_kwh"))
        writer.writerows((c, b, dt, *(f"{v:.6f}" for v in row))
                         for (c, b, dt), row in values.items())
    checks = []
    for (case, bins), paper in PAPER.items():
        for name, expected, value in zip(("dN", "D", "T"), paper, values[case, bins, 12],
                                         strict=True):
            checks.append(Check(f"case {case}, B={bins}, {name}", expected, value))
    checks.append(Check("excess count at B=60, case a (about)", 346, values["a", 60, 12][0], 0))
    show("tab:s4 and Fig. S4", checks)
    return checks


if __name__ == "__main__":
    main()
