"""TAP-UE of one scenario: 24 hourly equilibria and the station power of each hour.

    python -m paper.baselines.tap_ue.run --scenario fine528-v2-05-03 --workers 8 --out DIR

Needs gurobipy with a licence. Each hour's demand is the number of vehicles
departing in that hour, by origin, destination, initial SOC and designated
station. Power (kW, grid side) is path flow (veh/h) times charging energy per
vehicle (kWh). Writes ``DIR/<scenario>.npz`` with ``station_power_kw [S, 24]``,
``station_charging_vehph [S, 24]``, ``grid_power_kw [24]`` and ``hours``, and
compares with the archived ``reference/tap_ue/<scenario>.npz``.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from paper.common.paths import data_file

from .inputs import hour_problem, load_demand, load_network

#: Charging price per grid kWh used in the path cost.
PRICE = 0.1


def solve_hour(network, config, ends, rows):
    """Station power, charging flows and solver facts of one hour."""
    chargers = config["chargers"]
    power = dict.fromkeys(chargers, 0.0)
    charging = dict.fromkeys(chargers, 0.0)
    if not rows:
        return power, charging, {"iterations": 0, "ue_gap": 0.0}
    from .solver import solve_equilibrium  # imports gurobipy

    demand, config = hour_problem(rows, config, ends)
    result = solve_equilibrium(demand, config, network, PRICE)
    for i, w in enumerate(demand):
        for j, (_, charges, _) in enumerate(result["columns"][w]):
            flow = float(result["flows"][i, j])
            for n, kwh in charges.items():
                power[n] += flow * kwh
                charging[n] += flow * int(kwh > 0)
    assigned = sum(result["flows"].values())
    if abs(assigned - sum(demand.values())) > 1e-6:
        raise RuntimeError("assigned flow differs from demand")
    return power, charging, {"iterations": result["iterations"], "ue_gap": result["ue_gap"]}


def run(scenario_id, hours, workers):
    network, config, ends = load_network(scenario_id)
    demand = load_demand(scenario_id)
    chargers = config["chargers"]
    power = np.zeros((len(chargers), 24))
    charging = np.zeros_like(power)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(solve_hour, network, config, ends, demand[h]): h for h in hours}
        start = time.time()
        for job in as_completed(jobs):
            h = jobs[job]
            p, c, info = job.result()
            power[:, h] = [p[n] for n in chargers]
            charging[:, h] = [c[n] for n in chargers]
            print(f"hour {h:02d}: {power[:, h].sum():.3f} kW, {info['iterations']} iterations, "
                  f"gap {info['ue_gap']:.2e}, {time.time() - start:.0f} s", flush=True)
    return power, charging


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--hours", type=int, nargs="+", default=list(range(24)), choices=range(24))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    hours = sorted(set(args.hours))
    power, charging = run(args.scenario, hours, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.scenario}.npz", station_power_kw=power,
                        station_charging_vehph=charging, grid_power_kw=power.sum(axis=0),
                        hours=np.array(hours))
    with np.load(data_file("reference", "tap_ue", f"{args.scenario}.npz")) as ref:
        for name, value in (("station_power_kw", power), ("station_charging_vehph", charging)):
            diff = np.abs(value[:, hours] - ref[name][:, hours]).max()
            print(f"max |{name} - reference| over {len(hours)} hour(s) = {diff:.6g}")


if __name__ == "__main__":
    main()
