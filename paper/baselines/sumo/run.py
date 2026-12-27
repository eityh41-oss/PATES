"""SUMO reference of one of the 200 scenarios (the SUMO series of the accuracy study).

    python -m paper.baselines.sumo.run --scenario fine528-v2-05-03 --mode micro --out DIR

Reads ``scenarios/<id>/`` (road.json, stations.json, vehicles.csv.gz,
routes.rou.xml.gz) and ``networks/`` of the paper data. Writes
``station_series.npz`` (``load_kw``, ``arrivals_veh``, ``queue_veh``
[station, step], ``on_road_veh`` [step], ``epoch_s``) and ``result.json``, and
compares ``load_kw`` with the archived reference if there is one.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from paper.common.paths import data_file, system_of
from pates._core.energy import EnergyModel

from .common import (
    NETWORK_FILE,
    SERVICE_DT_S,
    edge_lengths,
    read_csv,
    read_routes,
    write_sumocfg,
)
from .controller import ExitEventController
from .road import SubscribedRoad
from .stations import DiscreteStations, Reentry

#: SOC grid on which the reference decides who charges and how much.
SOC_BINS = 300


def load_scenario(scenario_id):
    """Everything the run needs, from the public scenario files."""
    system = system_of(scenario_id)
    folder = data_file("scenarios", scenario_id)
    config = json.loads((folder / "stations.json").read_text())
    road = json.loads((folder / "road.json").read_text())
    net = data_file("networks", NETWORK_FILE[system])
    links = data_file("networks", f"system{len(system)}_links.csv")
    edge_of_link = {r["link_id"]: r["sumo_edge_id"] for r in read_csv(links)}
    edge_of_path = {p["path_id"]: edge_of_link[p["charge_link_id"]] for p in config["paths"]}
    station_of_edge = {edge_of_path[p["path_id"]]: int(p["station_index"])
                       for p in config["paths"]}
    charge_edges = sorted(station_of_edge)
    index_of_edge = {e: k for k, e in enumerate(charge_edges)}
    plugs = np.zeros(1 + max(s["station_index"] for s in config["stations"]))
    for s in config["stations"]:
        plugs[s["station_index"]] = s["plugs"]

    vehicles = {r["id"]: r for r in read_csv(folder / "vehicles.csv.gz")}
    routes, types, path_of, soc0 = {}, {}, {}, {}
    for vid, (edges, vtype) in read_routes(folder / "routes.rou.xml.gz").items():
        row = vehicles[vid]
        routes[vid] = edges
        soc0[vid] = float(row["initial_soc"])
        if vtype:
            types[vid] = vtype
        if row["path"] in edge_of_path:
            path_of[vid] = index_of_edge[edge_of_path[row["path"]]]
    return {
        "net": net, "routes_file": folder / "routes.rou.xml.gz", "lengths": edge_lengths(net),
        "energy": EnergyModel.from_config(road), "service": config["service"], "plugs": plugs,
        "charge_edges": charge_edges,
        "station_of_path": np.array([station_of_edge[e] for e in charge_edges]),
        "routes": routes, "types": types, "path_of": path_of, "soc0": soc0,
    }


def build_controller(scenario, sim, allow_teleports):
    service = scenario["service"]
    stations = DiscreteStations(
        station_of_path=scenario["station_of_path"], plugs=scenario["plugs"], soc_bins=SOC_BINS,
        trigger_soc=service["trigger_soc"], target_soc=service["target_soc"],
        battery_kwh=service["battery_kwh"], plug_power_kw=service["plug_power_kw"],
        efficiency=service["efficiency"], dt_s=SERVICE_DT_S)
    return ExitEventController(
        SubscribedRoad(sim), stations, Reentry(stations.n_paths, SOC_BINS),
        energy=scenario["energy"], charge_edge_of_path=scenario["charge_edges"],
        path_of_vehicle=scenario["path_of"], route_of_vehicle=scenario["routes"],
        soc0_of_vehicle=scenario["soc0"], type_of_vehicle=scenario["types"],
        edge_length_m=scenario["lengths"], allow_teleports=allow_teleports)


def simulate(ctl, sim, max_seconds, wall_cap_s):
    """Run until the network and the stations are empty; returns the loop record."""
    start = time.time()
    on_road, arrived, violations, sec = [], set(), 0, 0
    while sec < max_seconds:
        if wall_cap_s is not None and time.time() - start >= wall_cap_s:
            break
        ctl.collect()
        if sec % SERVICE_DT_S == 0:
            ctl.step(sec // SERVICE_DT_S)
            on_road.append(ctl.road.running_count())
        if int(sim.simulation.getMinExpectedNumber()) == 0 and not ctl.external:
            break
        sim.simulationStep()
        sec += 1
        got = ctl.road.arrived()
        arrived.update(got)
        violations += bool(ctl.external & set(got))   # a held vehicle must not drive
        ctl.on_arrived(got)
    return {"seconds": sec, "on_road": on_road, "arrived": arrived, "violations": violations,
            "wall_time_s": time.time() - start,
            "stopped_by_limit": bool(int(sim.simulation.getMinExpectedNumber()) or ctl.external)}


def summarize(ctl, run, scenario):
    finished = run["arrived"] | ctl.retired
    checks = {
        "ledger_closes": ctl.ledger_closes(),
        "held_vehicles_never_drove": run["violations"] == 0,
        "every_station_vehicle_decided": ctl.decided == set(ctl.path_of_vehicle),
    }
    drained = not run["stopped_by_limit"] and set(scenario["routes"]) <= finished
    return {
        "vehicles": len(scenario["routes"]), "station_vehicles": len(ctl.path_of_vehicle),
        "charged_vehicles": len(ctl.intercepted), "teleports": ctl.teleports,
        "simulated_s": run["seconds"], "wall_time_s": round(run["wall_time_s"], 1),
        "battery_energy_kwh": ctl.stations.energy_delivered_kwh,
        "grid_energy_kwh": ctl.stations.energy_delivered_kwh / ctl.stations.efficiency,
        "drained": drained, "checks": checks,
    }


def compare(series, reference):
    """Largest absolute difference of ``load_kw`` from an archived series."""
    with np.load(reference) as z:
        ref = z["load_kw"]
    if ref.shape != series["load_kw"].shape:
        print(f"reference shape {ref.shape} differs from this run {series['load_kw'].shape}")
        return
    print(f"max |load_kw - reference| = {np.abs(series['load_kw'] - ref).max():.6g} kW "
          f"({reference.parent.name})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--mode", choices=("micro", "meso"), required=True)
    ap.add_argument("--allow-teleports", action="store_true",
                    help="continue after a teleport (39 microscopic runs of the paper)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-seconds", type=int, default=350000)
    ap.add_argument("--wall-cap-s", type=float)
    args = ap.parse_args()

    import libsumo

    scenario = load_scenario(args.scenario)
    args.out.mkdir(parents=True, exist_ok=True)
    options = write_sumocfg(args.out, scenario["net"], scenario["routes_file"],
                            mode=args.mode, max_seconds=args.max_seconds)
    libsumo.start(["sumo", *options, "--step-length", "1.0"])
    ctl = build_controller(scenario, libsumo, args.allow_teleports)
    run = simulate(ctl, libsumo, args.max_seconds, args.wall_cap_s)
    result = summarize(ctl, run, scenario)
    libsumo.close()

    series = ctl.stations.series(run["seconds"] // SERVICE_DT_S + 1)
    series["on_road_veh"] = np.asarray(run["on_road"], dtype=np.float32)
    series["epoch_s"] = np.array([SERVICE_DT_S])
    np.savez_compressed(args.out / "station_series.npz", **series)
    (args.out / "result.json").write_text(json.dumps(
        {"scenario": args.scenario, "mode": args.mode, **result}, indent=2))
    print(json.dumps(result))
    folder = "sumo_meso" if args.mode == "meso" else \
        "sumo_micro_teleport" if args.allow_teleports else "sumo_micro"
    try:
        compare(series, data_file("reference", folder, f"{args.scenario}.npz"))
    except FileNotFoundError:
        print(f"no archived series in reference/{folder} for this scenario")


if __name__ == "__main__":
    main()
