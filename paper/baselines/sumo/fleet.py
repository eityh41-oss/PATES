"""SUMO runs of the fleet-size study on System II (10k to 100k vehicles).

    python -m paper.baselines.sumo.fleet --fleet 10000 --mode micro --out DIR

This study differs from the 200 scenarios: a vehicle's charging need follows
from the distance driven (not from its speed), it leaves the road as soon as it
reaches its charging edge, and SUMO is driven through TraCI. Reads
``baselines/fleet/`` and ``networks/`` of the paper data. Writes
``station_series.npz``, ``result.json`` and, with ``--link-data``, SUMO edge
data every 300 s (``link_data.xml``). A progress line every 600 simulated
seconds gives the wall-clock time; the paper reads the time to 30 h from it.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from paper.common.paths import data_file

from .common import (
    NETWORK_FILE,
    SERVICE_DT_S,
    edge_lengths,
    read_csv,
    read_routes,
    write_sumocfg,
)
from .hold import StationHold
from .road import Road
from .stations import DiscreteStations, Reentry

PROGRESS_S = 600


class EntryEventController(StationHold):
    """Intercept vehicles when they are on their charging edge."""

    def __init__(self, road, stations, reentry, *, charge_edge_of_path, path_of_vehicle,
                 bin_of_vehicle, allow_teleports=False):
        super().__init__(road, stations, reentry, allow_teleports)
        self.charge_edge_of_path = charge_edge_of_path
        self.path_of_vehicle = path_of_vehicle
        self.initial_bin = bin_of_vehicle

    def collect(self):
        """Call every road step, so that no vehicle waits on the road."""
        self.check_teleports()
        vehicle = self.road.sim.vehicle
        for vid in sorted(set(vehicle.getIDList())):
            if vid in self.intercepted:
                continue
            k = self.path_of_vehicle.get(vid)
            if k is None:
                continue
            route = tuple(vehicle.getRoute(vid))
            index = int(vehicle.getRouteIndex(vid))
            if route[index] != self.charge_edge_of_path[k]:
                continue
            soc_bin = self.initial_bin[vid]
            if self.stations.diverts_bin[soc_bin]:
                self.hold(vid, soc_bin, route[index + 1:])

    def before_admission(self):
        self.collect()


def load_fleet(fleet):
    """Vehicles, stations and each vehicle's SOC on reaching its charging edge."""
    config = json.loads(data_file("baselines", "fleet", "stations.json").read_text())
    routes_file = data_file("baselines", "fleet", f"routes_{fleet}.rou.xml.gz")
    net = data_file("networks", NETWORK_FILE["II"])
    lengths = edge_lengths(net)
    choice = {tuple(r["edges"].split()): (int(r["station_index"]), r["charge_edge"])
              for r in read_csv(data_file("baselines", "fleet", "path_stations.csv.gz"))}
    charge_edges = sorted({edge for _, edge in choice.values()})
    index_of_edge = {e: k for k, e in enumerate(charge_edges)}
    station_of_edge = {edge: station for station, edge in choice.values()}
    plugs = np.zeros(1 + max(station_of_edge.values()))
    for s in config["stations"]:
        if s["station_index"] < plugs.size:
            plugs[s["station_index"]] = s["plugs"]

    n = config["soc_bins"]
    centers = (np.arange(n) + 0.5) / n
    path_of, soc_bin, needs = {}, {}, set()
    for vid, (edges, _) in read_routes(routes_file).items():
        if edges not in choice:
            continue
        _, charge_edge = choice[edges]
        distance = 0.0
        for e in edges:
            distance += lengths[e]
            if e == charge_edge:
                break
        soc = config["initial_soc"] - (distance / 1000.0) / config["range_km"]
        path_of[vid] = index_of_edge[charge_edge]
        soc_bin[vid] = int(np.clip(int(soc * n), 0, n - 1))
        if centers[soc_bin[vid]] < config["service"]["trigger_soc"]:
            needs.add(vid)
    return {
        "net": net, "routes_file": routes_file, "service": config["service"], "soc_bins": n,
        "plugs": plugs, "charge_edges": charge_edges,
        "station_of_path": np.array([station_of_edge[e] for e in charge_edges]),
        "path_of": path_of, "bin_of": soc_bin, "needs_charge": needs,
    }


def build_controller(fleet, sim, allow_teleports):
    service = fleet["service"]
    stations = DiscreteStations(
        station_of_path=fleet["station_of_path"], plugs=fleet["plugs"],
        soc_bins=fleet["soc_bins"], trigger_soc=service["trigger_soc"],
        target_soc=service["target_soc"], battery_kwh=service["battery_kwh"],
        plug_power_kw=service["plug_power_kw"], efficiency=service["efficiency"],
        dt_s=SERVICE_DT_S)
    return EntryEventController(
        Road(sim), stations, Reentry(stations.n_paths, fleet["soc_bins"]),
        charge_edge_of_path=fleet["charge_edges"], path_of_vehicle=fleet["path_of"],
        bin_of_vehicle=fleet["bin_of"], allow_teleports=allow_teleports)


def simulate(ctl, sim, max_seconds, wall_cap_s, start):
    on_road_series, arrived, violations, sec = [], set(), 0, 0
    while sec < max_seconds:
        if wall_cap_s is not None and time.time() - start >= wall_cap_s:
            break
        ctl.collect()
        if sec % SERVICE_DT_S == 0:
            ctl.step(sec // SERVICE_DT_S)
        on_road = set(sim.vehicle.getIDList())
        if sec % SERVICE_DT_S == 0:
            on_road_series.append(len(on_road))
        violations += bool(ctl.external & on_road)
        if int(sim.simulation.getMinExpectedNumber()) == 0 and not ctl.external:
            break
        sim.simulationStep()
        arrived.update(sim.simulation.getArrivedIDList())
        sec += 1
        if sec % PROGRESS_S == 0:
            print(f"PROGRESS wall={time.time() - start:.1f} sec={sec} on_road={len(on_road)} "
                  f"arrived={len(arrived)}", flush=True)
    stopped = bool(int(sim.simulation.getMinExpectedNumber()) or ctl.external)
    return {"seconds": sec, "on_road": on_road_series, "arrived": arrived,
            "violations": violations, "stopped_by_limit": stopped}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fleet", type=int, required=True, choices=range(10000, 100001, 10000))
    ap.add_argument("--mode", choices=("micro", "meso"), required=True)
    ap.add_argument("--allow-teleports", action="store_true",
                    help="continue after a teleport (microscopic runs of 20k and more)")
    ap.add_argument("--link-data", action="store_true",
                    help="write per-edge traffic every 300 s (large XML file)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-seconds", type=int, default=1000000)
    ap.add_argument("--wall-cap-s", type=float,
                    help="stop after this wall time (paper: 3600 meso, 14400 micro)")
    args = ap.parse_args()

    import traci

    start = time.time()
    fleet = load_fleet(args.fleet)
    args.out.mkdir(parents=True, exist_ok=True)
    options = write_sumocfg(args.out, fleet["net"], fleet["routes_file"], mode=args.mode,
                            max_seconds=args.max_seconds,
                            link_data_period=300 if args.link_data else None)
    traci.start(["sumo", *options])
    ctl = build_controller(fleet, traci, args.allow_teleports)
    run = simulate(ctl, traci, args.max_seconds, args.wall_cap_s, start)
    ledger = ctl.ledger_closes()
    traci.close()

    series = ctl.stations.series(run["seconds"] // SERVICE_DT_S + 1)
    series["on_road_veh"] = np.asarray(run["on_road"], dtype=np.float32)
    series["epoch_s"] = np.array([SERVICE_DT_S])
    np.savez_compressed(args.out / "station_series.npz", **series)
    energy = ctl.stations.energy_delivered_kwh
    result = {
        "fleet": args.fleet, "mode": args.mode, "station_vehicles": len(ctl.path_of_vehicle),
        "need_charge": len(fleet["needs_charge"]), "charged_vehicles": len(ctl.intercepted),
        "teleports": ctl.teleports, "simulated_s": run["seconds"],
        "wall_time_s": round(time.time() - start, 1), "battery_energy_kwh": energy,
        "grid_energy_kwh": energy / ctl.stations.efficiency,
        "drained": not run["stopped_by_limit"],
        "checks": {"ledger_closes": ledger, "held_vehicles_never_drove": run["violations"] == 0},
    }
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
