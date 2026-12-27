"""The TAP-UE network and demand of a scenario, from the public files.

Reads ``scenarios/<id>/road.json`` and ``stations.json``, the SUMO network (for
the allowed turns) and ``baselines/demand/`` of the paper data.
"""
from __future__ import annotations

import csv
import gzip
import json
import xml.etree.ElementTree as ET

from paper.common.paths import data_file, system_of
from pates._core.energy import EnergyModel


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def digits16(x):
    """Round to 16 significant digits, the precision of the paper runs' link table."""
    return float(f"{x:.16g}")


def allowed_turns(net_path, link_of_edge, ends):
    """Node-pair turns ``(link a, link b)`` that the SUMO network permits."""
    allowed = set()
    with gzip.open(net_path) as handle:
        for _, el in ET.iterparse(handle, events=("end",)):
            if el.tag == "connection":
                a, b = el.get("from", ""), el.get("to", "")
                if a in link_of_edge and b in link_of_edge:
                    allowed.add((ends[link_of_edge[a]], ends[link_of_edge[b]]))
            el.clear()
    return allowed


def split_stations(links, station_links, allowed):
    """Give every station its own node when several share a downstream node.

    Each station link is cut into the link (now ending at a new node) and a
    zero-length connector to the old head, which keeps length and energy.
    """
    old = {lid: (int(e["from"]), int(e["to"])) for lid, e in links.items()}
    head = {e: e for e in old.values()}
    tail = dict(head)
    node = max(n for e in old.values() for n in e) + 1
    station_nodes = []
    for lid in station_links:
        edge = old[lid]
        links[lid] = dict(links[lid], to=node)
        connector = f"connector_{lid}"
        links[connector] = dict(links[lid], id=connector, length_km=0.0,
                                **{"from": node, "to": edge[1]})
        head[edge] = (edge[0], node)
        tail[edge] = (node, edge[1])
        station_nodes.append(node)
        node += 1
    allowed = {(tail[a], head[b]) for a, b in allowed} \
        | {(head[e], tail[e]) for e in old.values() if head[e] != tail[e]}
    return links, station_nodes, allowed


def station_table(system, links):
    """Station nodes (in station order) and, if given, the station links."""
    rows = read_csv(data_file("baselines", "demand", f"stations_system{len(system)}.csv"))
    if "node" in rows[0]:
        return [int(r["node"]) for r in rows], None
    station_links = [r["link_id"] for r in rows]
    return [int(links[lid]["to"]) for lid in station_links], station_links


def load_network(scenario_id):
    """``(network, config, edge of link id)`` of a scenario."""
    system = system_of(scenario_id)
    folder = data_file("scenarios", scenario_id)
    road = json.loads((folder / "road.json").read_text())
    service = json.loads((folder / "stations.json").read_text())["service"]
    rows = next(iter(road["scenarios"].values()))["network"]["links"]
    links = {str(e["id"]): e for e in rows if not str(e["id"]).startswith(("SRC", "SNK"))}
    ends = {lid: (int(e["from"]), int(e["to"])) for lid, e in links.items()}
    net = data_file("networks", f"system{len(system)}.net.xml.gz")
    table = data_file("networks", f"system{len(system)}_links.csv")
    link_of_edge = {r["sumo_edge_id"]: r["link_id"] for r in read_csv(table)
                    if r["link_id"] in links}
    allowed = allowed_turns(net, link_of_edge, ends)

    station_nodes, station_links = station_table(system, links)
    if len(set(station_nodes)) != len(station_nodes):
        links, station_nodes, allowed = split_stations(links, station_links, allowed)
    ends = {lid: (int(e["from"]), int(e["to"])) for lid, e in links.items()}
    edges = list(ends.values())
    if len(set(edges)) != len(edges):
        raise ValueError("parallel links are not supported")

    model = EnergyModel.from_config(road)
    battery = float(service["battery_kwh"])
    outgoing = {}
    for e in edges:
        outgoing.setdefault(e[0], []).append(e)
    nodes = sorted({n for e in edges for n in e})
    for n in nodes:
        outgoing.setdefault(n, [])
    network = {
        "links": edges, "nodes": nodes, "outgoing": outgoing,
        "t0": {ends[lid]: digits16(float(e["length_km"]) / float(e["vf"]) * 60)
               for lid, e in links.items()},                                # minutes
        "capacity": {ends[lid]: digits16(float(e["capacity"]) * int(e.get("lanes", 1)))
                     for lid, e in links.items()},                          # veh/h, all lanes
    }
    config = {
        "chargers": station_nodes, "battery": battery,
        "trigger": float(service["trigger_soc"]), "target": float(service["target_soc"]),
        "efficiency": float(service["efficiency"]),
        "link_energy": {ends[lid]: float(model.xi(float(e["vf"]))) * float(e["length_km"])
                        / float(e["vf"]) * battery for lid, e in links.items()},
        "forbidden_turns": frozenset((a, b) for a in edges for b in outgoing[a[1]]
                                     if (a, b) not in allowed),
        "omega": 10 / 60,              # value of time per minute
        "evcs_capacity": 5000,         # station delay capacity, veh/h
        "allow_detour": True,
    }
    return network, config, ends


def load_demand(scenario_id):
    """``{hour: [row, ...]}`` of the scenario's demand classes, in solve order."""
    hours = {h: [] for h in range(24)}
    for r in read_csv(data_file("baselines", "demand", f"{scenario_id}.csv.gz")):
        hours[int(r["hour"])].append(r)
    return hours


def hour_problem(rows, config, ends):
    """``(demand, config)`` of one hour: classes and their station link and SOC."""
    demand, socs, stations = {}, [], {}
    for index, r in enumerate(rows):
        w = (int(r["origin"]), int(r["destination"]), index)
        demand[w] = float(r["vehicles"])
        socs.append(float(r["initial_soc"]))
        stations[index] = ends[r["station_link_id"]] if r["station_link_id"] else None
        if stations[index] and stations[index][1] in w[:2]:
            raise ValueError("a designated station must not be the origin or destination")
    return demand, dict(config, soc_classes=socs, station_edge_by_class=stations,
                        min_energy_to_station={})
