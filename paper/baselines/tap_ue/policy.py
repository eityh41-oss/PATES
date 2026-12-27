"""The charging rule of TAP-UE, shared by the path pricing and the result audit.

Part of the column-generation TAP-UE solver; base solver author: Tao Qian.

A path is a list of directed links ``(i, j)``. Link energy is fixed for a solve.
Only the designated station link of a demand class is considered: a vehicle that
reaches its end below the trigger SOC charges to the target SOC there. Returned
charging amounts are grid-side kWh.

A demand class ``w`` is ``(origin, destination, class index)``; the edge-state
graph of :mod:`.layered` uses ``(origin, destination)``.
"""
from __future__ import annotations


def initial_energy(w, config):
    """Battery energy (kWh) at the origin."""
    if len(w) == 3:
        return config["battery"] * float(config["soc_classes"][w[2]])
    return config["initial_kwh"]


def station_edges(w, config):
    """The designated station link of ``w`` as a set with at most one element."""
    if len(w) == 3:
        edge = config["station_edge_by_class"][w[2]]
        return set() if edge is None else {edge}
    return set(config["station_edges"])


def replay(path, w, config):
    """Apply the charging rule along ``path``; raises ``ValueError`` if it is not feasible.

    No edge may repeat; nodes may repeat only if ``config["allow_detour"]``.
    Energy exactly at the trigger means no charging.
    """
    battery, trigger, target = config["battery"], config["trigger"], config["target"]
    energy = initial_energy(w, config)
    if not 0.0 <= energy <= battery:
        raise ValueError("initial SOC outside the battery bounds")
    edges = station_edges(w, config)
    seen, used = {w[0]}, set()
    current, considered = w[0], False
    charges = {n: 0.0 for n in config["chargers"]}
    for edge in path:
        if edge[0] != current or edge in used or (edge[1] in seen and not config["allow_detour"]):
            raise ValueError("path must be connected and simple")
        used.add(edge)
        energy -= config["link_energy"][edge]
        if energy < -1e-8:
            raise ValueError("vehicle runs out of energy")
        current = edge[1]
        seen.add(current)
        if edge in edges and not considered:
            considered = True
            if energy < trigger * battery - 1e-10:
                charges[current] = (target * battery - energy) / config["efficiency"]
                energy = target * battery
    if edges and not considered:
        raise ValueError("path misses the designated station")
    if current != w[1]:
        raise ValueError("path does not end at the destination")
    return charges
