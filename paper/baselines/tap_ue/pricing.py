"""Price one demand class: cheapest path with the threshold charging policy.

Part of the column-generation TAP-UE solver; base solver author: Tao Qian.

First the exact shortest walks of :mod:`.shortest`. If they give no certified
column, the same problem is solved as a mixed-integer program on the edge-state
graph, where a state is the last link used; a simple path there may pass a node
twice (a detour to the station) but never a link.
"""
from __future__ import annotations

from .policy import initial_energy, replay, station_edges
from .shortest import certified_shortest


def price_edge_state(w, prices, vn, va, config, network):
    """Mixed-integer pricing on the edge-state graph, projected back to links."""
    from .milp import price_milp

    links = network["links"]
    event = next(iter(station_edges(w, config)), None)
    state = {e: i + 1 for i, e in enumerate(links)}
    origin, destination = len(links) + 1, len(links) + 2
    link_of = {}                      # edge-state arc -> road link (None: connector)
    for e in network["outgoing"].get(w[0], []):
        link_of[origin, state[e]] = e
    for e in links:
        for f in network["outgoing"].get(e[1], []):
            if (e, f) not in config["forbidden_turns"]:
                link_of[state[e], state[f]] = f
        if e[1] == w[1]:
            link_of[state[e], destination] = None
    if w[0] == w[1] and event is None:
        link_of[origin, destination] = None
    arcs = list(link_of)
    charger = state[event] if event else None
    local = dict(config, allow_detour=False, initial_kwh=initial_energy(w, config),
                 chargers=[charger] if event else [],
                 station_edges=[a for a in arcs if a[1] == charger] if event else [],
                 link_energy={a: config["link_energy"][old] if old else 0.0
                              for a, old in link_of.items()},
                 forbidden_turns=frozenset())
    graph = {
        "links": arcs, "nodes": list(range(1, destination + 1)),
        "t0": {a: network["t0"][old] if old else 0.0 for a, old in link_of.items()},
        "capacity": {a: network["capacity"][old] if old else 1.0 for a, old in link_of.items()},
    }
    nodes = graph["nodes"]
    path, charges, cost = price_milp(
        (origin, destination), {charger: prices[event[1]]} if event else {},
        {n: (vn[event[1]] if event and n == charger else 0.0) for n in nodes},
        {a: va[old] if old else 0.0 for a, old in link_of.items()}, local, graph)
    successor = dict(path)
    projected, current = [], origin
    while current != destination:
        nxt = successor[current]
        if link_of[current, nxt]:
            projected.append(link_of[current, nxt])
        current = nxt
    audit = replay(projected, w, config)
    if abs(sum(audit.values()) - sum(charges.values())) > 1e-7:
        raise RuntimeError("charging energy changed in the projection to road links")
    return projected, audit, cost


def price_path(w, prices, vn, va, config, network):
    """The cheapest column ``(ordered path, {charger: grid kWh}, cost)`` of ``w``."""
    column = certified_shortest(w, prices, vn, va, config, network)
    if column is None:
        column = price_edge_state(w, prices, vn, va, config, network)
    return column
