"""Junction turn delays from a SUMO network.

A vehicle that turns brakes from the speed limit ``v_a`` of its approach edge to
the speed ``v_e`` of the internal junction lane and accelerates again. With the
SUMO passenger-car deceleration and acceleration, the time lost is::

    delay = max(0, v_a - v_e) / 2 * (1 / decel + 1 / accel)

:func:`turn_delays_from_sumo_net` reads both speeds from a ``.net.xml`` file and
returns rows for ``network.turn_delays`` in the road configuration. No parameter
is fitted. Connections without an internal lane have no delay.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

#: SUMO passenger-car defaults, m/s^2.
SUMO_ACCEL = 2.6
SUMO_DECEL = 4.5


def _read_net(net_file: str | Path):
    """Return edge lengths, edge speeds, lane speeds and the connections (SI units)."""
    length: dict[str, float] = {}
    edge_speed: dict[str, float] = {}
    lane_speed: dict[str, float] = {}
    connections: list[tuple[str, str, str]] = []
    for _, el in ET.iterparse(str(net_file), events=("end",)):
        if el.tag == "edge":
            lanes = el.findall("lane")
            for lane in lanes:
                lane_speed[lane.get("id")] = float(lane.get("speed"))
            if el.get("function") != "internal" and lanes:
                length[el.get("id")] = float(lanes[0].get("length"))
                edge_speed[el.get("id")] = max(float(lane.get("speed")) for lane in lanes)
            el.clear()
        elif el.tag == "connection":
            if el.get("via"):
                connections.append((el.get("from"), el.get("to"), el.get("via")))
            el.clear()
    return length, edge_speed, lane_speed, connections


def turn_delays_from_sumo_net(
    net_file: str | Path,
    links: Iterable[Mapping[str, Any]],
    edge_of_link: Mapping[str, str] | None = None,
    *,
    accel: float = SUMO_ACCEL,
    decel: float = SUMO_DECEL,
    length_tolerance_m: float = 1.0,
) -> list[dict[str, Any]]:
    """Build ``network.turn_delays`` rows from a SUMO network.

    Parameters
    ----------
    net_file:
        SUMO ``.net.xml`` file.
    links:
        The ``network.links`` rows of the road configuration.
    edge_of_link:
        SUMO edge id of each link id. Links that are not in the mapping (for
        example artificial source and sink links) get no delay. ``None`` means
        that link ids equal SUMO edge ids.
    accel, decel:
        Acceleration and deceleration in m/s^2.
    length_tolerance_m:
        Largest accepted difference between a link and its SUMO edge.

    Returns
    -------
    list of dict
        ``{"from": link id, "to": link id, "delay_s": seconds}`` for every
        movement with a positive delay. If several lanes serve a movement, the
        largest delay is used.

    Raises
    ------
    ValueError
        If the mapping names an edge that the network does not have, maps two
        links to one edge, matches no link, or pairs a link with an edge of a
        different length. A wrong mapping would silently put delays on the wrong
        movements.
    """
    if not (accel > 0 and decel > 0):
        raise ValueError("accel and decel must be positive")
    length, edge_speed, lane_speed, connections = _read_net(net_file)
    rows = {str(row["id"]): row for row in links}
    if edge_of_link is None:
        mapping = {lid: lid for lid in rows if lid in length}
    else:
        mapping = {str(k): str(v) for k, v in edge_of_link.items() if str(k) in rows}
        missing = sorted({e for e in mapping.values() if e not in length})
        if missing:
            raise ValueError(f"edge_of_link names {len(missing)} edge(s) that are not in "
                             f"{net_file}, for example {missing[:3]}")
    if not mapping:
        raise ValueError(f"no link matches an edge of {net_file}; give edge_of_link")
    link_of_edge = {e: lid for lid, e in mapping.items()}
    if len(link_of_edge) != len(mapping):
        raise ValueError("edge_of_link maps two links to the same edge")
    wrong = [lid for lid, e in mapping.items()
             if abs(float(rows[lid]["length_km"]) * 1000.0 - length[e]) > length_tolerance_m]
    if wrong:
        lid = wrong[0]
        raise ValueError(
            f"{len(wrong)} of {len(mapping)} mapped links differ from their SUMO edge by more "
            f"than {length_tolerance_m} m, for example link {lid!r} "
            f"({float(rows[lid]['length_km']) * 1000.0:.1f} m) and edge {mapping[lid]!r} "
            f"({length[mapping[lid]]:.1f} m); the link-to-edge mapping is probably wrong")
    delay: dict[tuple[str, str], float] = {}
    for a, b, via in connections:
        if a not in link_of_edge or b not in link_of_edge or via not in lane_speed:
            continue
        loss = (edge_speed[a] - lane_speed[via]) / 2.0 * (1.0 / decel + 1.0 / accel)
        if loss > 0.0:
            key = (link_of_edge[a], link_of_edge[b])
            delay[key] = max(delay.get(key, 0.0), loss)
    return [{"from": rows[a]["id"], "to": rows[b]["id"], "delay_s": d}
            for (a, b), d in delay.items()]


__all__ = ["SUMO_ACCEL", "SUMO_DECEL", "turn_delays_from_sumo_net"]
