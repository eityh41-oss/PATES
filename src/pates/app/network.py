"""Road-network view data: node layout, station placement and per-frame states.

Everything here is deterministic: the same configuration and result arrays
always give the same payload, so the network picture can be tested.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

MAX_SCHEMATIC_NODES = 300
MAX_FRAMES = 720
MAX_FRAME_ELEMENTS = 400_000
LINK_SERIES = ("vehicles", "speed_kmh", "outflow_veh")
LAYOUT_SEED = 0
LAYOUT_ITERATIONS = 300


def _sig(values: Any, digits: int = 4) -> Any:
    """Round to ``digits`` significant figures and return nested lists (non-finite -> None)."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        v = float(arr)
        return float(f"{v:.{digits}g}") if math.isfinite(v) else None
    return [_sig(row, digits) for row in arr] if arr.ndim > 1 else [
        float(f"{v:.{digits}g}") if math.isfinite(v) else None for v in arr.tolist()]


def _node_order(links: list[Mapping[str, Any]]) -> list[str]:
    order: dict[str, None] = {}
    for link in links:
        order.setdefault(str(link["from"]), None)
        order.setdefault(str(link["to"]), None)
    return list(order)


def _force_layout(nodes: list[str], links: list[Mapping[str, Any]]) -> np.ndarray:
    """Fruchterman--Reingold layout with a fixed seed and iteration count."""
    n = len(nodes)
    if n == 1:
        return np.array([[0.5, 0.5]])
    index = {node: i for i, node in enumerate(nodes)}
    edges = sorted({tuple(sorted((index[str(lk["from"])], index[str(lk["to"])])))
                    for lk in links if str(lk["from"]) != str(lk["to"])})
    a = np.array([e[0] for e in edges], dtype=int)
    b = np.array([e[1] for e in edges], dtype=int)
    pos = np.random.default_rng(LAYOUT_SEED).random((n, 2))
    k = math.sqrt(1.0 / n)
    temp = 0.1
    for _ in range(LAYOUT_ITERATIONS):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(delta, axis=2), 1e-6)
        disp = (delta * (k * k / dist ** 2)[:, :, None]).sum(axis=1)
        if edges:
            d = pos[a] - pos[b]
            dl = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
            f = (d * (dl / k)[:, None])
            np.add.at(disp, a, -f)
            np.add.at(disp, b, f)
        length = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
        pos += disp / length[:, None] * np.minimum(length, temp)[:, None]
        temp = max(temp * 0.985, 0.002)
    # Turn the longest spread to the horizontal (the canvas is wide), first node on the left.
    pos -= pos.mean(axis=0)
    _, vecs = np.linalg.eigh(pos.T @ pos)
    pos = pos @ vecs[:, ::-1]
    if pos[0, 0] > 0:
        pos[:, 0] *= -1
    if pos[0, 1] > 0:
        pos[:, 1] *= -1
    return pos


def _normalise(xy: np.ndarray, y_up: bool) -> np.ndarray:
    """Scale to the unit square with equal x/y scale, centred; canvas y points down."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = float(max(hi - lo)) or 1.0
    centre = (lo + hi) / 2.0
    out = 0.5 + (xy - centre) / span
    if y_up:
        out[:, 1] = 1.0 - out[:, 1]
    return out


def network_layout(scenario_cfg: Mapping[str, Any]) -> tuple[list[dict], str]:
    """Return ``(nodes, layout)`` with canvas coordinates in [0, 1].

    ``layout`` is ``"coordinates"`` when ``network.nodes`` gives every node an
    ``[x, y]`` pair (longitude/latitude is detected and projected), ``"schematic"``
    for a deterministic force layout of up to 300 nodes, otherwise ``"none"``.
    """
    net = scenario_cfg.get("network") or {}
    links = list(net.get("links") or [])
    nodes = _node_order(links)
    if not nodes:
        return [], "none"
    given = net.get("nodes") or {}
    coords = {str(k): v for k, v in given.items()} if isinstance(given, Mapping) else {}
    if all(node in coords and len(coords[node]) >= 2 for node in nodes):
        xy = np.array([[float(coords[n][0]), float(coords[n][1])] for n in nodes])
        if np.all(np.abs(xy[:, 0]) <= 180) and np.all(np.abs(xy[:, 1]) <= 90):
            xy[:, 0] *= math.cos(math.radians(float(xy[:, 1].mean())))
        pos, layout = _normalise(xy, y_up=True), "coordinates"
    elif len(nodes) <= MAX_SCHEMATIC_NODES:
        pos, layout = _normalise(_force_layout(nodes, links), y_up=False), "schematic"
    else:
        return [], "none"
    return [{"id": node, "x": _sig(p[0]), "y": _sig(p[1])} for node, p in zip(nodes, pos, strict=True)], layout


def station_placement(links: list[Mapping[str, Any]], stations: list[Mapping[str, Any]]) -> list[dict]:
    """Place each station at the end node of its first charge link.

    ``stations`` is the run summary's ``stations`` table (index, id, plugs,
    charge_link_ids).
    """
    to_node = {str(lk["id"]): str(lk["to"]) for lk in links}
    out = []
    for row in sorted(stations, key=lambda r: int(r["index"])):
        charge = [str(c) for c in row["charge_link_ids"]]
        nodes = [to_node[c] for c in charge if c in to_node]
        out.append({"index": int(row["index"]), "id": str(row["id"]), "plugs": float(row["plugs"]),
                    "node": nodes[0] if nodes else None, "charge_link_ids": charge})
    return out


def merge_frames(series: Mapping[str, np.ndarray], interval_s: float,
                 max_elements: int = MAX_FRAME_ELEMENTS) -> tuple[dict, float, int]:
    """Merge whole frame blocks until each [L, T] array has at most ``max_elements``.

    Vehicles and speed are block means; outflow is a block sum.
    """
    L, T = np.asarray(series["vehicles"]).shape
    block = 1
    while L * math.ceil(T / block) > max_elements:
        block += 1
    if block == 1:
        return {k: np.asarray(v, float) for k, v in series.items()}, float(interval_s), 1
    starts = np.arange(0, T, block)
    counts = np.diff(np.append(starts, T))
    out = {}
    for key, values in series.items():
        summed = np.add.reduceat(np.asarray(values, float), starts, axis=1)
        out[key] = summed if key == "outflow_veh" else summed / counts
    return out, float(interval_s) * block, block


def _resample(values: np.ndarray, epoch_s: float, interval_s: float, T: int, how: str) -> np.ndarray:
    S, H = values.shape
    frame = np.minimum((np.arange(H) * epoch_s / interval_s + 1e-9).astype(int), T - 1)
    if how == "max":
        out = np.full((S, T), -np.inf)
        for s in range(S):
            np.maximum.at(out[s], frame, values[s])
        return np.where(np.isfinite(out), out, 0.0)
    out = np.zeros((S, T))
    for s in range(S):
        np.add.at(out[s], frame, values[s])
    return out / np.maximum(np.bincount(frame, minlength=T), 1)


def _config_links(scenario_cfg: Mapping[str, Any], fd: Mapping[str, Any]) -> list[dict]:
    rows = []
    for lk in scenario_cfg["network"]["links"]:
        lanes = float(lk.get("lanes", 1))
        length = float(lk["length_km"])
        rows.append({
            "id": str(lk["id"]), "from": str(lk["from"]), "to": str(lk["to"]), "lanes": lanes,
            "length_km": length,
            "jam_vehicles": float(lk.get("kj", fd.get("kj", 0.0))) * length * lanes,
            "free_speed_kmh": float(lk.get("vf", fd.get("vf", 0.0))),
            "capacity_vehph": float(lk.get("capacity", fd.get("capacity", 0.0))) * lanes,
        })
    return rows


def load_link_series(path: Path) -> dict[str, np.ndarray] | None:
    """Read ``per_link.npz`` if it exists."""
    if not path.is_file():
        return None
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def network_payload(cfg: Mapping[str, Any], scenario: str, stations: list[Mapping[str, Any]],
                    plug_power_kw: float, station_arrays: Mapping[str, np.ndarray], epoch_s: float,
                    link_data: Mapping[str, np.ndarray] | None) -> dict:
    """Build the ``network`` block of the result payload.

    Frame arrays are frame-major (``frames.vehicles[frame][link]``); link arrays
    are ``None`` when the run wrote no ``per_link.npz``.
    """
    sc = cfg["scenarios"][scenario]
    nodes, layout = network_layout(sc)
    links = _config_links(sc, cfg.get("fd_default") or {})
    placed = station_placement(links, stations)
    load = np.asarray(station_arrays["load_kw"], float)
    H = load.shape[1]

    frames: dict[str, Any] = {k: None for k in LINK_SERIES}
    if link_data is not None:
        ids = [str(x) for x in link_data["link_ids"]]
        links = [{
            "id": ids[i], "from": str(link_data["from_node"][i]), "to": str(link_data["to_node"][i]),
            "lanes": float(link_data["lanes"][i]), "length_km": float(link_data["length_km"][i]),
            "jam_vehicles": float(link_data["jam_vehicles"][i]),
            "free_speed_kmh": float(link_data["free_speed_kmh"][i]),
            "capacity_vehph": float(link_data["capacity_vehph"][i]),
        } for i in range(len(ids))]
        merged, interval_s, _ = merge_frames({k: link_data[k] for k in LINK_SERIES},
                                             float(np.asarray(link_data["interval_s"]).reshape(-1)[0]))
        T = merged["vehicles"].shape[1]
        for key in LINK_SERIES:
            frames[key] = _sig(merged[key].T)
    else:
        block = max(1, math.ceil(H / MAX_FRAMES)) if H else 1
        interval_s = block * epoch_s
        T = math.ceil(H / block) if H else 0
    frames["interval_s"] = interval_s
    frames["t_h"] = _sig((np.arange(T) + 0.5) * interval_s / 3600.0)
    if T and H:
        frames["station_load_kw"] = _sig(_resample(load, epoch_s, interval_s, T, "mean").T)
        queue = np.asarray(station_arrays["queue_veh"], float)
        frames["station_queue"] = _sig(_resample(queue, epoch_s, interval_s, T, "max").T)
    else:
        frames["station_load_kw"] = frames["station_queue"] = None
    return {
        "layout": layout, "nodes": nodes,
        "links": [{k: (_sig(v) if isinstance(v, float) else v) for k, v in lk.items()} for lk in links],
        "stations": placed, "frames": frames,
        "plug_power_kw": float(plug_power_kw),
    }
