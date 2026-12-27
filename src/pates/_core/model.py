"""Public API of the closed-loop PATES model.

The public model has one station rule: a station-level proportional-service
fluid waiting pool.  Vehicles leave the road when they reach their selected
station, receive service subject to plug capacity, and re-enter on the successor
link subject to downstream receiving supply.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from pates._core import config as _config
from pates._core.closed_loop import link_series
from pates._core.closed_loop.per_station import summarise
from pates._core.closed_loop.road_env import ClosedLoopPATESEnv
from pates._core.closed_loop.station_service import DIVERSION_RULES
from pates._core.gpu_engine import SparseGPUExecutor
from pates._core.state_env import TrafficEnergyStateEnv

STATION_CONFIG_SCHEMA = "pates/station_config/v2"
STATION_CONFIG_SCHEMAS = ("pates/station_config/v2", "pates/station_config/v1")
RUN_SCHEMA = "pates/closed_loop_run/v2"
BACKENDS = ("cpu", "cuda", "cuda-graph")


def _pates_version() -> str:
    from pates import __version__

    return __version__


def _read_json(value: str | os.PathLike | Mapping[str, Any]) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    return json.loads(Path(value).read_text(encoding="utf-8"))


def _pick_scenario(cfg: Mapping[str, Any], scenario: str | None) -> str:
    scenarios = cfg.get("scenarios", {})
    if scenario is not None:
        if scenario not in scenarios:
            raise KeyError(
                f"scenario {scenario!r} not found; available: {sorted(scenarios)}"
            )
        return scenario
    if len(scenarios) == 1:
        return next(iter(scenarios))
    raise ValueError(
        f"config has {len(scenarios)} scenarios; select one of {sorted(scenarios)}"
    )


def _cuda_device(device: str | None) -> str:
    """Check that torch with CUDA is usable on ``device``; return the device string."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "the cuda and cuda-graph backends need PyTorch with CUDA; install it "
            "(for example `pip install pates[gpu]`) or use backend='cpu'") from exc
    device = "cuda" if device is None else str(device)
    try:
        dev = torch.device(device)
    except RuntimeError as exc:
        raise ValueError(f"invalid device {device!r}") from exc
    if dev.type != "cuda":
        raise ValueError(
            f"the cuda and cuda-graph backends need a CUDA device such as 'cuda' or "
            f"'cuda:1', got {device!r}; use backend='cpu' for CPU runs")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch reports no usable CUDA device; use backend='cpu'")
    if dev.index is not None and dev.index >= torch.cuda.device_count():
        raise ValueError(f"device {device!r} does not exist; "
                         f"{torch.cuda.device_count()} CUDA device(s) are visible")
    return device


def _public_config(cfg: Mapping[str, Any], scenario: str) -> dict:
    """Return a deep copy of ``cfg`` prepared for the closed-loop model.

    The closed loop is implemented on the sparse ``[M, B]`` state only, so the
    copy always runs with ``numerics.state_layout = "sparse"``. An explicit
    ``"dense"`` layout, globally or for ``scenario``, raises ``ValueError``
    instead of silently skipping the station loop. ``boundary_mode`` must be
    ``"deplete"`` (the default): mass that drains below the lowest SOC bin
    leaves the network and is reported as depleted.
    """
    out = copy.deepcopy(dict(cfg))
    sc = out.get("scenarios", {}).get(scenario, {})
    for where, num in (("numerics", out.get("numerics")),
                       (f"scenarios.{scenario}.numerics", sc.get("numerics"))):
        if isinstance(num, Mapping) and num.get("state_layout", "sparse") != "sparse":
            raise ValueError(
                f"{where}.state_layout={num['state_layout']!r} is not supported: the "
                "closed-loop PATES model runs on the sparse layout only; remove the "
                "key or set it to 'sparse'")
        if isinstance(num, Mapping) and num.get("boundary_mode", "deplete") != "deplete":
            raise ValueError(
                f"{where}.boundary_mode={num['boundary_mode']!r} is not supported: the "
                "public model accepts only 'deplete'")
    out.setdefault("numerics", {})["state_layout"] = "sparse"
    _validate_scenario(sc, scenario)
    return out


#: Scenario blocks that are not part of the public model; accepting them would
#: silently bypass the station loop.
_UNSUPPORTED_SCENARIO_BLOCKS = ("charging", "charging_links", "rescue", "charging_stations")


def _validate_scenario(sc: Mapping[str, Any], name: str) -> None:
    """Reject scenario content the closed-loop model cannot run correctly.

    Raises ``ValueError`` for unsupported scenario blocks, links or paths that do
    not exist, paths whose consecutive links do not meet at a node, arrivals on
    a link that does not start any path, paths whose first link has no arrival
    entry, and origin links that are also entered from upstream by some path.
    """
    for key in _UNSUPPORTED_SCENARIO_BLOCKS:
        if sc.get(key):
            raise ValueError(
                f"scenario {name!r}: block {key!r} is not supported by the public "
                "PATES model; remove it (stations are given by the station config)")
    net = sc.get("network")
    if not isinstance(net, Mapping):
        raise ValueError(f"scenario {name!r} has no 'network' mapping")
    links = {}
    for row in net.get("links", []):
        lid = row["id"]
        if lid in links:
            raise ValueError(f"scenario {name!r}: duplicate link id {lid!r}")
        links[lid] = row
    paths = list(net.get("paths", []))
    if not paths:
        raise ValueError(f"scenario {name!r}: network has no paths")
    first_links, later_links = set(), set()
    for path in paths:
        seq = list(path.get("links", []))
        if not seq:
            raise ValueError(f"scenario {name!r}: path {path.get('id')!r} has no links")
        for lid in seq:
            if lid not in links:
                raise ValueError(
                    f"scenario {name!r}: path {path['id']!r} uses unknown link {lid!r}")
        for a, b in itertools.pairwise(seq):
            if links[a]["to"] != links[b]["from"]:
                raise ValueError(
                    f"scenario {name!r}: path {path['id']!r} is not contiguous: link "
                    f"{a!r} ends at node {links[a]['to']!r} but the next link {b!r} "
                    f"starts at node {links[b]['from']!r}")
        first_links.add(seq[0])
        later_links.update(seq[1:])
    arrivals = dict(net.get("arrivals", {}))
    for lid in arrivals:
        if lid not in links:
            raise ValueError(f"scenario {name!r}: arrivals name unknown link {lid!r}")
        if lid not in first_links:
            raise ValueError(
                f"scenario {name!r}: arrivals are given on link {lid!r}, which is not "
                "the first link of any path, so that demand would never enter")
    missing = sorted(first_links - set(arrivals), key=str)
    if missing:
        raise ValueError(
            f"scenario {name!r}: no arrivals entry for origin link(s) {missing}; "
            "every path's first link needs an arrival rate (0 is allowed)")
    _validate_turn_delays(net.get("turn_delays"), links, name)
    nodes = net.get("nodes")
    if nodes is not None:
        _validate_nodes(nodes, links, name)
    shared = sorted(first_links & later_links, key=str)
    if shared:
        raise ValueError(
            f"scenario {name!r}: origin link(s) {shared} are also entered from "
            "upstream by another path; origin inflow is limited by the link supply "
            "without netting transfers onto the same link, so origin links must "
            "only start paths")


def _validate_turn_delays(rows: Any, links: Mapping[str, Mapping], name: str) -> None:
    """Check the optional ``network.turn_delays`` list of ``{from, to, delay_s}``."""
    if rows is None:
        return
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"scenario {name!r}: network.turn_delays must be a list of "
                         "{from, to, delay_s} entries")
    seen = set()
    for row in rows:
        if not isinstance(row, Mapping) or set(row) != {"from", "to", "delay_s"}:
            raise ValueError(f"scenario {name!r}: a turn_delays entry needs exactly the "
                             f"keys from, to and delay_s, got {row!r}")
        a, b = row["from"], row["to"]
        for lid in (a, b):
            if lid not in links:
                raise ValueError(f"scenario {name!r}: turn_delays use unknown link {lid!r}")
        if links[a]["to"] != links[b]["from"]:
            raise ValueError(f"scenario {name!r}: turn_delays movement {a!r} -> {b!r} is "
                             "not a movement of the network (the links do not meet)")
        if (a, b) in seen:
            raise ValueError(f"scenario {name!r}: duplicate turn_delays movement "
                             f"{a!r} -> {b!r}")
        seen.add((a, b))
        try:
            ok = math.isfinite(float(row["delay_s"])) and float(row["delay_s"]) >= 0.0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"scenario {name!r}: turn_delays movement {a!r} -> {b!r} needs "
                             f"a finite delay_s >= 0, got {row['delay_s']!r}")


def _validate_nodes(nodes: Any, links: Mapping[str, Mapping], name: str) -> None:
    """Check optional node coordinates ``{node_id: [x, y]}``.

    The model does not use them; they are kept in ``config_resolved.json`` for
    plotting. Every node used by a link needs two finite numbers.
    """
    if not isinstance(nodes, Mapping):
        raise ValueError(f"scenario {name!r}: network.nodes must map node ids to [x, y]")
    used = {str(row[end]) for row in links.values() for end in ("from", "to")}
    coords = {str(k): v for k, v in nodes.items()}
    missing = sorted(used - set(coords))
    if missing:
        raise ValueError(f"scenario {name!r}: network.nodes has no coordinates for "
                         f"node(s) {missing}")
    for node, xy in coords.items():
        ok = isinstance(xy, (list, tuple)) and len(xy) == 2
        if ok:
            try:
                ok = all(math.isfinite(float(v)) for v in xy)
            except (TypeError, ValueError):
                ok = False
        if not ok:
            raise ValueError(f"scenario {name!r}: network.nodes[{node!r}] must be two "
                             f"finite numbers [x, y], got {xy!r}")


def _integerise_plugs(values: np.ndarray) -> np.ndarray:
    floor = np.floor(values)
    shortfall = round(float(values.sum() - floor.sum()))
    if shortfall > 0:
        order = np.argsort(-(values - floor), kind="stable")
        floor[order[:shortfall]] += 1.0
    return floor


_SERVICE_KEYS = ("trigger_soc", "target_soc", "battery_kwh", "plug_power_kw", "efficiency")
_V2_KEYS = {
    "top level": ({"schema", "stations", "paths", "service"}, {"schema", "stations", "paths", "service"}),
    "station": ({"station_index", "plugs", "station_id"}, {"station_index", "plugs"}),
    "path": ({"path_id", "charge_link_id", "station_index"}, {"path_id", "charge_link_id", "station_index"}),
    "service": ({*_SERVICE_KEYS, "diversion_rule"}, set(_SERVICE_KEYS)),
}
_V1_PATH_KEYS = ("qbm_path_id", "charge_link_id", "station_index")


def _check_keys(row: Any, kind: str, where: str, strict: bool) -> None:
    if not isinstance(row, Mapping):
        raise ValueError(f"station config {where} must be a JSON object")
    allowed, required = _V2_KEYS[kind]
    if kind == "path" and not strict:
        allowed, required = set(_V1_PATH_KEYS), set(_V1_PATH_KEYS)
    missing = sorted(required - set(row))
    if missing:
        raise ValueError(f"station config {where} is missing required key(s) {missing}")
    if strict:
        unknown = sorted(set(row) - allowed)
        if unknown:
            raise ValueError(
                f"station config {where} has unknown key(s) {unknown}; allowed: "
                f"{sorted(allowed)}")


def _as_int(value: Any, where: str) -> int:
    try:
        ok = not isinstance(value, bool) and float(value).is_integer()
    except (TypeError, ValueError):
        ok = False
    if not ok:
        raise ValueError(f"station config {where} must be an integer, got {value!r}")
    return int(value)


def _parse_station_config(cfg: Mapping[str, Any]) -> tuple[list[dict], list[dict], dict]:
    """Validate the structure of a station config; return stations, paths, service.

    Schema ``pates/station_config/v2`` is strict: unknown keys are rejected at
    every level. Schema ``pates/station_config/v1`` is also read; its path key
    ``qbm_path_id`` is read as ``path_id``.
    """
    schema = cfg.get("schema")
    if schema not in STATION_CONFIG_SCHEMAS:
        raise ValueError(
            f"unsupported station config schema {schema!r}; expected one of "
            f"{list(STATION_CONFIG_SCHEMAS)}")
    strict = schema == STATION_CONFIG_SCHEMA
    _check_keys(cfg, "top level", "top level", strict)
    rows = cfg.get("stations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("station config must contain a non-empty 'stations' list")
    stations = []
    for n, row in enumerate(rows):
        where = f"stations[{n}]"
        _check_keys(row, "station", where, strict)
        index = _as_int(row["station_index"], f"{where}.station_index")
        try:
            plugs = float(row["plugs"])
        except (TypeError, ValueError):
            plugs = math.nan
        if not math.isfinite(plugs) or plugs <= 0:
            raise ValueError(f"station config {where}.plugs must be a positive number, "
                             f"got {row['plugs']!r}")
        stations.append({
            "station_index": index,
            "station_id": str(row.get("station_id", index)),
            "plugs": plugs,
        })
    stations.sort(key=lambda row: row["station_index"])
    if [row["station_index"] for row in stations] != list(range(len(stations))):
        raise ValueError("station_index values must be a dense 0..S-1 range without repeats")
    ids = [row["station_id"] for row in stations]
    if len(set(ids)) != len(ids):
        raise ValueError("station_id values must be unique")

    path_rows = cfg.get("paths")
    if not isinstance(path_rows, list) or not path_rows:
        raise ValueError("station config contains no chargeable paths")
    paths = []
    for n, row in enumerate(path_rows):
        where = f"paths[{n}]"
        _check_keys(row, "path", where, strict)
        public = {
            "path_id": row["path_id" if strict else "qbm_path_id"],
            "charge_link_id": str(row["charge_link_id"]),
            "station_index": _as_int(row["station_index"], f"{where}.station_index"),
        }
        if not 0 <= public["station_index"] < len(stations):
            raise ValueError(
                f"{where} (path {public['path_id']!r}) references station "
                f"{public['station_index']}, outside 0..{len(stations) - 1}")
        paths.append(public)

    service = cfg.get("service")
    _check_keys(service if service is not None else {}, "service", "service", strict)
    service = {name: float(service[name]) for name in _SERVICE_KEYS}
    bad = sorted(name for name, value in service.items() if not math.isfinite(value))
    if bad:
        raise ValueError(f"station service values must be finite numbers: {bad}")
    if not 0 < service["trigger_soc"] < service["target_soc"] <= 1:
        raise ValueError("service requires 0 < trigger_soc < target_soc <= 1")
    if service["battery_kwh"] <= 0 or service["plug_power_kw"] <= 0:
        raise ValueError("battery_kwh and plug_power_kw must be positive")
    if not 0 < service["efficiency"] <= 1:
        raise ValueError("efficiency must lie in (0, 1]")
    _diversion_rule(cfg)
    return stations, paths, service


def _diversion_rule(cfg: Mapping[str, Any]) -> str:
    """The optional ``service.diversion_rule`` of a station config (default ``below_trigger``)."""
    rule = (cfg.get("service") or {}).get("diversion_rule", "below_trigger")
    if not isinstance(rule, str) or rule not in DIVERSION_RULES:
        raise ValueError(f"station config service.diversion_rule must be one of "
                         f"{list(DIVERSION_RULES)}, got {rule!r}")
    return rule


def station_inputs(
    station_config: str | os.PathLike | Mapping[str, Any],
    *,
    plug_scale: float = 1.0,
) -> tuple[list[dict], np.ndarray, dict]:
    """Validate a station config and return the inputs of the station loop.

    Parameters
    ----------
    station_config:
        Path to a station config JSON file, or the parsed mapping. Schema
        ``pates/station_config/v2`` (strict) or ``pates/station_config/v1``.
    plug_scale:
        Factor applied to every station's plug count before the counts are
        rounded to integers by the largest-remainder rule (the rounded total
        equals the rounded scaled total).

    Returns
    -------
    paths:
        One dict per chargeable path: ``path_id``, ``charge_link_id`` and
        ``station_index``.
    plugs:
        Integer-valued float array ``[S]`` of plugs per station.
    service:
        ``trigger_soc``, ``target_soc``, ``battery_kwh``, ``plug_power_kw`` and
        ``efficiency`` as floats. The optional ``service.diversion_rule`` is
        validated but not part of this mapping.

    Raises
    ------
    ValueError
        If the schema is unknown, a required key is missing, a v2 config has an
        unknown key, station indices are not a dense ``0..S-1`` range, a path
        references a missing station, a station keeps no plug after rounding, a
        service value is out of range or not finite, or ``diversion_rule`` is
        unknown.
    """
    stations, paths, service = _parse_station_config(_read_json(station_config))
    plugs = _integerise_plugs(
        np.asarray([row["plugs"] for row in stations]) * float(plug_scale))
    if np.any(plugs <= 0):
        raise ValueError("every station must retain at least one plug")
    return paths, plugs, service


def _station_table(station_config: Mapping[str, Any], plug_scale: float) -> list[dict]:
    """Per station: index, id, rounded plugs and the charge links that feed it."""
    stations, paths, _service = _parse_station_config(station_config)
    _p, plugs, _s = station_inputs(station_config, plug_scale=plug_scale)
    table = [{"index": int(row["station_index"]), "id": row["station_id"],
              "plugs": int(plugs[i]), "charge_link_ids": []}
             for i, row in enumerate(stations)]
    for row in paths:
        links = table[int(row["station_index"])]["charge_link_ids"]
        lid = str(row["charge_link_id"])
        if lid not in links:
            links.append(lid)
    return table


def _station_ids(station_config: Mapping[str, Any]) -> list[str]:
    """Station ids in ``station_index`` order (default ``str(station_index)``)."""
    stations, _paths, _service = _parse_station_config(station_config)
    return [row["station_id"] for row in stations]


class PATESEnv(ClosedLoopPATESEnv):
    """Path-aware traffic-energy environment with closed-loop charging stations.

    The road state is the sparse path-link-SOC array ``x[link, path, soc_bin]``
    (vehicles). After :meth:`arm_stations` and :meth:`reset`, every
    :meth:`step` moves vehicles that leave a station path's charging link below
    the trigger SOC (or, with ``service.diversion_rule: all_below_target``,
    below the target SOC) into that station's waiting pool, serves the pool in
    proportion to waiting mass with the free plugs, and returns charged vehicles
    to the successor link as far as its receiving supply allows.

    Typical use::

        env = PATESEnv("road.yaml").arm_stations("stations.json")
        env.reset()
        env.run(180)
        report = env.pates_report()
    """

    station_rule = "proportional_service_fluid_pool"

    def __init__(
        self,
        config: str | os.PathLike | Mapping[str, Any],
        scenario: str | None = None,
    ) -> None:
        """Build the road model for one scenario.

        Parameters
        ----------
        config:
            Road configuration as a YAML/JSON path or a mapping. It is deep-copied;
            ``numerics.state_layout`` is set to ``"sparse"``.
        scenario:
            Key in ``config["scenarios"]``; may be omitted when there is exactly one.

        Raises
        ------
        KeyError
            If ``scenario`` is not in the config.
        ValueError
            If the scenario cannot be selected, ``state_layout`` is ``"dense"``,
            ``boundary_mode`` is not ``"deplete"``, the scenario has an
            unsupported block (``charging``, ``charging_links``, ``rescue``,
            ``charging_stations``) or the network is malformed (unknown links,
            non-contiguous paths, arrivals that do not match path origins, or an
            origin link that is also entered from upstream).

        Warns
        -----
        UserWarning
            If link speeds exceed ``energy.v_valid_max_kmh`` (the energy
            polynomial is then extrapolated).
        """
        raw = (dict(config) if isinstance(config, Mapping)
               else _config.load_config(str(config)))
        selected = _pick_scenario(raw, scenario)
        super().__init__(_public_config(raw, selected), selected)
        self._warn_speed_range()

    def _warn_speed_range(self) -> None:
        """Warn when the energy polynomial is evaluated above its fitted range.

        The consumption rate is fitted on speeds up to
        ``energy.v_valid_max_kmh``; higher link speeds are extrapolated, not
        clipped.
        """
        vmax = self.energy.v_valid_max_kmh
        top = float(np.max(self.net.vf)) if self.net.L else 0.0
        if self.energy_speed_mode == "fixed":
            top = self.energy_speed_ref_kmh
        if top > vmax:
            warnings.warn(
                f"speeds up to {top:g} km/h exceed energy.v_valid_max_kmh={vmax:g}; "
                "the energy-consumption polynomial is extrapolated above that speed",
                stacklevel=3)

    def arm_stations(
        self,
        station_config: str | os.PathLike | Mapping[str, Any],
        *,
        backend: str = "cpu",
        device: str | None = None,
        plug_scale: float = 1.0,
        enabled: bool = True,
        record_epochs: int = 0,
    ) -> PATESEnv:
        """Attach the stations: diversion, proportional service and re-entry.

        Call :meth:`reset` afterwards; :meth:`step` raises ``RuntimeError``
        until it is called.

        Parameters
        ----------
        station_config:
            Station configuration (path or mapping), see :func:`station_inputs`.
        backend:
            Where the *station pool* runs: ``"cpu"`` (NumPy), ``"cuda"`` (torch,
            eager) or ``"cuda-graph"`` (torch, station operations replayed as
            CUDA graphs after ``capture_warmup`` epochs). The road always
            advances in NumPy inside ``PATESEnv``, so the GPU backends here are a
            mixed CPU/GPU mode with a host-device copy every step. The fully
            device-resident road and station loop is used by :func:`run_pates`.
        device:
            CUDA device for the GPU backends (default ``"cuda"``). Ignored, with
            a warning, for ``"cpu"``.
        plug_scale:
            Factor applied to every station's plug count before rounding.
        enabled:
            ``False`` builds the station loop but leaves it switched off.
        record_epochs:
            GPU backends only: number of epochs of per-station load, arrival and
            queue history to record (0 records nothing). Stepping past it
            raises ``ValueError``.

        Returns
        -------
        PATESEnv
            ``self``, so calls can be chained.

        Raises
        ------
        ValueError
            For an unknown backend, an invalid station config, a station path
            that does not exist or does not traverse its charge link, a charge
            link that is the last link of its path, a path with two stations, a
            re-entry link that is an origin link, or a target SOC whose bin
            centre is below the trigger SOC.
        RuntimeError
            For a GPU backend without PyTorch or CUDA.
        """
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
        station_cfg = _read_json(station_config)
        paths, plugs, service = station_inputs(station_cfg, plug_scale=plug_scale)
        engine = {
            "cpu": "fluid_pool",
            "cuda": "fluid_pool_torch",
            "cuda-graph": "fluid_pool_graph",
        }[backend]
        if backend == "cpu":
            if device not in (None, "cpu"):
                warnings.warn(f"device={device!r} is ignored by the cpu backend",
                              stacklevel=2)
            station_device = "cpu"
        else:
            station_device = _cuda_device(device)
        self.arm_pates(
            paths,
            plugs=plugs,
            deliver_energy=True,
            enabled=enabled,
            station_engine=engine,
            station_device=station_device,
            station_record_epochs=int(record_epochs),
            diversion_rule=_diversion_rule(station_cfg),
            **service,
        )
        self.pates_backend = backend
        self.pates_station_config = station_cfg
        return self

    @property
    def reinjected_by_station_path(self) -> np.ndarray:
        """Vehicle mass returned to the road for each station path."""
        return self.pates_reinjected

    def reset(self, initial_x: np.ndarray | None = None) -> np.ndarray:
        """Reset the road and build a fresh station loop.

        Parameters
        ----------
        initial_x:
            Optional initial road state ``[L, P, B]`` (vehicles); zeros if omitted.

        Returns
        -------
        numpy.ndarray
            The initial road state (the same object as ``self.x``).
        """
        return super().reset(initial_x)

    def step(self) -> dict:
        """Advance the road and the stations by one time step.

        Returns
        -------
        dict
            Network observables of the step (densities, flows, SOC statistics).

        Raises
        ------
        RuntimeError
            If :meth:`arm_stations` was called after the last :meth:`reset`.
        """
        return super().step()

    def run(self, num_steps: int | None = None) -> dict:
        """Call :meth:`step` ``num_steps`` times (default: the scenario horizon).

        Returns
        -------
        dict
            History of the per-step observables, keyed by observable name.
        """
        return super().run(num_steps)

    def pates_report(self) -> dict:
        """Return the conservation ledger and station diagnostics at the current step.

        Returns
        -------
        dict
            The ``conservation`` keys of a run summary (vehicle ledger, energy
            ledger) plus ``model``, ``station_rule``, ``backend``,
            ``reinjected_total`` and the ``station`` report.

        Raises
        ------
        AttributeError
            If stations were never armed and reset.
        """
        report = _public_conservation_report(self.conservation_report())
        report["model"] = "PATES"
        report["station_rule"] = self.station_rule
        report["backend"] = getattr(self, "pates_backend", "cpu")
        report["reinjected_total"] = float(np.sum(self.pates_reinjected))
        report["station"] = _public_station_report(self.loop.report(self.t))
        return report


def _public_station_report(report: Mapping[str, Any]) -> dict:
    public = dict(report)
    public.pop("station_queue_rule", None)
    public["station_rule"] = PATESEnv.station_rule
    return public


#: Keys of the ``conservation`` block, identical for every backend. The energy
#: ledger and ``blocked_epochs`` are tracked by the cpu backend only; the GPU
#: backends report them as ``None``.
CONSERVATION_KEYS = (
    "vehicle_demand", "vehicle_injected", "vehicle_origin_queue", "vehicle_on_road",
    "vehicle_in_station", "vehicle_exited", "vehicle_depleted", "vehicle_clipped",
    "vehicle_residual", "energy_injected_kwh", "energy_charged_kwh", "energy_consumed_kwh",
    "energy_lost_to_depletion_kwh", "energy_exited_kwh", "energy_on_road_kwh",
    "energy_in_station_kwh", "energy_residual_kwh", "energy_rel_residual", "blocked_epochs",
)


def _public_conservation_report(report: Mapping[str, Any]) -> dict:
    return {key: report.get(key) for key in CONSERVATION_KEYS}


def _save_run(
    output_dir: Path,
    *,
    cfg: dict,
    station_cfg: dict,
    summary: dict,
    arrays: dict[str, np.ndarray] | None,
    link_arrays: dict[str, np.ndarray] | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config_resolved.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )
    (output_dir / "station_config_resolved.json").write_text(
        json.dumps(station_cfg, indent=2), encoding="utf-8"
    )
    files = ["summary.json", "config_resolved.json", "station_config_resolved.json"]
    if arrays is not None:
        np.savez_compressed(output_dir / "per_station.npz", **arrays)
        files.append("per_station.npz")
    if link_arrays is not None:
        np.savez_compressed(output_dir / "per_link.npz", **link_arrays)
        files.append("per_link.npz")
    summary["files"] = files
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _station_outputs(loop, horizon, epoch_s, record_stations):
    """Per-station arrays and summary, or only the static arrays when not recorded."""
    if record_stations:
        return summarise(loop, horizon, epoch_s)
    plugs = np.asarray(getattr(loop, "plugs_int", loop.plugs))
    return {"plugs": plugs, "epoch_s": np.array([float(epoch_s)])}, None


def _run_cpu(
    cfg: dict,
    scenario: str,
    station_cfg: dict,
    *,
    steps: int,
    drain_steps: int,
    plug_scale: float,
    link_k: int | None = None,
    record_stations: bool = True,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    env = PATESEnv(cfg, scenario).arm_stations(
        station_cfg, backend="cpu", plug_scale=plug_scale
    )
    env.reset()
    total_steps = int(steps + drain_steps)
    if link_k is not None:
        env._link_recorder = link_series.LinkRecorder(env.net.L, total_steps, link_k)
    started = time.perf_counter()
    env.run(steps)
    if drain_steps:
        env._tv_enabled = False
        env.arrival_scale[:] = 0.0
        env.run(drain_steps)
    wall = time.perf_counter() - started
    epoch_s = env.dt_h * 3600.0
    arrays, station_summary = _station_outputs(env.loop, env.t, epoch_s, record_stations)
    summary = {
        "schema": RUN_SCHEMA,
        "pates_version": _pates_version(),
        "model": "PATES",
        "backend": "cpu",
        "station_rule": PATESEnv.station_rule,
        "scenario": scenario,
        "traffic_steps": int(steps),
        "drain_steps": int(drain_steps),
        "total_steps": int(env.t),
        "epoch_s": epoch_s,
        "wall_time_s": wall,
        "conservation": _public_conservation_report(env.conservation_report()),
        "station": _public_station_report(env.loop.report(env.t)),
        "per_station": station_summary,
    }
    link_arrays = None
    if link_k is not None:
        rec = env._link_recorder
        link_arrays = link_series.finalise(env.net, rec.veh, rec.speed, rec.out,
                                           total_steps, link_k, epoch_s)
    return summary, arrays, link_arrays


def _run_gpu(
    cfg: dict,
    scenario: str,
    station_cfg: dict,
    *,
    backend: str,
    device: str,
    steps: int,
    drain_steps: int,
    plug_scale: float,
    link_k: int | None = None,
    record_stations: bool = True,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    device = _cuda_device(device)
    import torch

    # Every stream, graph and synchronisation below belongs to the current
    # CUDA device, which is thread-local; make the requested device current.
    with torch.cuda.device(torch.device(device)):
        return _run_gpu_on_device(cfg, scenario, station_cfg, backend=backend,
                                  device=device, steps=steps, drain_steps=drain_steps,
                                  plug_scale=plug_scale, link_k=link_k,
                                  record_stations=record_stations)


def _run_gpu_on_device(
    cfg: dict,
    scenario: str,
    station_cfg: dict,
    *,
    backend: str,
    device: str,
    steps: int,
    drain_steps: int,
    plug_scale: float,
    link_k: int | None = None,
    record_stations: bool = True,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    import torch

    total_steps = int(steps + drain_steps)
    side = PATESEnv(cfg, scenario).arm_stations(
        station_cfg,
        backend=backend,
        device=device,
        plug_scale=plug_scale,
        record_epochs=total_steps if record_stations else 0,
    )
    side.reset()
    road = TrafficEnergyStateEnv(cfg, scenario)
    road.reset()
    engine = SparseGPUExecutor(
        road.net, [road], dtype="float64", device=device, track_soc_hist=True
    ).reset()
    engine.attach_pates(side)
    if link_k is not None:
        engine.enable_link_observer(total_steps, link_k)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    warm = 0
    if backend == "cuda-graph":
        warm = engine.capture(warmup_steps=min(3, steps))
        for _ in range(steps - warm):
            engine.replay()
    else:
        for _ in range(steps):
            engine.step()
    if drain_steps:
        engine._tv_any = False
        engine.arrival_scale.zero_()
        if backend == "cuda-graph":
            engine.graph_arrival_scale.zero_()
            for _ in range(drain_steps):
                engine.replay()
        else:
            for _ in range(drain_steps):
                engine.step()
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - started

    horizon = int(engine.t)
    epoch_s = road.dt_h * 3600.0
    arrays, station_summary = _station_outputs(side.loop, horizon, epoch_s, record_stations)
    station_raw = side.loop.report(horizon)
    station = _public_station_report(station_raw)
    injected = float(engine.injected_soc.sum().item())
    on_road = float(engine.state.sum().item())
    origin_queue = float(engine.queue.sum().item())
    exited = float(engine.exited_total.sum().item())
    depleted = float(engine.depleted.sum().item())
    in_station = float(
        station_raw["waiting_mass"]
        + station_raw["charging_mass"]
        + station_raw["exit_mass"]
    )
    conservation = dict.fromkeys(CONSERVATION_KEYS)
    conservation.update({
        "vehicle_demand": injected + origin_queue,
        "vehicle_injected": injected,
        "vehicle_origin_queue": origin_queue,
        "vehicle_on_road": on_road,
        "vehicle_in_station": in_station,
        "vehicle_exited": exited,
        "vehicle_depleted": depleted,
        "vehicle_clipped": float(engine.clipped.sum().item()),
        "vehicle_residual": injected - on_road - in_station - exited - depleted,
    })
    summary = {
        "schema": RUN_SCHEMA,
        "pates_version": _pates_version(),
        "model": "PATES",
        "backend": backend,
        "station_rule": PATESEnv.station_rule,
        "scenario": scenario,
        "traffic_steps": int(steps),
        "drain_steps": int(drain_steps),
        "total_steps": horizon,
        "epoch_s": epoch_s,
        "wall_time_s": wall,
        "cuda_graph_captured": backend == "cuda-graph",
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "conservation": conservation,
        "station": station,
        "per_station": station_summary,
    }
    link_arrays = None
    if link_k is not None:
        veh, speed, out = engine.link_series_sums()
        link_arrays = link_series.finalise(road.net, veh, speed, out, horizon, link_k,
                                           epoch_s)
    return summary, arrays, link_arrays


def run_pates(
    config: str | os.PathLike | Mapping[str, Any],
    station_config: str | os.PathLike | Mapping[str, Any],
    output_dir: str | os.PathLike,
    *,
    scenario: str | None = None,
    backend: str = "cpu",
    device: str | None = None,
    steps: int | None = None,
    drain_steps: int = 0,
    plug_scale: float = 1.0,
    overrides: Mapping[str, Any] | None = None,
    record_links: bool = False,
    link_interval_s: float | None = None,
    record_stations: bool = True,
) -> dict:
    """Run the closed-loop model for one scenario and write a result bundle.

    The cpu backend advances :class:`PATESEnv` in NumPy. The cuda and
    cuda-graph backends advance the road and the stations together on one CUDA
    device (cuda-graph replays each step as a captured CUDA graph); they need
    PyTorch with CUDA and do not support incidents under cuda-graph.

    Parameters
    ----------
    config:
        Road configuration (YAML/JSON path or mapping).
    station_config:
        Station configuration (JSON path or mapping), see :func:`station_inputs`.
    output_dir:
        Directory for ``summary.json``, ``per_station.npz``,
        ``config_resolved.json`` and ``station_config_resolved.json``; created
        if needed, existing files are overwritten.
    scenario:
        Scenario key; may be omitted when the config has exactly one.
    backend:
        ``"cpu"``, ``"cuda"`` or ``"cuda-graph"``.
    device:
        CUDA device for the GPU backends (default ``"cuda"``); ignored with a
        warning by ``"cpu"``.
    steps:
        Steps with demand; default the scenario horizon
        (``horizon_minutes / dt_minutes``). More steps than the horizon keep the
        last demand and give a warning.
    drain_steps:
        Additional steps with zero demand, so roads and stations can empty.
    plug_scale:
        Factor applied to every station's plug count before rounding.
    overrides:
        Mapping deep-merged into the road config before it is used.
    record_links:
        Also write ``per_link.npz`` with per-link vehicles, speed and outflow
        per output interval (see the README). Off by default; it does not
        change any other output.
    record_stations:
        Record the per-station time series (``load_kw``, ``arrivals_veh``,
        ``queue_veh``) and the per-station values derived from them. ``False``
        allocates no station history: ``per_station.npz`` then holds only
        ``station_ids``, ``plugs`` and ``epoch_s``, and ``summary["per_station"]``
        is ``None``. The ``station`` and ``conservation`` totals are the same
        either way.
    link_interval_s:
        Length of a ``per_link.npz`` interval in seconds, rounded to a whole
        number ``k >= 1`` of road steps. ``None`` picks the smallest ``k`` that
        gives at most 720 intervals.

    Returns
    -------
    dict
        The run summary (also written to ``summary.json``): schema, version,
        backend, step counts, ``epoch_s``, wall time, the ``conservation``
        ledger, the ``station`` report, ``per_station`` summaries,
        ``station_ids``, the ``stations`` table (index, id, plugs and the
        charge links feeding each station) and the list of written ``files``.

    Raises
    ------
    ValueError
        For an unknown backend, non-positive ``steps``, negative
        ``drain_steps``, or any invalid road or station configuration (see
        :class:`PATESEnv` and :func:`station_inputs`).
    RuntimeError
        For a GPU backend without PyTorch or a usable CUDA device.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    raw_cfg = (
        dict(config)
        if isinstance(config, Mapping)
        else _config.load_config(str(config))
    )
    cfg = _config.resolve_config(raw_cfg, dict(overrides) if overrides else None)
    selected = _pick_scenario(cfg, scenario)
    cfg = _public_config(cfg, selected)
    probe = TrafficEnergyStateEnv(cfg, selected)
    horizon = probe.horizon_steps
    main_steps = int(steps if steps is not None else horizon)
    if main_steps <= 0:
        raise ValueError("steps must be positive")
    if main_steps > horizon:
        warnings.warn(
            f"steps={main_steps} exceeds the scenario horizon of {horizon} steps; demand "
            "after the horizon continues at its last value", stacklevel=2)
    if int(drain_steps) < 0:
        raise ValueError("drain_steps must be non-negative")
    station_cfg = _read_json(station_config)
    station_inputs(station_cfg, plug_scale=plug_scale)  # fail before a run starts
    total_steps = main_steps + int(drain_steps)
    epoch_s = float(probe.dt_h) * 3600.0
    link_k = (link_series.interval_steps(total_steps, epoch_s, link_interval_s)
              if record_links else None)
    if backend == "cpu":
        if device not in (None, "cpu"):
            warnings.warn(f"device={device!r} is ignored by the cpu backend", stacklevel=2)
        summary, arrays, link_arrays = _run_cpu(
            cfg,
            selected,
            station_cfg,
            steps=main_steps,
            drain_steps=int(drain_steps),
            plug_scale=plug_scale,
            link_k=link_k,
            record_stations=record_stations,
        )
    else:
        summary, arrays, link_arrays = _run_gpu(
            cfg,
            selected,
            station_cfg,
            backend=backend,
            device=device,
            steps=main_steps,
            drain_steps=int(drain_steps),
            plug_scale=plug_scale,
            link_k=link_k,
            record_stations=record_stations,
        )
    station_ids = _station_ids(station_cfg)
    summary["station_ids"] = station_ids
    summary["stations"] = _station_table(station_cfg, plug_scale)
    arrays["station_ids"] = np.asarray(station_ids)
    return _save_run(
        Path(output_dir),
        cfg=cfg,
        station_cfg=station_cfg,
        summary=summary,
        arrays=arrays,
        link_arrays=link_arrays,
    )


__all__ = [
    "BACKENDS",
    "RUN_SCHEMA",
    "STATION_CONFIG_SCHEMA",
    "PATESEnv",
    "run_pates",
    "station_inputs",
]
