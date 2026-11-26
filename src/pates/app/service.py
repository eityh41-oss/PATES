"""HTTP-free business logic of the PATES interactive app.

Every function here takes plain text, dicts or arrays and returns plain data, so
the whole input -> run -> result path can be tested without a web server.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
import os
import time
import zipfile
from collections.abc import Callable, Mapping
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pates._core.config import resolve_config
from pates._core.model import BACKENDS, run_pates, station_inputs
from pates.app import network as network_view

LOGGER = logging.getLogger("pates.app")

EXAMPLES_DIR = resources.files("pates") / "examples"
EXAMPLES: dict[str, dict[str, str]] = {
    "closed_loop_demo": {
        "config": "pates_closed_loop.yaml",
        "stations": "pates_closed_loop_stations.json",
        "description": "Two routes sharing one fast-charging station (the README example).",
    },
}
DOWNLOADS = (
    "summary.json",
    "per_station.npz",
    "per_link.npz",
    "station_load.csv",
    "station_summary.csv",
    "bundle.zip",
)
SERVICE_KEYS = ("plug_power_kw", "battery_kwh", "trigger_soc", "target_soc", "efficiency")
MAX_DISPLAY_POINTS = 1500
MAX_DISPLAY_STATIONS = 8
CONFIG_SUFFIXES = (".yaml", ".yml", ".json")


class InputError(ValueError):
    """An input problem that can be shown to the user as one sentence."""


RunFn = Callable[..., Mapping[str, Any]]


# -- examples ---------------------------------------------------------------
def list_examples() -> list[dict[str, str]]:
    """Return the packaged examples as ``{name, description}`` rows (translations live in the page)."""
    return [{"name": name, "description": row["description"]} for name, row in EXAMPLES.items()]


def load_example(name: str) -> dict[str, str]:
    """Return the two input texts and file names of a packaged example."""
    if name not in EXAMPLES:
        raise InputError(f"Unknown example {name!r}; available: {sorted(EXAMPLES)}.")
    row = EXAMPLES[name]
    return {
        "name": name,
        "config_name": row["config"],
        "config_text": (EXAMPLES_DIR / row["config"]).read_text(encoding="utf-8"),
        "stations_name": row["stations"],
        "stations_text": (EXAMPLES_DIR / row["stations"]).read_text(encoding="utf-8"),
    }


# -- parsing ----------------------------------------------------------------
def parse_config_text(text: str, filename: str) -> dict:
    """Parse a road/demand configuration by file extension (YAML or JSON)."""
    suffix = Path(filename or "").suffix.lower()
    if suffix not in CONFIG_SUFFIXES:
        raise InputError(
            f"Unsupported file type {suffix or '(none)'!r} for {filename!r}; "
            "use .yaml, .yml or .json."
        )
    try:
        data = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        kind = "JSON" if suffix == ".json" else "YAML"
        raise InputError(f"{filename} is not valid {kind}: {_first_line(exc)}") from exc
    if not isinstance(data, dict):
        raise InputError(f"{filename} must contain a mapping at the top level.")
    return data


def parse_stations_text(text: str, filename: str = "stations.json") -> dict:
    """Parse a station config JSON document and validate it with the model's own reader."""
    if Path(filename or "").suffix.lower() != ".json":
        raise InputError(f"The station file {filename!r} must be a .json file.")
    data = parse_config_text(text, filename)
    try:
        station_inputs(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(f"Station file {filename}: {_first_line(exc)}") from exc
    return data


def _first_line(exc: BaseException) -> str:
    text = str(exc).strip() or type(exc).__name__
    return text.splitlines()[0]


def _scenario_numerics(cfg: Mapping[str, Any], scenario: str) -> tuple[float, int]:
    num = cfg.get("numerics") or {}
    sc_num = (cfg["scenarios"][scenario] or {}).get("numerics") or {}
    dt = float(sc_num.get("dt_minutes", num.get("dt_minutes")))
    bins = int(sc_num.get("num_soc_bins", num.get("num_soc_bins")))
    return dt, bins


def _check_config(cfg: Mapping[str, Any], name: str) -> None:
    for block in ("energy", "numerics", "fd_default", "observables"):
        if not isinstance(cfg.get(block), dict):
            raise InputError(f"{name} has no {block!r} block.")
    scenarios = cfg.get("scenarios")
    if not isinstance(scenarios, dict) or not scenarios:
        raise InputError(f"{name} defines no scenarios.")
    for key, sc in scenarios.items():
        if not isinstance(sc, dict):
            raise InputError(f"Scenario {key!r} must be a mapping.")
        if "horizon_minutes" not in sc:
            raise InputError(f"Scenario {key!r} has no horizon_minutes.")
        net = sc.get("network")
        if not isinstance(net, dict) or not all(k in net for k in ("links", "paths", "arrivals")):
            raise InputError(f"Scenario {key!r} needs network.links, network.paths and network.arrivals.")
        try:
            dt, bins = _scenario_numerics(cfg, key)
        except (TypeError, ValueError) as exc:
            raise InputError(f"Scenario {key!r}: dt_minutes and num_soc_bins must be numbers.") from exc
        if dt <= 0 or bins <= 0:
            raise InputError(f"Scenario {key!r}: dt_minutes and num_soc_bins must be positive.")


def inspect_inputs(config_text: str, config_name: str, stations_text: str,
                   stations_name: str = "stations.json") -> dict:
    """Validate both input files and return the values used to prefill the form.

    Returns ``{"ok": True, ...}`` with scenarios, stations and the service block,
    or ``{"ok": False, "error": "<one sentence>"}``; it never raises.
    """
    try:
        cfg = parse_config_text(config_text, config_name)
        _check_config(cfg, config_name)
        station_cfg = parse_stations_text(stations_text, stations_name)
    except InputError as exc:
        return {"ok": False, "error": str(exc)}
    scenarios = []
    for key, sc in cfg["scenarios"].items():
        dt, bins = _scenario_numerics(cfg, key)
        horizon = float(sc["horizon_minutes"])
        tv = sc.get("time_varying_arrivals") or {}
        scenarios.append({
            "name": key,
            "horizon_minutes": horizon,
            "dt_minutes": dt,
            "dt_s": dt * 60.0,
            "num_soc_bins": bins,
            "default_steps": round(horizon / dt),
            "num_paths": len(sc["network"].get("paths") or []),
            "time_varying_arrivals": bool(tv.get("enabled", False)),
        })
    stations = [
        {"index": int(row["station_index"]), "id": str(row.get("station_id", row["station_index"])),
         "plugs": float(row["plugs"])}
        for row in sorted(station_cfg["stations"], key=lambda r: int(r["station_index"]))
    ]
    service = {key: float(station_cfg["service"][key]) for key in SERVICE_KEYS}
    return {"ok": True, "scenarios": scenarios, "stations": stations, "service": service}


# -- demand scaling ---------------------------------------------------------
def _tv_source(path: str) -> Path:
    """Resolve a time-varying arrival file the way the road model does."""
    if os.path.isabs(path):
        return Path(path)
    from pates._core import state_env

    candidate = Path(state_env.__file__).resolve().parent / path
    return candidate if candidate.exists() else Path(path)


def scale_demand(cfg: Mapping[str, Any], scenario: str, factor: float,
                 *, scratch_dir: str | os.PathLike | None = None) -> dict:
    """Return a copy of ``cfg`` whose scenario demand is multiplied by ``factor``.

    Demand enters a PATES scenario through two configuration keys, both covered:

    * ``scenarios.<scenario>.network.arrivals`` -- constant origin-link arrival
      rates in veh/h; every value is multiplied.
    * ``scenarios.<scenario>.time_varying_arrivals`` (when ``enabled``) -- a CSV
      of per-path ``flow_vehph`` rows that replaces the constant rates during the
      traffic period. The model reads it from ``file``, so a scaled copy is
      written to ``scratch_dir`` and ``file`` is pointed at that copy.

    The input mapping is never modified.
    """
    factor = float(factor)
    out = copy.deepcopy(dict(cfg))
    if factor == 1.0:
        return out
    sc = out["scenarios"][scenario]
    arrivals = sc["network"]["arrivals"]
    sc["network"]["arrivals"] = {link: float(rate) * factor for link, rate in arrivals.items()}
    tv = sc.get("time_varying_arrivals") or {}
    if tv.get("enabled", False):
        if scratch_dir is None:
            raise InputError("Scaling time-varying arrivals needs a scratch directory.")
        source = _tv_source(str(tv["file"]))
        try:
            with source.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                fields = list(reader.fieldnames or [])
                rows = list(reader)
        except OSError as exc:
            raise InputError(f"Cannot read time_varying_arrivals file {tv['file']!r}.") from exc
        if "flow_vehph" not in fields:
            raise InputError("The time_varying_arrivals file has no flow_vehph column.")
        for row in rows:
            row["flow_vehph"] = repr(float(row["flow_vehph"]) * factor)
        target = Path(scratch_dir) / "time_varying_arrivals_scaled.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tv["file"] = str(target.resolve())
    return out


# -- form parameters --------------------------------------------------------
def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _number(params: Mapping[str, Any], key: str) -> float | None:
    value = params.get(key)
    if _blank(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{key} must be a number, got {value!r}.") from exc
    if not math.isfinite(number):
        raise InputError(f"{key} must be a finite number.")
    return number


def _integer(params: Mapping[str, Any], key: str, *, minimum: int) -> int | None:
    number = _number(params, key)
    if number is None:
        return None
    if number != int(number) or number < minimum:
        kind = "a positive" if minimum > 0 else "a non-negative"
        raise InputError(f"{key} must be {kind} integer, got {params[key]!r}.")
    return int(number)


def _positive(params: Mapping[str, Any], key: str) -> float | None:
    number = _number(params, key)
    if number is not None and number <= 0:
        raise InputError(f"{key} must be positive, got {params[key]!r}.")
    return number


def build_run_inputs(config_text: str, config_name: str, stations_text: str,
                     params: Mapping[str, Any], *, stations_name: str = "stations.json",
                     scratch_dir: str | os.PathLike | None = None) -> tuple[dict, dict, dict]:
    """Turn the two input texts and the form values into ``run_pates`` inputs.

    Returns ``(cfg, station_cfg, run_kwargs)``. Blank form values keep the value
    from the input files. Raises :class:`InputError` naming the bad parameter.
    """
    params = dict(params or {})
    cfg = parse_config_text(config_text, config_name)
    _check_config(cfg, config_name)
    station_cfg = parse_stations_text(stations_text, stations_name)

    scenario = None if _blank(params.get("scenario")) else str(params["scenario"])
    if scenario is None:
        if len(cfg["scenarios"]) != 1:
            raise InputError(f"Choose a scenario: {sorted(cfg['scenarios'])}.")
        scenario = next(iter(cfg["scenarios"]))
    if scenario not in cfg["scenarios"]:
        raise InputError(f"Unknown scenario {scenario!r}; available: {sorted(cfg['scenarios'])}.")

    backend = str(params.get("backend") or "cpu")
    if backend not in BACKENDS:
        raise InputError(f"backend must be one of {list(BACKENDS)}, got {backend!r}.")
    device = None if backend == "cpu" else str(params.get("device") or "cuda")
    steps = _integer(params, "steps", minimum=1)
    drain_steps = _integer(params, "drain_steps", minimum=0)
    num_soc_bins = _integer(params, "num_soc_bins", minimum=1)
    dt_minutes = _positive(params, "dt_minutes")
    plug_scale = _positive(params, "plug_scale")
    demand_scale = _positive(params, "demand_scale")

    service = dict(station_cfg.get("service") or {})
    for key in ("plug_power_kw", "battery_kwh"):
        value = _positive(params, key)
        if value is not None:
            service[key] = value
    for key in ("trigger_soc", "target_soc", "efficiency"):
        value = _number(params, key)
        if value is not None:
            service[key] = value
    trigger, target = float(service["trigger_soc"]), float(service["target_soc"])
    if not 0.0 <= trigger < target <= 1.0:
        raise InputError(
            f"trigger_soc ({trigger:g}) and target_soc ({target:g}) must satisfy "
            "0 <= trigger_soc < target_soc <= 1."
        )
    if not 0.0 < float(service["efficiency"]) <= 1.0:
        raise InputError(f"efficiency must lie in (0, 1], got {service['efficiency']!r}.")
    station_cfg["service"] = service
    try:
        station_inputs(station_cfg, plug_scale=plug_scale or 1.0)
    except (KeyError, TypeError, ValueError) as exc:
        raise InputError(_first_line(exc)) from exc

    if demand_scale is not None:
        cfg = scale_demand(cfg, scenario, demand_scale, scratch_dir=scratch_dir)

    numerics: dict[str, Any] = {}
    if dt_minutes is not None:
        numerics["dt_minutes"] = dt_minutes
    if num_soc_bins is not None:
        numerics["num_soc_bins"] = num_soc_bins
    overrides: dict[str, Any] = {}
    if numerics:
        overrides["numerics"] = dict(numerics)
        # A scenario-level numerics block takes precedence in the road model.
        sc_num = cfg["scenarios"][scenario].get("numerics") or {}
        shadowed = {k: v for k, v in numerics.items() if k in sc_num}
        if shadowed:
            overrides["scenarios"] = {scenario: {"numerics": shadowed}}

    run_kwargs = {
        "scenario": scenario,
        "backend": backend,
        "device": device,
        "steps": steps,
        "drain_steps": drain_steps if drain_steps is not None else 0,
        "plug_scale": plug_scale if plug_scale is not None else 1.0,
        "overrides": overrides or None,
    }
    return cfg, station_cfg, run_kwargs


# -- results ----------------------------------------------------------------
def _clean(value: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-safe Python values (non-finite -> None)."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _block_reduce(values: np.ndarray, block: int, how: str) -> np.ndarray:
    """Reduce the last axis in blocks of ``block`` steps (partial final block kept)."""
    if block <= 1:
        return values
    H = values.shape[-1]
    starts = np.arange(0, H, block)
    if how == "max":
        return np.maximum.reduceat(values, starts, axis=-1)
    counts = np.diff(np.append(starts, H))
    return np.add.reduceat(values, starts, axis=-1) / counts


def result_payload(summary: Mapping[str, Any], arrays: Mapping[str, np.ndarray], *,
                   plug_power_kw: float | None = None) -> dict:
    """Build the JSON result shown by the page from a run's summary and arrays.

    ``summary`` is a ``pates/closed_loop_run/v2`` summary and ``arrays`` the
    contents of ``per_station.npz``. ``capacity_kw`` is the installed charging
    power (plugs times ``plug_power_kw``, ``None`` without it) and
    ``demand_end_h`` the end of the traffic period. The plotted time axis uses
    block mid-points in hours; series longer than ``MAX_DISPLAY_POINTS`` are
    aggregated in whole blocks (means for power and arrivals, maxima for
    queues) and ``display_block_steps`` records the block length.
    """
    epoch_s = float(summary["epoch_s"])
    ids = [str(x) for x in arrays["station_ids"]]
    S = len(ids)
    load = np.asarray(arrays["load_kw"], float)
    H = int(load.shape[1])
    queue = np.asarray(arrays["queue_veh"], float)
    arrivals = np.asarray(arrays["arrivals_veh"], float)
    energy = np.asarray(arrays["grid_energy_kwh"], float)

    total_load = load.sum(axis=0)
    peak_idx = int(np.argmax(total_load)) if H else None
    total_queue = queue.sum(axis=0) if H else None
    queue_idx = int(np.argmax(total_queue)) if H else None
    ledger = summary["conservation"]
    kpis = {
        "energy_kwh": float(energy.sum()),
        "peak_power_kw": float(total_load[peak_idx]) if H else None,
        "peak_power_time_h": (peak_idx + 0.5) * epoch_s / 3600.0 if H else None,
        "peak_queue_veh": float(total_queue[queue_idx]) if H else None,
        "peak_queue_time_h": (queue_idx + 1) * epoch_s / 3600.0 if H else None,
        "arrivals_veh": float(arrivals.sum()),
        "vehicle_residual": ledger["vehicle_residual"],
        "vehicle_origin_queue": ledger["vehicle_origin_queue"],
        "vehicle_clipped": ledger["vehicle_clipped"],
        "wall_time_s": summary.get("wall_time_s"),
        "backend": summary.get("backend"),
        "total_steps": summary["total_steps"],
        "epoch_s": epoch_s,
    }

    block = max(1, math.ceil(H / MAX_DISPLAY_POINTS)) if H else 1
    n_points = math.ceil(H / block) if H else 0
    starts = np.arange(n_points) * block
    widths = np.minimum(block, H - starts)
    time_h = (starts + widths / 2.0) * epoch_s / 3600.0
    order = np.argsort(-energy, kind="stable")
    shown = sorted(order[:MAX_DISPLAY_STATIONS].tolist()) if S > MAX_DISPLAY_STATIONS else list(range(S))

    def pack(values: np.ndarray | None, how: str, scale: float = 1.0) -> dict | None:
        if values is None or not H:
            return None
        reduced = _block_reduce(values * scale, block, how)
        total = _block_reduce(values.sum(axis=0) * scale, block, how)
        return {
            "total": _clean(total),
            "stations": [{"index": i, "id": ids[i], "values": _clean(reduced[i])} for i in shown],
        }

    series = {
        "time_h": _clean(time_h),
        "display_block_steps": block,
        "full_steps": H,
        "stations_shown": len(shown),
        "stations_total": S,
        "load_kw": pack(load, "mean"),
        "queue_veh": pack(queue, "max"),
        "arrival_rate_vehph": pack(arrivals, "mean", 3600.0 / epoch_s),
    }

    plug_counts = np.asarray(arrays["plugs"], float).reshape(-1)
    stations = []
    for i in range(S):
        stations.append(_clean({
            "index": i,
            "id": ids[i],
            "plugs": plug_counts[i],
            "energy_kwh": energy[i],
            "peak_kw": arrays["peak_kw"][i],
            "peak_time_h": (float(arrays["peak_epoch"][i]) + 0.5) * epoch_s / 3600.0,
            "peak_queue_veh": arrays["peak_queue_veh"][i],
            "utilisation": arrays["utilisation"][i],
        }))

    station_report = {
        k: _clean(v) for k, v in (summary.get("station") or {}).items()
        if isinstance(v, (str, bool, int, float, np.generic)) or v is None
    }
    capacity = float(plug_counts.sum() * float(plug_power_kw)) if plug_power_kw is not None else None
    demand_end = float(summary["traffic_steps"]) * epoch_s / 3600.0
    return {"kpis": _clean(kpis), "series": series, "stations": stations,
            "station_report": station_report, "capacity_kw": _clean(capacity),
            "demand_end_h": _clean(demand_end)}


def write_exports(job_dir: str | os.PathLike, arrays: Mapping[str, np.ndarray],
                  payload: Mapping[str, Any]) -> list[str]:
    """Write ``station_load.csv``, ``station_summary.csv`` and ``bundle.zip``."""
    job_dir = Path(job_dir)
    epoch_s = float(payload["kpis"]["epoch_s"])
    ids = [row["id"] for row in payload["stations"]]
    columns = {key: np.asarray(arrays[key], float) for key in ("load_kw", "arrivals_veh", "queue_veh")}
    S, H = columns["load_kw"].shape
    with (job_dir / "station_load.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time_s", "station_index", "station_id", "load_kw", "arrivals_veh", "queue_veh"])
        for t in range(H):
            time_s = repr(t * epoch_s) if epoch_s != int(epoch_s) else str(int(t * epoch_s))
            for s in range(S):
                writer.writerow([time_s, s, ids[s]] + [
                    repr(float(columns[key][s, t])) for key in ("load_kw", "arrivals_veh", "queue_veh")
                ])
    fields = ["index", "id", "plugs", "energy_kwh", "peak_kw", "peak_time_h",
              "peak_queue_veh", "utilisation"]
    with (job_dir / "station_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in payload["stations"]:
            writer.writerow({k: "" if row.get(k) is None else row[k] for k in fields})
    with zipfile.ZipFile(job_dir / "bundle.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(job_dir.iterdir()):
            if path.is_file() and path.name != "bundle.zip":
                zf.write(path, arcname=f"pates_result/{path.name}")
    return sorted(p.name for p in job_dir.iterdir() if p.is_file())


def _params_used(cfg: Mapping[str, Any], station_cfg: Mapping[str, Any],
                 run_kwargs: Mapping[str, Any], summary: Mapping[str, Any],
                 params: Mapping[str, Any]) -> dict:
    resolved = resolve_config(cfg, run_kwargs.get("overrides"))
    dt, bins = _scenario_numerics(resolved, run_kwargs["scenario"])
    demand = params.get("demand_scale")
    return _clean({
        "scenario": run_kwargs["scenario"],
        "backend": run_kwargs["backend"],
        "steps": summary.get("traffic_steps"),
        "drain_steps": summary.get("drain_steps", run_kwargs["drain_steps"]),
        "dt_minutes": dt,
        "num_soc_bins": bins,
        "demand_scale": 1.0 if _blank(demand) else float(demand),
        "plug_scale": run_kwargs["plug_scale"],
        **{k: float(station_cfg["service"][k]) for k in SERVICE_KEYS},
    })


def _network_block(cfg: Mapping[str, Any], summary: Mapping[str, Any], scenario: str,
                   plug_power_kw: float, arrays: Mapping[str, np.ndarray],
                   job_dir: Path) -> dict | None:
    """Network view data; a failure here is logged and must not fail the run."""
    try:
        return network_view.network_payload(
            cfg, scenario, summary["stations"], plug_power_kw, arrays, float(summary["epoch_s"]),
            network_view.load_link_series(job_dir / "per_link.npz"))
    except Exception:  # the view is optional; keep the run result
        LOGGER.exception("Network view could not be built")
        return None


def run_job(job_dir: str | os.PathLike, config_text: str, config_name: str,
            stations_text: str, params: Mapping[str, Any], *,
            stations_name: str = "stations.json", run_fn: RunFn | None = None) -> dict:
    """Run one job into ``job_dir`` and return ``{"status": ..., ...}``.

    Never raises: input errors and model exceptions are returned as
    ``{"status": "error", "error": "..."}``; tracebacks go to the log only.
    """
    job_dir = Path(job_dir)
    run_fn = run_fn or run_pates
    started = time.perf_counter()
    try:
        cfg, station_cfg, run_kwargs = build_run_inputs(
            config_text, config_name, stations_text, params,
            stations_name=stations_name, scratch_dir=job_dir / "inputs")
    except InputError as exc:
        return {"status": "error", "error": str(exc)}
    try:
        run_fn(cfg, station_cfg, job_dir, **run_kwargs, record_links=True)
        summary = json.loads((job_dir / "summary.json").read_text(encoding="utf-8"))
        with np.load(job_dir / "per_station.npz") as data:
            arrays = {key: data[key] for key in data.files}
        plug_power = float(station_cfg["service"]["plug_power_kw"])
        payload = result_payload(summary, arrays, plug_power_kw=plug_power)
        payload["params"] = _params_used(cfg, station_cfg, run_kwargs, summary, params)
        payload["network"] = _network_block(cfg, summary, run_kwargs["scenario"], plug_power,
                                            arrays, job_dir)
        payload["files"] = [name for name in write_exports(job_dir, arrays, payload)
                            if name in DOWNLOADS]
    except Exception as exc:  # the model may raise anything; report it, keep serving
        LOGGER.exception("PATES run failed")
        return {"status": "error", "error": f"{type(exc).__name__}: {_first_line(exc)}",
                "elapsed_s": time.perf_counter() - started}
    return {"status": "done", "result": payload, "elapsed_s": time.perf_counter() - started}
