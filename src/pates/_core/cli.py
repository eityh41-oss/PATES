"""Console entry point for the closed-loop PATES model."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _apply_switches(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[dict | None, str | dict]:
    """Turn the model-switch options into road overrides and a station config.

    Road switches are written into the selected scenario (so they take
    precedence over global and scenario values in the file) and station
    switches into a copy of the station config; both end up in the resolved
    configs of the output bundle. Returns ``(overrides, station_config)``.
    """
    from pates._core import config as _config
    from pates._core.model import _pick_scenario

    overrides: dict[str, Any] | None = None
    if args.overrides:
        try:
            overrides = json.loads(args.overrides)
        except json.JSONDecodeError as exc:
            parser.error(f"--overrides is not valid JSON: {exc}")
        if not isinstance(overrides, dict):
            parser.error("--overrides must be a JSON object, for example "
                         '\'{"numerics": {"dt_minutes": 0.5}}\'')
    road_switches: dict[str, Any] = {}
    if args.state_projection is not None:
        road_switches["numerics"] = {"state_projection": args.state_projection}
    if args.energy_speed_mode is not None:
        road_switches["energy_speed_mode"] = args.energy_speed_mode
    if args.energy_speed_ref_kmh is not None:
        if not math.isfinite(args.energy_speed_ref_kmh) or args.energy_speed_ref_kmh <= 0:
            parser.error("--energy-speed-ref-kmh must be a positive number")
        road_switches["energy_speed_ref_kmh"] = args.energy_speed_ref_kmh
    if road_switches:
        cfg = _config.resolve_config(_config.load_config(args.config), overrides)
        try:
            scenario = _pick_scenario(cfg, args.scenario)
        except (KeyError, ValueError) as exc:
            parser.error(str(exc.args[0]) if exc.args else str(exc))
        mode = road_switches.get(
            "energy_speed_mode", cfg["scenarios"][scenario].get("energy_speed_mode", "dynamic"))
        if args.energy_speed_ref_kmh is not None and mode != "fixed":
            parser.error("--energy-speed-ref-kmh applies only with --energy-speed-mode fixed "
                         "(or energy_speed_mode: fixed in the scenario)")
        overrides = _config.deep_merge(overrides or {},
                                       {"scenarios": {scenario: road_switches}})

    station: str | dict = args.stations
    if args.diversion_rule is not None or args.charge_to_full:
        try:
            station = json.loads(Path(args.stations).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read --stations {args.stations}: {exc}")
        service = station.get("service") if isinstance(station, dict) else None
        if not isinstance(service, dict):
            parser.error(f"--stations {args.stations} has no 'service' object")
        if args.diversion_rule is not None:
            service["diversion_rule"] = args.diversion_rule
        if args.charge_to_full:
            service["target_soc"] = 1.0
    return overrides, station


def pates_main(argv: Sequence[str] | None = None) -> int:
    """Run ``pates-run`` with ``argv`` (``sys.argv[1:]`` when ``None``); return 0."""
    from pates._core.closed_loop.station_service import DIVERSION_RULES
    from pates._core.model import BACKENDS, run_pates
    from pates._core.state_projection import STATE_PROJECTIONS

    parser = argparse.ArgumentParser(
        prog="pates-run",
        description=(
            "Run sparse path-link-energy propagation with proportional "
            "station service, charging and downstream-constrained re-entry"
        ),
    )
    parser.add_argument("--config", required=True, help="PATES road/demand YAML or JSON")
    parser.add_argument(
        "--stations", required=True, help="PATES station configuration JSON"
    )
    parser.add_argument("--scenario", default=None, help="scenario key")
    parser.add_argument("--out", required=True, help="self-contained output directory")
    parser.add_argument("--backend", choices=BACKENDS, default="cpu")
    parser.add_argument(
        "--device",
        default=None,
        help="CUDA device for the cuda and cuda-graph backends (default: cuda)",
    )
    parser.add_argument("--steps", type=int, default=None, help="traffic steps")
    parser.add_argument(
        "--drain-steps",
        type=int,
        default=0,
        help="additional zero-demand steps for road/station clearance",
    )
    parser.add_argument("--plug-scale", type=float, default=1.0)
    parser.add_argument(
        "--overrides", default=None, help="JSON object deep-merged into the road config"
    )
    parser.add_argument(
        "--record-links", action="store_true",
        help="also write per_link.npz (per-link vehicles, speed and outflow over time)"
    )
    parser.add_argument(
        "--link-interval-s", type=float, default=None,
        help="per_link.npz interval in seconds (default: at most 720 intervals)"
    )
    parser.add_argument(
        "--no-station-series", action="store_true",
        help="do not record per-station time series (faster GPU runs; totals unchanged)"
    )
    switches = parser.add_argument_group(
        "model switches",
        "optional; each sets a key of the road or station configuration (see the README)")
    switches.add_argument(
        "--state-projection", choices=STATE_PROJECTIONS, default=None,
        help="numerics.state_projection: project the on-road state each step "
             "(diagnostic comparison; default from the config, else none)")
    switches.add_argument(
        "--energy-speed-mode", choices=("dynamic", "fixed"), default=None,
        help="scenario energy_speed_mode: consumption at the link speed (dynamic) or "
             "at a constant reference speed (fixed)")
    switches.add_argument(
        "--energy-speed-ref-kmh", type=float, default=None,
        help="scenario energy_speed_ref_kmh, the reference speed of the fixed mode "
             "(default 40)")
    switches.add_argument(
        "--diversion-rule", choices=DIVERSION_RULES, default=None,
        help="station service.diversion_rule: divert SOC bins below the trigger "
             "(below_trigger) or every bin below the target (all_below_target)")
    switches.add_argument(
        "--charge-to-full", action="store_true",
        help="set the station service.target_soc to 1.0 (release into the highest SOC bin)")
    args = parser.parse_args(argv)
    if args.backend == "cpu" and args.device not in (None, "cpu"):
        parser.error(f"--device {args.device} applies only to the cuda and cuda-graph backends")
    overrides, station = _apply_switches(args, parser)
    summary = run_pates(
        args.config,
        station,
        args.out,
        scenario=args.scenario,
        backend=args.backend,
        device=args.device,
        steps=args.steps,
        drain_steps=args.drain_steps,
        plug_scale=args.plug_scale,
        overrides=overrides,
        record_links=args.record_links,
        link_interval_s=args.link_interval_s,
        record_stations=not args.no_station_series,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(pates_main())
