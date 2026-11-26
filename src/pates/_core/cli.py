"""Console entry point for the closed-loop PATES model."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence


def pates_main(argv: Sequence[str] | None = None) -> int:
    """Run ``pates-run`` with ``argv`` (``sys.argv[1:]`` when ``None``); return 0."""
    from pates._core.model import BACKENDS, run_pates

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
    args = parser.parse_args(argv)
    overrides = None
    if args.overrides:
        try:
            overrides = json.loads(args.overrides)
        except json.JSONDecodeError as exc:
            parser.error(f"--overrides is not valid JSON: {exc}")
        if not isinstance(overrides, dict):
            parser.error("--overrides must be a JSON object, for example "
                         '\'{"numerics": {"dt_minutes": 0.5}}\'')
    if args.backend == "cpu" and args.device not in (None, "cpu"):
        parser.error(f"--device {args.device} applies only to the cuda and cuda-graph backends")
    summary = run_pates(
        args.config,
        args.stations,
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
