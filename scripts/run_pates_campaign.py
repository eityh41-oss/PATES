#!/usr/bin/env python3
"""Shard independent PATES scenarios across CPU workers or CUDA devices."""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pates import run_pates

REQUIRED_COLUMNS = ("scenario_id", "config", "stations")


def _resolve(base: Path, value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else base / path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-graph"), default="cpu")
    parser.add_argument(
        "--devices",
        default="cuda:0",
        help="comma-separated devices; one scenario runs at a time on each device",
    )
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--no-station-series",
        action="store_true",
        help="do not record per-station time series (totals are unchanged)",
    )
    args = parser.parse_args(argv)

    with args.manifest.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        parser.error(f"manifest {args.manifest} has no rows")
    missing = [c for c in REQUIRED_COLUMNS if c not in rows[0]]
    if missing:
        parser.error(f"manifest is missing column(s) {missing}")
    ids = [row["scenario_id"] for row in rows]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        parser.error(f"scenario_id values must be unique; repeated: {duplicates}")
    # Relative config and station paths are read relative to the manifest file.
    base = args.manifest.resolve().parent
    for row in rows:
        row["config"] = _resolve(base, row["config"])
        row["stations"] = _resolve(base, row["stations"])
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    if args.backend == "cpu":
        workers = args.workers or min(len(rows), os.cpu_count() or 1)
        slots = ["cpu"] * workers
    else:
        slots = devices
        workers = len(slots)
    if workers <= 0:
        raise ValueError("at least one worker or device is required")

    args.out.mkdir(parents=True, exist_ok=True)

    def run_slot(slot_index: int, subset: list[dict]) -> list[dict]:
        device = None if args.backend == "cpu" else slots[slot_index]
        completed = []
        for row in subset:
            scenario_id = row["scenario_id"]
            result = run_pates(
                row["config"],
                row["stations"],
                args.out / scenario_id,
                scenario=row.get("scenario") or None,
                backend=args.backend,
                device=device,
                steps=int(row["steps"]) if row.get("steps") else None,
                drain_steps=int(row.get("drain_steps") or 0),
                record_stations=not args.no_station_series,
            )
            completed.append(
                {
                    "scenario_id": scenario_id,
                    "backend": args.backend,
                    "device": device or "cpu",
                    "wall_time_s": result["wall_time_s"],
                    "output": str(args.out / scenario_id),
                }
            )
        return completed

    groups = [rows[index::workers] for index in range(workers)]
    records = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_slot, i, groups[i]) for i in range(workers)]
        for future in as_completed(futures):
            records.extend(future.result())
    records.sort(key=lambda row: row["scenario_id"])
    (args.out / "campaign_summary.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    print(f"completed {len(records)} scenarios across {workers} worker(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
