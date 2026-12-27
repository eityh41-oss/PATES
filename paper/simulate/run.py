"""Run PATES or one of its variants on the paper's scenarios.

Examples (from the repository root)::

    python -m paper.simulate.run --set scenarios --devices cuda:0,cuda:1
    python -m paper.simulate.run --set scenarios --only fine528-v2-05-03 --variant pates-m
    python -m paper.simulate.run --set fleet

Each run writes the usual result bundle of :func:`pates.run_pates` to
``paper/output/runs/<set>/<variant>/<case>/``. Finished cases are skipped, so an
interrupted batch can be started again with the same command.

Sets
    ``scenarios``   the 200 scenarios (Fig. 4, Fig. 5, Table I)
    ``fleet``       10,000 to 100,000 vehicles on System II (Fig. 6, Fig. 7)
    ``hosting``     the charging-demand levels of the hosting-capacity study
    ``soc-representative``, ``soc-twenty``
                    vehicle-specific initial SOC within each path

Variants
    ``pates``             the full model
    ``pates-i``           path and SOC independent on each link
    ``pates-m``           mean SOC on each path and link
    ``fixed-speed``       driving consumption at a fixed 40 km/h
    ``divert-all``        every vehicle below the target SOC diverts
    ``divert-all-full``   as ``divert-all``, and charging ends at the highest SOC bin
"""
from __future__ import annotations

import argparse
import json
import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from paper.common.paths import DATA, OUTPUT, REPRESENTATIVE, data_file
from pates import run_pates

SETS = ("scenarios", "fleet", "hosting", "soc-representative", "soc-twenty")
VARIANTS = ("pates", "pates-i", "pates-m", "fixed-speed", "divert-all", "divert-all-full")


@dataclass(frozen=True)
class Case:
    """One simulation: its name, inputs, number of 12 s steps and optional vehicle SOC file."""

    name: str
    inputs: Path
    steps: int
    vehicle_soc: Path | None = None


def list_cases(which: str) -> list[Case]:
    """All cases of a set in a fixed order."""
    steps = json.loads(data_file("steps.json").read_text(encoding="utf-8"))
    prefix = f"{which}/"
    names = [key.removeprefix(prefix) for key in steps if key.startswith(prefix)]
    if not which.startswith("soc-"):
        return [Case(name, DATA / which / name, steps[prefix + name]) for name in names]
    folder = DATA / "soc_variation" / which.removeprefix("soc-")
    return [Case(name, DATA / "scenarios" / name.split("/")[0], steps[prefix + name],
                 folder / f"{name}.csv.gz") for name in names]


def scenario_key(case: Case) -> str:
    """Key of the single scenario in the case's ``road.json``."""
    road = json.loads((case.inputs / "road.json").read_text(encoding="utf-8"))
    return next(iter(road["scenarios"]))


def road_overrides(case: Case, variant: str) -> dict:
    """Road settings of a case and variant that differ from ``road.json``."""
    out: dict = {}
    if variant in ("pates-i", "pates-m"):
        mode = {"pates-i": "independent", "pates-m": "mean"}[variant]
        out["numerics"] = {"state_projection": mode}
    scenario: dict = {}
    if variant == "fixed-speed":
        scenario |= {"energy_speed_mode": "fixed", "energy_speed_ref_kmh": 40.0}
    if case.vehicle_soc is not None:
        scenario["per_path_soc_distribution"] = {
            "enabled": True,
            "vehicle_soc_file": str(case.vehicle_soc),
            "vehicle_path_file": str(case.inputs / "vehicles.csv.gz"),
            "vehicle_id_column": "id",
            "path_id_column": "path",
            "path_id_prefix": "",
        }
    if scenario:
        out["scenarios"] = {scenario_key(case): scenario}
    return out


def station_config(case: Case, variant: str) -> dict:
    """Station configuration of a case and variant."""
    config = json.loads((case.inputs / "stations.json").read_text(encoding="utf-8"))
    if variant in ("divert-all", "divert-all-full"):
        config["service"]["diversion_rule"] = "all_below_target"
    if variant == "divert-all-full":
        config["service"]["target_soc"] = 1.0
    return config


def run_case(case: Case, variant: str, folder: Path, backend: str, device: str | None,
             steps: int | None = None) -> dict:
    """Run one case and return its summary."""
    return run_pates(case.inputs / "road.json", station_config(case, variant), folder,
                     backend=backend, device=device, steps=steps or case.steps,
                     overrides=road_overrides(case, variant))


def main(argv: list[str] | None = None) -> int:
    """Run the selected cases, one at a time on each device."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="which", choices=SETS, default="scenarios")
    parser.add_argument("--variant", choices=VARIANTS, default="pates")
    parser.add_argument("--only", nargs="*", help="case names; default all cases of the set")
    parser.add_argument("--representative", action="store_true",
                        help="only the two scenarios shown in detail in the paper")
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-graph"), default="cuda-graph")
    parser.add_argument("--devices", default="cuda:0", help="comma-separated CUDA devices")
    parser.add_argument("--steps", type=int, help="override the number of 12 s steps")
    parser.add_argument("--out", type=Path, default=OUTPUT / "runs")
    args = parser.parse_args(argv)

    cases = list_cases(args.which)
    wanted = list(args.only or [])
    if args.representative:
        wanted += list(REPRESENTATIVE.values())
    if wanted:
        unknown = sorted(set(wanted) - {c.name for c in cases})
        if unknown:
            parser.error(f"not in set {args.which!r}: {unknown}")
        cases = [c for c in cases if c.name in wanted]

    devices: queue.Queue = queue.Queue()
    names = [None] if args.backend == "cpu" else args.devices.split(",")
    for name in names:
        devices.put(name)

    def work(case: Case) -> str:
        folder = args.out / args.which / args.variant / case.name
        if (folder / "summary.json").exists():
            return f"{case.name}: already finished"
        device = devices.get()
        try:
            summary = run_case(case, args.variant, folder, args.backend, device, args.steps)
        finally:
            devices.put(device)
        return f"{case.name}: {summary['total_steps']} steps in {summary['wall_time_s']:.1f} s"

    with ThreadPoolExecutor(len(names)) as pool:
        for line in pool.map(work, cases):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
