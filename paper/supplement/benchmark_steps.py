"""Time one configuration of the step benchmark (Fig. S6 and "Step Time and Memory").

    python -m paper.supplement.benchmark_steps --backend cuda-graph --bins 300

Runs a representative scenario with a 3-s step, advances to step 7200, warms up
for 40 steps and times 400 steps. Writes one JSON file to
``paper/output/step_benchmark/``. The ``cuda`` and ``cuda-graph`` backends need
a GPU and PyTorch; the stored results are read by
:mod:`paper.supplement.computational_cost`.
"""
from __future__ import annotations

import argparse
import json
import time

from paper.common.paths import REPRESENTATIVE, data_file, output_file
from pates import PATESEnv
from pates._core.config import load_config
from pates._core.gpu_engine import SparseGPUExecutor
from pates._core.state_env import TrafficEnergyStateEnv


def configuration(scenario_id: str, bins: int) -> tuple[dict, str]:
    """Road configuration of the scenario on a ``bins`` grid with a 3-s step."""
    road = load_config(str(data_file("scenarios", scenario_id, "road.json")))
    name = next(iter(road["scenarios"]))
    numerics = {"num_soc_bins": bins, "dt_minutes": 0.05, "dt_floor_min": 0.05}
    road["numerics"] = {**road["numerics"], **numerics}
    scenario = road["scenarios"][name]
    scenario["numerics"] = {**scenario.get("numerics", {}), **numerics}
    return road, name


def build(scenario_id: str, bins: int, backend: str, device: str):
    """``(advance one step, capture or None, synchronize)`` of one backend."""
    cfg, name = configuration(scenario_id, bins)
    stations = data_file("scenarios", scenario_id, "stations.json")
    side = PATESEnv(cfg, name).arm_stations(stations, backend=backend,
                                            device=None if backend == "cpu" else device)
    side.reset()
    if backend == "cpu":
        return side.step, None, lambda: None
    import torch

    road = TrafficEnergyStateEnv(side.cfg, name)
    road.reset()
    engine = SparseGPUExecutor(road.net, [road], dtype="float64", device=device).reset()
    engine.attach_pates(side)
    synchronize = lambda: torch.cuda.synchronize(device)  # noqa: E731
    if backend == "cuda":
        return engine.step, None, synchronize
    return engine.replay, lambda: engine.capture(warmup_steps=3), synchronize


def measure(args) -> dict:
    advance, capture, synchronize = build(REPRESENTATIVE[args.system], args.bins,
                                          args.backend, args.device)
    done, capture_s = 0, None
    if capture is not None:
        synchronize()
        started = time.perf_counter()
        done = capture()
        synchronize()
        capture_s = time.perf_counter() - started
    for _ in range(args.start_step - done + args.warmup):
        advance()
    synchronize()
    started = time.perf_counter()
    for _ in range(args.steps):
        advance()
    synchronize()
    wall = time.perf_counter() - started
    peak = None
    if args.backend != "cpu":
        import torch

        peak = torch.cuda.max_memory_allocated(args.device) / 1e9
    return {"scenario": REPRESENTATIVE[args.system], "backend": args.backend, "B": args.bins,
            "steps": args.steps, "rep": args.repeat, "per_step_ms": 1000 * wall / args.steps,
            "capture_s": capture_s, "peak_mem_gb": peak}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=sorted(REPRESENTATIVE), default="I")
    parser.add_argument("--backend", choices=("cpu", "cuda", "cuda-graph"), default="cpu")
    parser.add_argument("--bins", type=int, default=60)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--start-step", type=int, default=7200)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    record = measure(args)
    name = f"{args.system}_{args.backend}_B{args.bins}_rep{args.repeat}.json"
    path = output_file(f"step_benchmark/{name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
