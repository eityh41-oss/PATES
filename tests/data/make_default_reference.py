"""Write ``expected/default_reference.npz``: road states of the default model.

The file was written once, by the model before the optional switches
(``numerics.state_projection``, ``service.diversion_rule`` and the per-vehicle
SOC source) existed. ``tests/test_state_projection.py`` checks that the default
settings still reproduce these states bit for bit. Do not regenerate it with a
newer version of the code; that would make the check vacuous.

    python tests/data/make_default_reference.py            # NumPy cases only
    python tests/data/make_default_reference.py --torch    # also the torch-cpu case
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from conftest_helpers import SCENARIO, STATIONS, road  # noqa: E402

from pates._core.model import PATESEnv, station_inputs  # noqa: E402
from pates._core.state_env import TrafficEnergyStateEnv  # noqa: E402

SNAPSHOTS = (1, 50, 150, 300)


def _rows(x, net):
    return np.array(x[net.active_i, net.active_p, :], copy=True)


def closed_numpy():
    env = PATESEnv(road(), SCENARIO).arm_stations(STATIONS)
    env.reset()
    out = {}
    for t in range(1, SNAPSHOTS[-1] + 1):
        env.step()
        if t in SNAPSHOTS:
            out[f"numpy_closed_t{t}"] = _rows(env.x, env.net)
    return out


def open_numpy():
    cfg = road()
    env = TrafficEnergyStateEnv(cfg, SCENARIO)
    env.reset()
    out = {}
    for t in range(1, SNAPSHOTS[-1] + 1):
        env.step()
        if t in SNAPSHOTS:
            out[f"numpy_open_t{t}"] = _rows(env.x, env.net)
    return out


def closed_torch_cpu():
    from pates._core.gpu_engine import SparseGPUExecutor

    paths, plugs, service = station_inputs(STATIONS)
    side = PATESEnv(road(), SCENARIO)
    side.arm_pates(paths, plugs=plugs, station_engine="fluid_pool_torch",
                   station_device="cpu", **service)
    side.reset()
    road_env = TrafficEnergyStateEnv(side.cfg, SCENARIO)
    road_env.reset()
    eng = SparseGPUExecutor(road_env.net, [road_env], dtype="float64", device="cpu").reset()
    eng.attach_pates(side)
    out = {}
    for t in range(1, SNAPSHOTS[-1] + 1):
        eng.step()
        if t in SNAPSHOTS:
            out[f"torch_closed_t{t}"] = eng.state[0].detach().cpu().numpy().copy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--torch", action="store_true", help="also write the torch-cpu case")
    ap.add_argument("--out", default=str(HERE / "expected" / "default_reference.npz"))
    a = ap.parse_args()
    arrays = {**closed_numpy(), **open_numpy()}
    if a.torch:
        arrays.update(closed_torch_cpu())
    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out}: {sorted(arrays)}")


if __name__ == "__main__":
    main()
