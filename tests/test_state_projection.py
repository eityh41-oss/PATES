"""The optional on-road state projection (``numerics.state_projection``).

* The default (no key, or ``"none"``) reproduces frozen reference states bit for
  bit on the NumPy closed loop, the NumPy road and the torch engine.
* ``independent`` and ``mean`` conserve what they promise, are idempotent and
  agree between NumPy and torch.
* GPU backends (eager and CUDA graph) agree with the CPU; skipped without CUDA.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
import pytest
from conftest_helpers import DATA, SCENARIO, STATIONS, road

import pates
from pates._core.model import PATESEnv, _public_config, station_inputs
from pates._core.state_env import TrafficEnergyStateEnv
from pates._core.state_projection import (
    check_state_projection,
    make_numpy_projector,
    project_independent_np,
    project_mean_np,
)

REFERENCE = DATA / "expected" / "default_reference.npz"
SNAPSHOTS = (1, 50, 150, 300)
PROJECTIONS = ("independent", "mean")
TIGHT = 1e-12


def _rows(env):
    return env.x[env.net.active_i, env.net.active_p, :].copy()


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


def _mixed_soc_road(tmp_path, projection=None):
    """The example with per-vehicle SOC: routeA bimodal (0.35 / 0.65), routeB at 0.55.

    The two routes share links l1 and l5 with different SOC distributions, so
    both projections change the state.
    """
    soc = tmp_path / "vehicle_soc.csv"
    paths = tmp_path / "vehicle_paths.csv"
    soc.write_text("vehicle_id,initial_soc\nv1,0.35\nv2,0.65\nv3,0.55\n")
    paths.write_text("vehicle_id,path_id\nv1,routeA\nv2,routeA\nv3,routeB\n")
    cfg = road()
    cfg["scenarios"][SCENARIO]["per_path_soc_distribution"] = {
        "enabled": True, "vehicle_soc_file": str(soc), "vehicle_path_file": str(paths),
        "path_id_prefix": ""}
    if projection is not None:
        cfg["numerics"]["state_projection"] = projection
    return cfg


def _closed(cfg):
    env = PATESEnv(cfg, SCENARIO).arm_stations(STATIONS)
    env.reset()
    return env


def _torch():
    torch = pytest.importorskip("torch")
    return torch


def _torch_closed(cfg, device="cpu", engine="fluid_pool_torch"):
    """The device-resident road and station loop, built as ``run_pates`` builds it."""
    from pates._core.gpu_engine import SparseGPUExecutor

    paths, plugs, service = station_inputs(STATIONS)
    side = PATESEnv(cfg, SCENARIO)
    side.arm_pates(paths, plugs=plugs, station_engine=engine, station_device=device,
                   **service)
    side.reset()
    road_env = TrafficEnergyStateEnv(side.cfg, SCENARIO)
    road_env.reset()
    eng = SparseGPUExecutor(road_env.net, [road_env], dtype="float64", device=device).reset()
    eng.attach_pates(side)
    return eng, side


# -- default: bit for bit the model without the switch -----------------------------
@pytest.mark.parametrize("projection", [None, "none"])
def test_default_reproduces_reference_numpy(projection):
    ref = np.load(REFERENCE)
    cfg = road()
    if projection is not None:
        cfg["numerics"]["state_projection"] = projection
    closed = _closed(cfg)
    opened = TrafficEnergyStateEnv(_public_config(cfg, SCENARIO), SCENARIO)
    assert closed._state_projector is None and opened._state_projector is None
    for t in range(1, SNAPSHOTS[-1] + 1):
        closed.step()
        opened.step()
        if t in SNAPSHOTS:
            assert np.array_equal(_rows(closed), ref[f"numpy_closed_t{t}"]), t
            assert np.array_equal(_rows(opened), ref[f"numpy_open_t{t}"]), t


@pytest.mark.parametrize("projection", [None, "none"])
def test_default_reproduces_reference_torch_cpu(projection):
    _torch()
    ref = np.load(REFERENCE)
    cfg = road()
    if projection is not None:
        cfg["numerics"]["state_projection"] = projection
    eng, _ = _torch_closed(cfg)
    assert eng._state_projector is None
    for t in range(1, SNAPSHOTS[-1] + 1):
        eng.step()
        if t in SNAPSHOTS:
            assert np.array_equal(eng.state[0].numpy(), ref[f"torch_closed_t{t}"]), t


# -- the projections themselves ----------------------------------------------------
def test_projections_on_a_hand_case():
    # Two rows on link 0, one on link 1; B = 4, de = 0.25.
    x = np.array([[2.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 2.0],
                  [0.0, 1.0, 3.0, 0.0]])
    link = np.array([0, 0, 1])
    np.testing.assert_allclose(project_independent_np(x, link, 2),
                               [[1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 3, 0]], rtol=1e-15)
    c = (np.arange(4) + 0.5) * 0.25
    got = project_mean_np(x, c, 0.25)
    np.testing.assert_allclose(got[0], [2, 0, 0, 0])      # mean at the lowest centre
    np.testing.assert_allclose(got[1], [0, 0, 0, 2])      # mean at the highest centre
    np.testing.assert_allclose(got[2], [0, 1, 3, 0])      # already two adjacent bins
    np.testing.assert_allclose(project_mean_np(np.array([[1.0, 0, 0, 1]]), c, 0.25),
                               [[0, 1, 1, 0]])            # mean between c1 and c2
    assert np.array_equal(project_mean_np(np.zeros((2, 4)), c, 0.25), np.zeros((2, 4)))
    assert np.array_equal(project_independent_np(np.zeros((3, 4)), link, 2), np.zeros((3, 4)))


def _record(env):
    calls = []
    inner = env._state_projector

    def recording(xr):
        out = inner(xr)
        calls.append((xr.copy(), out.copy()))
        return out

    env._state_projector = recording
    return calls


def _check_invariants(projection, before, after, net, centers, worst, proj):
    worst["row"] = max(worst["row"], _rel(after.sum(1), before.sum(1)))
    if projection == "independent":
        xb = np.zeros((net.L, before.shape[1]))
        xa = np.zeros_like(xb)
        np.add.at(xb, net.active_i, before)
        np.add.at(xa, net.active_i, after)
        worst["kept"] = max(worst["kept"], _rel(xa, xb))      # link SOC distributions
    else:
        worst["kept"] = max(worst["kept"],                    # row mass x mean SOC
                            _rel((after * centers).sum(1), (before * centers).sum(1)))
    worst["idempotent"] = max(worst["idempotent"], _rel(proj(after), after))


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_numpy_projection_conserves_and_is_idempotent(tmp_path, projection):
    env = _closed(_mixed_soc_road(tmp_path, projection))
    calls = _record(env)
    net = env.net
    proj = make_numpy_projector(projection, row_link=net.active_i, n_links=net.L,
                                soc_centers=env.soc_centers, de=env.de)
    for _ in range(300):
        env.step()
    assert len(calls) == 300
    worst = {"row": 0.0, "kept": 0.0, "idempotent": 0.0}
    for before, after in calls:
        _check_invariants(projection, before, after, net, env.soc_centers, worst, proj)
    assert all(v <= TIGHT for v in worst.values()), worst
    report = env.pates_report()
    assert abs(report["vehicle_residual"]) <= 1e-9 * report["vehicle_injected"]
    assert abs(report["energy_rel_residual"]) <= 1e-12
    assert report["station"]["total_in"] > 0.0


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_torch_projection_conserves_and_is_idempotent(tmp_path, projection):
    torch = _torch()
    eng, _ = _torch_closed(_mixed_soc_road(tmp_path, projection))
    proj = eng._state_projector
    calls = []

    def recording(xr):
        out = proj(xr)
        calls.append((xr[0].clone().numpy(), out[0].clone().numpy()))
        return out

    eng._state_projector = recording
    for _ in range(300):
        eng.step()
    assert len(calls) == 300
    worst = {"row": 0.0, "kept": 0.0, "idempotent": 0.0}
    centers = eng.soc_centers.numpy()

    def proj_np(a):
        return proj(torch.as_tensor(a)[None])[0].numpy()

    for before, after in calls:
        _check_invariants(projection, before, after, eng.net, centers, worst, proj_np)
    assert all(v <= TIGHT for v in worst.values()), worst


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_numpy_and_torch_cpu_agree(tmp_path, projection):
    _torch()
    cfg = _mixed_soc_road(tmp_path, projection)
    ref = _closed(cfg)
    eng, side = _torch_closed(cfg)
    worst = 0.0
    for _ in range(300):
        ref.step()
        eng.step()
        worst = max(worst, float(np.max(np.abs(eng.state[0].numpy() - _rows(ref)))))
    assert worst <= 1e-9, worst
    assert float(np.sum(ref.pates_reinjected)) > 0.0
    assert side.loop.report(300)["total_out"] == pytest.approx(
        ref.loop.report(300)["total_out"], rel=1e-9)


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_projection_changes_the_result(tmp_path, projection):
    """Guard against a projection that is the identity on the test case."""
    full = _closed(_mixed_soc_road(tmp_path))
    projected = _closed(_mixed_soc_road(tmp_path, projection))
    for _ in range(150):
        full.step()
        projected.step()
    assert _rel(_rows(projected), _rows(full)) > 1e-6


def test_scenario_value_overrides_global(tmp_path):
    cfg = _mixed_soc_road(tmp_path, "mean")
    cfg["scenarios"][SCENARIO]["numerics"] = {"state_projection": "none"}
    assert _closed(cfg)._state_projector is None
    cfg["numerics"]["state_projection"] = "none"
    cfg["scenarios"][SCENARIO]["numerics"] = {"state_projection": "independent"}
    assert _closed(cfg).state_projection == "independent"


@pytest.mark.parametrize("value", ["joint", "", None, 1])
def test_unknown_projection_is_refused(value):
    cfg = road()
    cfg["numerics"]["state_projection"] = value
    with pytest.raises(ValueError, match="state_projection"):
        PATESEnv(cfg, SCENARIO)
    with pytest.raises(ValueError, match="state_projection"):
        check_state_projection(value)


def test_gpu_batch_refuses_mixed_projections(tmp_path):
    _torch()
    from pates._core.gpu_engine import SparseGPUExecutor

    envs = []
    for projection in ("none", "mean"):
        cfg = _public_config(_mixed_soc_road(tmp_path, projection), SCENARIO)
        envs.append(TrafficEnergyStateEnv(cfg, SCENARIO))
    with pytest.raises(ValueError, match="state_projection"):
        SparseGPUExecutor(envs[0].net, envs, dtype="float64", device="cpu")


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_run_pates_cpu_projection_keeps_ledgers(tmp_path, projection):
    s = pates.run_pates(_mixed_soc_road(tmp_path, projection), STATIONS, tmp_path / "out",
                        steps=180, drain_steps=180)
    c = s["conservation"]
    assert abs(c["vehicle_residual"]) <= 1e-9 * c["vehicle_injected"]
    assert abs(c["energy_rel_residual"]) <= 1e-12
    resolved = (tmp_path / "out" / "config_resolved.json").read_text()
    assert f'"state_projection": "{projection}"' in resolved


# -- CUDA: eager and captured graph --------------------------------------------------
def _cuda():
    torch = _torch()
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    return torch


@pytest.mark.parametrize("backend", ["cuda", "cuda-graph"])
@pytest.mark.parametrize("projection", PROJECTIONS)
def test_gpu_backends_match_cpu(tmp_path, backend, projection):
    _cuda()
    cfg = _mixed_soc_road(tmp_path, projection)
    kw = dict(steps=180, drain_steps=180)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs = pates.run_pates(copy.deepcopy(cfg), STATIONS, tmp_path / "cpu", **kw)
        gs = pates.run_pates(copy.deepcopy(cfg), STATIONS, tmp_path / backend, backend=backend,
                             **kw)
    cz = np.load(tmp_path / "cpu" / "per_station.npz")
    gz = np.load(tmp_path / backend / "per_station.npz")
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        np.testing.assert_allclose(gz[key], cz[key], rtol=1e-9, atol=1e-9, err_msg=key)
    for key in ("vehicle_injected", "vehicle_on_road", "vehicle_in_station",
                "vehicle_exited", "vehicle_depleted"):
        assert gs["conservation"][key] == pytest.approx(cs["conservation"][key], rel=1e-9,
                                                        abs=1e-9), key


@pytest.mark.parametrize("projection", PROJECTIONS)
def test_projection_runs_inside_a_captured_graph(tmp_path, projection):
    _cuda()
    cfg = _mixed_soc_road(tmp_path, projection)
    ref = _closed(cfg)
    eng, _ = _torch_closed(cfg, device="cuda", engine="fluid_pool_graph")
    warm = 5
    for _ in range(warm):
        ref.step()
    eng.capture(warmup_steps=warm)
    worst = 0.0
    for _ in range(warm, 300):
        ref.step()
        eng.replay()
        worst = max(worst, float(np.max(np.abs(eng.state[0].cpu().numpy() - _rows(ref)))))
    assert worst <= 1e-9, worst
