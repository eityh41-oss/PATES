"""GPU backends agree with the CPU reference. Skipped without PyTorch and CUDA."""

from __future__ import annotations

import numpy as np
import pytest
from conftest_helpers import ROAD, SCENARIO, STATIONS, road

import pates

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

GPU = ("cuda", "cuda-graph")
VEHICLE = ("vehicle_demand", "vehicle_injected", "vehicle_origin_queue", "vehicle_on_road",
           "vehicle_in_station", "vehicle_exited", "vehicle_depleted", "vehicle_clipped")


def _run(tmp_path, backend, cfg=ROAD, device=None, **kw):
    out = tmp_path / f"{backend}-{device}"
    s = pates.run_pates(cfg, STATIONS, out, scenario=SCENARIO, backend=backend, device=device,
                        **kw)
    return s, np.load(out / "per_station.npz")


@pytest.mark.parametrize("backend", GPU)
def test_gpu_matches_cpu(tmp_path, backend):
    cs, cz = _run(tmp_path, "cpu", steps=180, drain_steps=180)
    gs, gz = _run(tmp_path, backend, steps=180, drain_steps=180)
    assert set(gz.files) == set(cz.files)
    for key in ("load_kw", "arrivals_veh", "queue_veh", "grid_energy_kwh"):
        np.testing.assert_allclose(gz[key], cz[key], rtol=1e-9, atol=1e-6, err_msg=key)
    assert gs["station"]["peak_queue_veh"] == pytest.approx(cs["station"]["peak_queue_veh"],
                                                            rel=1e-9)
    assert set(gs["conservation"]) == set(cs["conservation"])
    for key in VEHICLE:
        assert gs["conservation"][key] == pytest.approx(cs["conservation"][key], rel=1e-9,
                                                        abs=1e-6), key
    assert gs["conservation"]["energy_rel_residual"] is None
    assert list(gz["station_ids"]) == list(cz["station_ids"])


@pytest.mark.parametrize("backend", GPU)
def test_gpu_station_series_off_keeps_totals(tmp_path, backend):
    on, _ = _run(tmp_path / "on", backend, steps=180, drain_steps=180)
    off, z = _run(tmp_path / "off", backend, steps=180, drain_steps=180, record_stations=False)
    assert set(z.files) == {"station_ids", "plugs", "epoch_s"}
    assert off["per_station"] is None
    # GPU atomics are not bitwise reproducible run to run, so compare tightly.
    for part in ("station", "conservation"):
        assert set(off[part]) == set(on[part])
        for key, val in on[part].items():
            if isinstance(val, float):
                assert off[part][key] == pytest.approx(val, rel=1e-12, abs=1e-9), key
            else:
                assert off[part][key] == val, key


@pytest.mark.parametrize("backend", GPU)
def test_gpu_ledger_includes_origin_backlog(tmp_path, backend):
    cfg = road()
    cfg["scenarios"][SCENARIO]["network"]["arrivals"] = {"l1": 3000.0}
    s, _ = _run(tmp_path, backend, cfg=cfg, steps=180)
    c = s["conservation"]
    assert c["vehicle_origin_queue"] > 1000.0
    assert abs(c["vehicle_residual"]) < 1e-6 * c["vehicle_demand"]


def test_patesenv_mixed_backend_matches_cpu():
    reports = {}
    for backend in ("cpu", "cuda", "cuda-graph"):
        env = pates.PATESEnv(ROAD).arm_stations(STATIONS, backend=backend, record_epochs=200)
        env.reset()
        env.run(180)
        reports[backend] = env.pates_report()
    for backend in GPU:
        assert reports[backend]["station"]["peak_queue_veh"] == pytest.approx(
            reports["cpu"]["station"]["peak_queue_veh"], rel=1e-9)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
@pytest.mark.parametrize("backend", GPU)
def test_second_device(tmp_path, backend):
    # cuda:1 runs after a capture on cuda:0 in the same process; each capture must
    # record on its own device, or the cuda:1 graph would be empty.
    a, az = _run(tmp_path, backend, device="cuda:0", steps=120)
    b, bz = _run(tmp_path, backend, device="cuda:1", steps=120)
    assert np.array_equal(az["load_kw"], bz["load_kw"])
    assert a["station"] == b["station"]
    assert b["device"] == "cuda:1"


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_concurrent_graph_runs_on_two_devices(tmp_path):
    # As in a scenario campaign: one thread per device, captures may overlap.
    from concurrent.futures import ThreadPoolExecutor

    ref, ref_z = _run(tmp_path / "ref", "cuda-graph", device="cuda:0", steps=120)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_run, tmp_path / f"t{i}", "cuda-graph", device=f"cuda:{i}",
                            steps=120) for i in (0, 1)]
        results = [job.result() for job in jobs]
    for summary, z in results:
        np.testing.assert_allclose(z["load_kw"], ref_z["load_kw"], rtol=1e-9, atol=1e-9)
        assert summary["station"]["total_in"] == pytest.approx(ref["station"]["total_in"],
                                                               rel=1e-12)


def test_bad_device_is_reported(tmp_path):
    with pytest.raises((RuntimeError, ValueError)):
        _run(tmp_path, "cuda", device=f"cuda:{torch.cuda.device_count()}", steps=5)


@pytest.mark.parametrize("backend", GPU)
@pytest.mark.parametrize("interval_s", [60, 420])
def test_gpu_link_series_matches_cpu(tmp_path, backend, interval_s):
    kw = dict(steps=180, drain_steps=180, record_links=True, link_interval_s=interval_s)
    _run(tmp_path / "c", "cpu", **kw)
    gs, gz_station = _run(tmp_path / "g", backend, **kw)
    cz = np.load(tmp_path / "c" / "cpu-None" / "per_link.npz")
    gz = np.load(tmp_path / "g" / f"{backend}-None" / "per_link.npz")
    assert set(cz.files) == set(gz.files)
    for key in cz.files:
        if cz[key].dtype.kind in "US":
            assert list(cz[key]) == list(gz[key]), key
        else:
            np.testing.assert_allclose(gz[key], cz[key], rtol=1e-6, atol=1e-6, err_msg=key)
    # Recording is observation only: the station outputs are unchanged.
    plain, plain_z = _run(tmp_path / "p", backend, steps=180, drain_steps=180)
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        assert np.array_equal(gz_station[key], plain_z[key]), key
    assert gs["station"] == plain["station"]


def _road_env(cfg):
    from pates._core.model import _public_config
    from pates._core.state_env import TrafficEnergyStateEnv
    return TrafficEnergyStateEnv(_public_config(cfg, SCENARIO), SCENARIO)


def _engine(envs, **kw):
    from pates._core.gpu_engine import SparseGPUExecutor
    return SparseGPUExecutor(envs[0].net, envs, dtype="float64", device="cuda",
                             track_soc_hist=True, **kw).reset()


def test_scenario_batch_matches_single_runs():
    # Rows of a batch may differ in arrival SOC and incident; the network is shared.
    cfgs = []
    for soc, factor in ((0.5, None), (0.35, 0.2)):
        cfg = road()
        cfg["scenarios"][SCENARIO]["network"]["arrivals"] = {"l1": 900.0}
        cfg["scenarios"][SCENARIO]["arrival_soc"] = soc
        if factor is not None:
            cfg["scenarios"][SCENARIO]["incident"] = {"link": "l5", "start_min": 20,
                                                      "end_min": 80, "capacity_factor": factor}
        cfgs.append(cfg)
    batch = _engine([_road_env(c) for c in cfgs])
    singles = [_engine([_road_env(c)]) for c in cfgs]
    for _ in range(150):
        batch.step()
        for e in singles:
            e.step()
    for s, e in enumerate(singles):
        torch.testing.assert_close(batch.state[s], e.state[0], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(batch.exited_total[s], e.exited_total[0], rtol=1e-12,
                                   atol=1e-12)
    assert not torch.allclose(batch.state[0], batch.state[1])


def test_scenario_batch_rejects_different_networks():
    cfgs = [road(), road()]
    cfgs[1]["scenarios"][SCENARIO]["network"]["arrivals"] = {"l1": 900.0}
    with pytest.raises(ValueError, match="network"):
        _engine([_road_env(c) for c in cfgs])


@pytest.mark.parametrize("graph", [False, True])
def test_fcs_observer_history_covers_all_steps(graph):
    env = _road_env(road())
    net = env.net
    row = net.row_of[(net.link_index["l3"], net.path_index["routeA"])]   # l3 carries routeA only
    steps = env.horizon_steps + 40                                       # longer than the horizon
    eng = _engine([env], fcs_observer={"event_rows": [row], "event_station": [0],
                                       "num_stations": 1, "num_steps": steps})
    eng.enable_link_observer(steps, 1)
    if graph:
        warm = eng.capture(warmup_steps=3)
        for _ in range(steps - warm):
            eng.replay()
    else:
        for _ in range(steps):
            eng.step()
    arr = eng.fcs_arrivals_cpu()                                         # [S, T, N, B]
    assert arr.shape == (1, steps, 1, env.B)
    _veh, _speed, out = eng.link_series_sums()
    np.testing.assert_allclose(arr[0, :, 0, :].sum(axis=1), out[net.link_index["l3"]],
                               rtol=1e-12, atol=1e-12)
    with pytest.raises(RuntimeError, match="holds"):
        eng.replay() if graph else eng.step()
