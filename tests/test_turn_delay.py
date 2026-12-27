"""Junction turn delays: free-flow residence time, energy, backends and validation."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from conftest_helpers import road, stations, two_link_road, two_link_stations

import pates

DELAY_S = 6.0


def _with_delay(cfg, delay_s, a="l1", b="l2", scenario="s"):
    cfg["scenarios"][scenario]["network"]["turn_delays"] = [
        {"from": a, "to": b, "delay_s": delay_s}]
    return cfg


def _steady(cfg, steps=1500):
    env = pates.PATESEnv(cfg)
    env.arm_stations(two_link_stations(trigger=0.1, target=0.95), backend="cpu")
    env.reset()
    for _ in range(steps):
        env.step()
    return env


def _road(delay=None, **kw):
    cfg = two_link_road(arrival_soc=0.9, rate=300.0, bins=20, dt_minutes=0.05, **kw)
    cfg["scenarios"]["s"]["horizon_minutes"] = 75
    return cfg if delay is None else _with_delay(cfg, delay)


def test_free_flow_residence_time_grows_by_the_delay():
    for delay in (None, DELAY_S):
        env = _steady(_road(delay))
        flows = env._last_flows
        X = float(env.x[0].sum())
        rate = float(flows["out_flux_r"][env.net.active_i == 0].sum())
        assert rate == pytest.approx(300.0, rel=1e-6)
        assert X / rate * 3600.0 == pytest.approx(60.0 + (delay or 0.0), rel=1e-6)


def test_energy_per_vehicle_km_is_unchanged():
    """In steady state the energy used on l1 per vehicle does not depend on the delay."""
    used = []
    for delay in (None, DELAY_S):
        env = _steady(_road(delay))
        xi = float(env._last_flows["xi"][0])
        used.append(xi * float(env.x[0].sum()) / 300.0)      # SOC per vehicle on l1
    assert used[1] == pytest.approx(used[0], rel=1e-6)


def test_capacity_is_unchanged_when_the_link_is_full():
    env = pates.PATESEnv(_road(DELAY_S))
    net = env.net
    xr = np.zeros((net.M, net.B))
    xr[net.active_i == 0, 5] = 60.0                             # twice the critical density
    rowmass = xr.sum(axis=1)
    X = net.seg_sum_L(rowmass)
    _k, demand, supply, _v = env._fd_from_X(X)
    out, _in = env._transfer_flows_sparse_vec(xr, demand, supply, X, rowmass)
    assert out.sum() == pytest.approx(1800.0)


def _run(cfg, tmp_path, name, backend="cpu"):
    out = tmp_path / name
    summary = pates.run_pates(cfg, stations(), out, scenario="closed_loop_demo",
                              backend=backend, steps=180, drain_steps=180, record_links=True)
    return summary, np.load(out / "per_station.npz"), np.load(out / "per_link.npz")


def _demo(delay):
    cfg = road()
    seq = cfg["scenarios"]["closed_loop_demo"]["network"]["paths"][0]["links"]
    rows = [{"from": a, "to": b, "delay_s": delay} for a, b in itertools.pairwise(seq)]
    cfg["scenarios"]["closed_loop_demo"]["network"]["turn_delays"] = rows
    return cfg


def test_zero_delay_is_bitwise_identical(tmp_path):
    _s0, a, la = _run(road(), tmp_path, "off")
    _s1, b, lb = _run(_demo(0.0), tmp_path, "zero")
    assert np.array_equal(a["load_kw"], b["load_kw"])
    assert np.array_equal(la["speed_kmh"], lb["speed_kmh"])


def test_delay_changes_the_load_and_conserves_vehicles_and_energy(tmp_path):
    _s0, a, la = _run(road(), tmp_path, "off")
    s1, b, lb = _run(_demo(20.0), tmp_path, "on")
    assert not np.array_equal(a["load_kw"], b["load_kw"])
    assert abs(s1["conservation"]["vehicle_residual"]) < 1e-9
    assert abs(s1["conservation"]["energy_rel_residual"]) < 1e-9
    assert lb["speed_kmh"].min() < la["speed_kmh"].min()


@pytest.mark.parametrize("backend", ["cuda", "cuda-graph"])
def test_gpu_matches_cpu_with_delays(tmp_path, backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    _s, a, la = _run(_demo(20.0), tmp_path, "cpu")
    _s, b, lb = _run(_demo(20.0), tmp_path, backend, backend)
    np.testing.assert_allclose(b["load_kw"], a["load_kw"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(lb["speed_kmh"], la["speed_kmh"], rtol=1e-5)


@pytest.mark.parametrize("rows, message", [
    ({"l1": 2.0}, "must be a list"),
    ([{"from": "l1", "to": "l2"}], "exactly the"),
    ([{"from": "l1", "to": "nope", "delay_s": 1.0}], "unknown link"),
    ([{"from": "l2", "to": "l1", "delay_s": 1.0}], "do not meet"),
    ([{"from": "l1", "to": "l2", "delay_s": -1.0}], "finite delay_s"),
    ([{"from": "l1", "to": "l2", "delay_s": float("nan")}], "finite delay_s"),
    ([{"from": "l1", "to": "l2", "delay_s": 1.0}] * 2, "duplicate"),
])
def test_invalid_turn_delays_are_rejected(rows, message):
    cfg = two_link_road()
    cfg["scenarios"]["s"]["network"]["turn_delays"] = rows
    with pytest.raises(ValueError, match=message):
        pates.PATESEnv(cfg)


NET = """<net>
  <edge id=":n_0" function="internal"><lane id=":n_0_0" speed="5.00" length="8.0"/></edge>
  <edge id="A"><lane id="A_0" speed="15.00" length="1000.0"/></edge>
  <edge id="B"><lane id="B_0" speed="15.00" length="1000.0"/></edge>
  <edge id="C"><lane id="C_0" speed="15.00" length="700.0"/></edge>
  <connection from="A" to="B" fromLane="0" toLane="0" via=":n_0_0"/>
  <connection from="A" to="C" fromLane="0" toLane="0"/>
</net>"""


def test_delays_from_a_sumo_network(tmp_path):
    net = tmp_path / "net.net.xml"
    net.write_text(NET)
    links = two_link_road()["scenarios"]["s"]["network"]["links"]
    rows = pates.turn_delays_from_sumo_net(net, links, {"l1": "A", "l2": "B"})
    assert rows == [{"from": "l1", "to": "l2",
                     "delay_s": pytest.approx(5.0 * (1 / 4.5 + 1 / 2.6))}]
    assert pates.turn_delays_from_sumo_net(net, links, {"l1": "A"}) == []


@pytest.mark.parametrize("mapping, message", [
    ({"l1": "A", "l2": "C"}, "probably wrong"),
    ({"l1": "A", "l2": "Z"}, "not in"),
    ({"l1": "A", "l2": "A"}, "same edge"),
    (None, "no link matches"),
])
def test_wrong_link_to_edge_mapping_is_refused(tmp_path, mapping, message):
    net = tmp_path / "net.net.xml"
    net.write_text(NET)
    links = two_link_road()["scenarios"]["s"]["network"]["links"]
    with pytest.raises(ValueError, match=message):
        pates.turn_delays_from_sumo_net(net, links, mapping)
