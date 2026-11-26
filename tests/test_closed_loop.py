"""End-to-end behaviour of the closed loop on the CPU backend."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest_helpers import (
    ROAD,
    SCENARIO,
    STATIONS,
    road,
    stations,
    two_link_road,
    two_link_stations,
)

import pates

VEHICLE_KEYS = ("vehicle_demand", "vehicle_injected", "vehicle_origin_queue", "vehicle_on_road",
                "vehicle_in_station", "vehicle_exited", "vehicle_depleted", "vehicle_clipped",
                "vehicle_residual")


def test_readme_quickstart_invariants(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, scenario=SCENARIO, steps=180, drain_steps=180)
    assert s["schema"] == "pates/closed_loop_run/v2"
    assert s["pates_version"] == pates.__version__
    assert s["station_rule"] == "proportional_service_fluid_pool"
    assert s["station"]["peak_queue_veh"] == pytest.approx(106.57113940889607, rel=1e-9)
    c = s["conservation"]
    assert abs(c["vehicle_residual"]) < 1e-8
    assert abs(c["energy_rel_residual"]) < 1e-10
    assert c["vehicle_on_road"] < 1e-6 and c["vehicle_in_station"] < 1e-6
    assert s["station"]["censored"] is False
    assert s["station_ids"] == ["central_fcs"]


def test_vehicle_conservation_with_origin_backlog(tmp_path):
    cfg = road()
    cfg["scenarios"][SCENARIO]["network"]["arrivals"] = {"l1": 3000.0}
    s = pates.run_pates(cfg, STATIONS, tmp_path, steps=180)
    c = s["conservation"]
    assert set(VEHICLE_KEYS) <= set(c)
    assert c["vehicle_origin_queue"] > 1000.0
    assert c["vehicle_demand"] == pytest.approx(9000.0, rel=1e-12)
    assert c["vehicle_demand"] == pytest.approx(c["vehicle_injected"] + c["vehicle_origin_queue"])
    held = c["vehicle_on_road"] + c["vehicle_in_station"] + c["vehicle_exited"] + c["vehicle_depleted"]
    assert c["vehicle_injected"] - held == pytest.approx(c["vehicle_residual"], abs=1e-9)
    assert abs(c["vehicle_residual"]) < 1e-8
    assert c["vehicle_clipped"] == 0.0
    assert "station" not in c


def test_energy_conservation_deplete(tmp_path):
    cfg = road()
    sc = cfg["scenarios"][SCENARIO]
    sc["arrival_soc"] = 0.02
    sc["network"]["links"][4]["length_km"] = 30.0
    s = pates.run_pates(cfg, STATIONS, tmp_path, steps=180, drain_steps=600)
    c = s["conservation"]
    assert c["vehicle_depleted"] > 1.0
    assert abs(c["energy_rel_residual"]) < 1e-10
    assert abs(c["vehicle_residual"]) < 1e-8


def test_absorb_boundary_is_rejected(tmp_path):
    cfg = road()
    cfg["numerics"]["boundary_mode"] = "absorb"
    with pytest.raises(ValueError, match="deplete"):
        pates.run_pates(cfg, STATIONS, tmp_path, steps=5)
    cfg = road()
    cfg["scenarios"][SCENARIO]["numerics"] = {"boundary_mode": "absorb"}
    with pytest.raises(ValueError, match="deplete"):
        pates.PATESEnv(cfg)


def test_patesenv_without_state_layout_runs_closed_loop():
    cfg = road()
    del cfg["numerics"]["state_layout"]
    env = pates.PATESEnv(cfg).arm_stations(stations())
    env.reset()
    env.run(180)
    assert env.loop.total_in > 0
    assert env.reinjected_by_station_path.sum() > 0
    cfg["numerics"]["state_layout"] = "dense"
    with pytest.raises(ValueError, match="sparse"):
        pates.PATESEnv(cfg)
    cfg = road()
    cfg["scenarios"][SCENARIO]["numerics"] = {"state_layout": "dense"}
    with pytest.raises(ValueError, match="sparse"):
        pates.PATESEnv(cfg)


def test_patesenv_matches_run_pates(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, steps=180)
    env = pates.PATESEnv(str(ROAD)).arm_stations(str(STATIONS))
    env.reset()
    env.run(180)
    rep = env.pates_report()
    assert rep["station"] == s["station"]
    for key in VEHICLE_KEYS:
        assert rep[key] == s["conservation"][key]


def test_step_before_reset_raises():
    env = pates.PATESEnv(road()).arm_stations(stations())
    with pytest.raises(RuntimeError, match="reset"):
        env.step()
    env.reset()
    env.step()


def test_arrival_soc_equal_trigger_not_diverted(tmp_path):
    # B=40: arrival 0.5 lies in bin 20 (centre 0.5125), trigger 0.5125 equals that
    # centre, so nothing diverts unless it first drops a bin on the road.
    st = stations()
    st["service"]["trigger_soc"] = 0.5125
    cfg = road()
    cfg["energy"]["L_max_km"] = 1.0e15          # practically no consumption
    s = pates.run_pates(cfg, st, tmp_path, steps=60)
    assert s["station"]["total_in"] < 1e-9
    s = pates.run_pates(road(), st, tmp_path / "b", steps=60)
    assert s["station"]["total_in"] > 0


def test_output_timing_single_link():
    cfg = two_link_road(arrival_soc=0.25)
    env = pates.PATESEnv(cfg).arm_stations(two_link_stations(target=0.35))
    env.reset()
    env.x[0, 0, 2] = 10.0          # 10 vehicles on l1 at SOC 0.25 at t = 0
    released = []
    for _ in range(9):
        env.step()
        released.append(float(env.x[1, 0].sum()))
    arrivals = env.loop.arrivals_by_station(9)[0]
    load = env.loop.load_curve_by_station(9)[0]
    # All 10 leave l1 during step 0 and are admitted in the same step.
    np.testing.assert_allclose(arrivals, [10.0] + [0.0] * 8)
    assert load[0] > 0
    # Bin 2 (0.25 -> 0.35) needs 6 kWh at 60 kW: 6 epochs, columns 0..5, and the
    # vehicles rejoin l2 during step 6.
    sched = env.loop.sched
    assert sched.duration_by_bin[2] == 6
    assert released[5] == 0.0 and released[6] > 0.0
    assert env.loop.total_in == pytest.approx(10.0, rel=1e-12)


def test_determinism_and_rerun_same_output_dir(tmp_path):
    a = pates.run_pates(ROAD, STATIONS, tmp_path / "a", steps=60, drain_steps=30)
    b = pates.run_pates(ROAD, STATIONS, tmp_path / "a", steps=60, drain_steps=30)
    for s in (a, b):
        s.pop("wall_time_s")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    files = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert files == sorted(a["files"])
    za = np.load(tmp_path / "a" / "per_station.npz")
    c = pates.run_pates(ROAD, STATIONS, tmp_path / "c", steps=60, drain_steps=30)
    zc = np.load(tmp_path / "c" / "per_station.npz")
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        assert np.array_equal(za[key], zc[key])
    assert c["station"] == a["station"]


def test_per_station_bundle_keys(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, steps=60, drain_steps=180)
    z = np.load(tmp_path / "per_station.npz")
    assert set(z.files) == {
        "load_kw", "arrivals_veh", "queue_veh", "peak_queue_veh", "peak_queue_epoch", "plugs",
        "grid_energy_kwh", "peak_kw", "peak_epoch", "last_service_epoch", "busy_epochs",
        "utilisation", "utilisation_horizon", "epoch_s", "station_ids"}
    assert z["epoch_s"].dtype == np.float64 and z["epoch_s"][0] == 60.0
    # Battery-side energy = grid energy x efficiency once every service has ended.
    np.testing.assert_allclose(z["grid_energy_kwh"] * 0.95, s["station"]["energy_delivered_kwh"],
                               rtol=1e-12)
    assert "charging_service_infeasible" not in s["station"]
    assert s["per_station"]["n_stations"] == 1


def test_unknown_top_level_keys_are_ignored(tmp_path):
    cfg = road()
    cfg.update({"rl": {"x": 1}, "output_dir": "somewhere", "_controlled_benchmark": {}})
    cfg["numerics"].update({"seed": 7, "engine": "batch_gpu"})
    s = pates.run_pates(cfg, STATIONS, tmp_path, steps=30)
    assert s["total_steps"] == 30


def test_station_config_v1_is_read(tmp_path):
    st = stations()
    st["schema"] = "pates/station_config/v1"
    for row in st["paths"]:
        row["qbm_path_id"] = row.pop("path_id")
    a = pates.run_pates(ROAD, st, tmp_path / "v1", steps=60)
    b = pates.run_pates(ROAD, STATIONS, tmp_path / "v2", steps=60)
    assert a["station"] == b["station"]


def test_speed_above_fit_range_warns():
    cfg = road()
    cfg["fd_default"]["vf"] = 80.0
    with pytest.warns(UserWarning, match="v_valid_max_kmh"):
        pates.PATESEnv(cfg)


def test_steps_beyond_horizon_warn(tmp_path):
    with pytest.warns(UserWarning, match="horizon"):
        pates.run_pates(ROAD, STATIONS, tmp_path, steps=200)


def test_critical_density_defaults_to_triangular_diagram(tmp_path):
    cfg = road()
    assert "kc" not in cfg["fd_default"]
    env = pates.PATESEnv(cfg)
    np.testing.assert_allclose(env.net.kc, 1474.0 / 60.0)
    np.testing.assert_allclose(env.net.w, 1474.0 / (143.0 - 1474.0 / 60.0))
    # Under congestion (an exit bottleneck on l5) an explicit larger kc
    # (trapezoid) changes the result.
    cfg["scenarios"][SCENARIO]["network"]["arrivals"] = {"l1": 3000.0}
    cfg["scenarios"][SCENARIO]["incident"] = {"link": "l5", "start_min": 20, "end_min": 80,
                                              "capacity_factor": 0.05}
    tri = pates.run_pates(cfg, STATIONS, tmp_path / "tri", steps=120)
    cfg["fd_default"]["kc"] = 46.1
    trap = pates.run_pates(cfg, STATIONS, tmp_path / "trap", steps=120)
    assert tri["conservation"]["vehicle_exited"] != trap["conservation"]["vehicle_exited"]
