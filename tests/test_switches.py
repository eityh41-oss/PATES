"""Optional model switches: diversion rule, charge to full, energy speed mode,
per-vehicle SOC input, and their command-line options."""

from __future__ import annotations

import copy
import gzip
import json
import warnings

import numpy as np
import pytest
from conftest_helpers import ROAD, SCENARIO, STATIONS, road, stations

import pates
from pates._core.cli import pates_main
from pates._core.closed_loop.station_service import ServiceSchedule
from pates._core.model import PATESEnv

KW = dict(steps=120, drain_steps=240)


def _run(tmp_path, cfg=None, st=None, name="out", **kw):
    out = tmp_path / name
    s = pates.run_pates(cfg if cfg is not None else road(),
                        st if st is not None else stations(), out, **{**KW, **kw})
    return s, np.load(out / "per_station.npz")


def _schedule(**kw):
    args = dict(soc_bins=40, trigger_soc=0.5, target_soc=0.8, battery_kwh=60.0,
                plug_power_kw=150.0, efficiency=0.95, dt_s=60.0)
    return ServiceSchedule(**{**args, **kw})


# -- diversion rule ------------------------------------------------------------------
def test_diversion_rules_select_the_expected_bins():
    below = _schedule()
    assert below.diversion_rule == "below_trigger"
    assert np.array_equal(below.diverts_bin, below.centers < 0.5)
    every = _schedule(diversion_rule="all_below_target")
    release = every.centers[every.release_bin]
    assert np.array_equal(every.diverts_bin, every.centers < release)
    assert not every.diverts_bin[every.release_bin:].any()
    with pytest.raises(ValueError, match="diversion_rule"):
        _schedule(diversion_rule="always")


def test_explicit_default_rule_changes_nothing(tmp_path):
    base, bz = _run(tmp_path, name="base")
    st = stations()
    st["service"]["diversion_rule"] = "below_trigger"
    same, sz = _run(tmp_path, st=st, name="same")
    for key in bz.files:
        assert np.array_equal(bz[key], sz[key]), key
    assert same["station"] == base["station"]


def test_all_below_target_diverts_more_and_keeps_ledgers(tmp_path):
    base, _ = _run(tmp_path, name="base")
    st = stations()
    st["service"]["diversion_rule"] = "all_below_target"
    more, _ = _run(tmp_path, st=st, name="more")
    assert more["station"]["total_in"] > base["station"]["total_in"] + 1.0
    c = more["conservation"]
    assert abs(c["vehicle_residual"]) <= 1e-9 * c["vehicle_injected"]
    assert abs(c["energy_rel_residual"]) <= 1e-12
    resolved = json.loads((tmp_path / "more" / "station_config_resolved.json").read_text())
    assert resolved["service"]["diversion_rule"] == "all_below_target"


@pytest.mark.parametrize("value", ["always", "", 1, None])
def test_unknown_diversion_rule_is_refused(value):
    st = stations()
    st["service"]["diversion_rule"] = value
    with pytest.raises(ValueError, match="diversion_rule"):
        pates.station_inputs(st)


def test_v2_schema_still_rejects_other_service_keys():
    st = stations()
    st["service"]["priority"] = "fifo"
    with pytest.raises(ValueError, match="unknown key"):
        pates.station_inputs(st)


def test_station_inputs_service_mapping_is_unchanged():
    st = stations()
    st["service"]["diversion_rule"] = "all_below_target"
    _paths, _plugs, service = pates.station_inputs(st)
    assert set(service) == {"trigger_soc", "target_soc", "battery_kwh", "plug_power_kw",
                            "efficiency"}


# -- charge to full -------------------------------------------------------------------
def test_target_soc_one_releases_into_the_highest_bin():
    sched = _schedule(target_soc=1.0)
    assert sched.release_bin == sched.B - 1
    centre = sched.centers[-1]
    assert np.array_equal(_schedule(target_soc=centre).need_by_bin, sched.need_by_bin)


# -- energy speed mode ------------------------------------------------------------------
def test_fixed_energy_speed_uses_the_reference_speed(tmp_path):
    cfg = road()
    cfg["scenarios"][SCENARIO]["energy_speed_mode"] = "fixed"
    env = PATESEnv(cfg, SCENARIO)
    xi_ref = float(np.asarray(env.energy.xi(40.0)))
    assert env._xi_fixed == pytest.approx(xi_ref)
    np.testing.assert_allclose(env._xi_eval(np.array([5.0, 30.0, 60.0])), xi_ref)
    cfg["scenarios"][SCENARIO]["energy_speed_mode"] = "constant"
    with pytest.raises(ValueError, match="energy_speed_mode"):
        PATESEnv(cfg, SCENARIO)


# -- per-vehicle SOC input ---------------------------------------------------------------
def _vehicle_files(tmp_path, soc_rows, path_rows, gz=False):
    soc = tmp_path / ("soc.csv.gz" if gz else "soc.csv")
    text = "vehicle_id,initial_soc\n" + "".join(f"{v},{s}\n" for v, s in soc_rows)
    if gz:
        with gzip.open(soc, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        soc.write_text(text)
    paths = tmp_path / "paths.csv"
    paths.write_text("vehicle_id,path_id\n" + "".join(f"{v},{p}\n" for v, p in path_rows))
    return {"enabled": True, "vehicle_soc_file": str(soc), "vehicle_path_file": str(paths),
            "path_id_prefix": ""}


def _with_block(block):
    cfg = road()
    cfg["scenarios"][SCENARIO]["per_path_soc_distribution"] = block
    return cfg


@pytest.mark.parametrize("gz", [False, True])
def test_vehicle_soc_pmf(tmp_path, gz):
    block = _vehicle_files(tmp_path, [("a", 0.3), ("b", 0.3), ("c", 0.71), ("d", 0.6),
                                      ("x", 0.1)],
                           [("a", "routeA"), ("b", "routeA"), ("c", "routeA"),
                            ("d", "routeB"), ("x", "elsewhere")], gz=gz)
    env = PATESEnv(_with_block(block), SCENARIO)
    pmf = env.arrival_dist_p
    a, b = env.net.path_index["routeA"], env.net.path_index["routeB"]
    expect_a = np.zeros(env.B)
    expect_a[round(0.3 * 40 - 0.5)] += 2 / 3
    expect_a[round(0.71 * 40 - 0.5)] += 1 / 3
    np.testing.assert_allclose(pmf[a], expect_a, rtol=0, atol=1e-15)
    assert pmf[b, round(0.6 * 40 - 0.5)] == 1.0


def test_one_soc_per_path_equals_per_path_arrival_soc(tmp_path):
    """Vehicle files with one SOC per path reproduce the per-path SOC input bit for bit."""
    soc_csv = tmp_path / "path_soc.csv"
    soc_csv.write_text("path_id,arrival_soc\nrouteA,0.42\nrouteB,0.61\n")
    single = road()
    single["scenarios"][SCENARIO]["per_path_arrival_soc"] = {
        "enabled": True, "file": str(soc_csv), "path_id_prefix": ""}
    block = _vehicle_files(tmp_path, [("a1", 0.42), ("a2", 0.42), ("b1", 0.61)],
                           [("a1", "routeA"), ("a2", "routeA"), ("b1", "routeB")])
    vehicles = copy.deepcopy(single)
    vehicles["scenarios"][SCENARIO]["per_path_soc_distribution"] = block
    _s1, z1 = _run(tmp_path, cfg=single, name="single")
    _s2, z2 = _run(tmp_path, cfg=vehicles, name="vehicles")
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        assert np.array_equal(z1[key], z2[key]), key


@pytest.mark.parametrize("change, match", [
    (lambda b: b.update(file="x.csv"), "either 'file'"),
    (lambda b: b.pop("vehicle_path_file"), "either 'file'"),
    (lambda b: b.update(discrete_pmf=[[0.5, 1.0]]), "discrete_pmf"),
])
def test_vehicle_soc_block_combinations_are_refused(tmp_path, change, match):
    block = _vehicle_files(tmp_path, [("a", 0.3)], [("a", "routeA")])
    change(block)
    with pytest.raises(ValueError, match=match):
        PATESEnv(_with_block(block), SCENARIO)


def test_vehicle_soc_input_errors(tmp_path):
    missing = _vehicle_files(tmp_path, [("a", 0.3)], [("a", "routeA"), ("b", "routeA")])
    with pytest.raises(ValueError, match="has no SOC"):
        PATESEnv(_with_block(missing), SCENARIO)
    twice = _vehicle_files(tmp_path, [("a", 0.3), ("a", 0.4)], [("a", "routeA")])
    with pytest.raises(ValueError, match="twice"):
        PATESEnv(_with_block(twice), SCENARIO)
    nothing = _vehicle_files(tmp_path, [("a", 0.3)], [("a", "nowhere")])
    with pytest.raises(ValueError, match="matched no"):
        PATESEnv(_with_block(nothing), SCENARIO)
    bad = _vehicle_files(tmp_path, [("a", "nan")], [("a", "routeA")])
    with pytest.raises(ValueError, match="SOC"):
        PATESEnv(_with_block(bad), SCENARIO)


# -- command line ----------------------------------------------------------------------
def _cli(tmp_path, *extra):
    out = tmp_path / "cli"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = pates_main(["--config", str(ROAD), "--stations", str(STATIONS), "--out", str(out),
                         "--steps", "120", "--drain-steps", "240", *extra])
    assert rc == 0
    return out


def test_cli_switches_equal_config_keys(tmp_path, capsys):
    out = _cli(tmp_path, "--state-projection", "mean", "--energy-speed-mode", "fixed",
               "--energy-speed-ref-kmh", "35", "--diversion-rule", "all_below_target",
               "--charge-to-full")
    capsys.readouterr()
    cfg_used = json.loads((out / "config_resolved.json").read_text())
    st_used = json.loads((out / "station_config_resolved.json").read_text())
    sc = cfg_used["scenarios"][SCENARIO]
    assert sc["numerics"]["state_projection"] == "mean"
    assert sc["energy_speed_mode"] == "fixed" and sc["energy_speed_ref_kmh"] == 35.0
    assert st_used["service"]["diversion_rule"] == "all_below_target"
    assert st_used["service"]["target_soc"] == 1.0
    cfg = road()
    cfg["numerics"]["state_projection"] = "mean"
    cfg["scenarios"][SCENARIO].update(energy_speed_mode="fixed", energy_speed_ref_kmh=35.0)
    st = stations()
    st["service"].update(diversion_rule="all_below_target", target_soc=1.0)
    _s, z = _run(tmp_path, cfg=cfg, st=st, name="api")
    cli_z = np.load(out / "per_station.npz")
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        assert np.array_equal(cli_z[key], z[key]), key


def test_cli_without_switches_leaves_inputs_alone(tmp_path, capsys):
    out = _cli(tmp_path)
    capsys.readouterr()
    st_used = json.loads((out / "station_config_resolved.json").read_text())
    assert st_used == stations()
    cfg_used = json.loads((out / "config_resolved.json").read_text())
    assert "state_projection" not in cfg_used["numerics"]


def test_cli_switch_overrides_scenario_value(tmp_path, capsys):
    override = json.dumps({"scenarios": {SCENARIO: {"numerics": {"state_projection": "mean"}}}})
    out = _cli(tmp_path, "--overrides", override, "--state-projection", "independent")
    capsys.readouterr()
    cfg_used = json.loads((out / "config_resolved.json").read_text())
    assert cfg_used["scenarios"][SCENARIO]["numerics"]["state_projection"] == "independent"


@pytest.mark.parametrize("extra, message", [
    (["--energy-speed-ref-kmh", "35"], "--energy-speed-ref-kmh applies only"),
    (["--energy-speed-mode", "fixed", "--energy-speed-ref-kmh", "0"], "positive number"),
    (["--energy-speed-mode", "fixed", "--energy-speed-ref-kmh", "nan"], "positive number"),
    (["--state-projection", "joint"], "invalid choice"),
    (["--diversion-rule", "always"], "invalid choice"),
    (["--energy-speed-mode", "constant"], "invalid choice"),
])
def test_cli_rejects_invalid_switches(tmp_path, capsys, extra, message):
    with pytest.raises(SystemExit) as exc:
        pates_main(["--config", str(ROAD), "--stations", str(STATIONS),
                    "--out", str(tmp_path / "x"), *extra])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


# -- GPU backends ----------------------------------------------------------------------
@pytest.mark.parametrize("backend", ["cuda", "cuda-graph"])
def test_gpu_switches_match_cpu(tmp_path, backend):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cfg = road()
    cfg["scenarios"][SCENARIO]["energy_speed_mode"] = "fixed"
    st = stations()
    st["service"].update(diversion_rule="all_below_target", target_soc=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cs, cz = _run(tmp_path, cfg=cfg, st=st, name="cpu")
        gs, gz = _run(tmp_path, cfg=cfg, st=st, name=backend, backend=backend)
    for key in ("load_kw", "arrivals_veh", "queue_veh"):
        np.testing.assert_allclose(gz[key], cz[key], rtol=1e-9, atol=1e-9, err_msg=key)
    assert gs["station"]["total_in"] == pytest.approx(cs["station"]["total_in"], rel=1e-9)
