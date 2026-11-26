"""Invalid inputs fail with clear errors before a run starts."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import pytest
from conftest_helpers import ROAD, ROOT, SCENARIO, STATIONS, road, stations

import pates
from pates.cli import main as cli_main

# -- station config ---------------------------------------------------------


def _bad(mutate):
    st = stations()
    mutate(st)
    return st


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda st: st["paths"][0].pop("path_id"), r"paths\[0\].*path_id"),
    (lambda st: st["paths"][0].pop("charge_link_id"), r"paths\[0\].*charge_link_id"),
    (lambda st: st["stations"][0].pop("plugs"), r"stations\[0\].*plugs"),
    (lambda st: st["stations"][0].pop("station_index"), r"stations\[0\].*station_index"),
    (lambda st: st["stations"][0].update(station_index=1), "dense"),
    (lambda st: st["paths"][0].update(station_index=3), "outside"),
    (lambda st: st["stations"][0].update(plugs=0.2), "at least one plug"),
    (lambda st: st["stations"][0].update(plugs=float("nan")), "plugs"),
    (lambda st: st["service"].update(trigger_soc=0.9), "trigger_soc < target_soc"),
    (lambda st: st["service"].update(battery_kwh=float("nan")), "finite"),
    (lambda st: st["service"].update(plug_power_kw=float("nan")), "finite"),
    (lambda st: st["service"].update(efficiency=1.5), "efficiency"),
    (lambda st: st["service"].pop("battery_kwh"), "battery_kwh"),
    (lambda st: st.update(extra=1), "unknown key"),
    (lambda st: st["stations"][0].update(note="x"), "unknown key"),
    (lambda st: st["paths"][0].update(qbm_path_id="routeA"), "unknown key"),
    (lambda st: st["service"].update(price=1.0), "unknown key"),
    (lambda st: st.update(paths=[]), "no chargeable paths"),
    (lambda st: st.update(schema="pates/station_config/v0"), "unsupported station config schema"),
])
def test_station_config_validation_errors(mutate, match):
    with pytest.raises(ValueError, match=match):
        pates.station_inputs(_bad(mutate))


def test_station_config_v1_requires_its_path_key():
    st = stations()
    st["schema"] = "pates/station_config/v1"
    with pytest.raises(ValueError, match="qbm_path_id"):
        pates.station_inputs(st)


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda st: st["paths"][0].update(path_id="nope"), "not a path"),
    (lambda st: st["paths"][0].update(charge_link_id="zz"), "not a link"),
    (lambda st: st["paths"][0].update(charge_link_id="l2"), "does not traverse"),
    (lambda st: st["paths"][0].update(charge_link_id="l5"), "last link"),
    (lambda st: st["paths"][1].update(path_id="routeA", charge_link_id="l1"), "more than one station"),
])
def test_station_paths_checked_against_network(mutate, match):
    env = pates.PATESEnv(road())
    with pytest.raises(ValueError, match=match):
        env.arm_stations(_bad(mutate))


def test_station_rejoining_on_an_origin_link_is_rejected():
    cfg = road()
    net = cfg["scenarios"][SCENARIO]["network"]
    net["links"].append({"id": "l0", "from": "n0", "to": "n1", "length_km": 1.0, "lanes": 1})
    net["nodes"]["n0"] = [-1.0, 0.0]
    net["paths"].append({"id": "routeC", "links": ["l0", "l1", "l3", "l5"], "proportion": 1.0})
    net["arrivals"]["l0"] = 10.0
    # l1 is now both an origin link and the successor of l0 on routeC.
    with pytest.raises(ValueError, match="entered from upstream"):
        pates.PATESEnv(cfg)


def test_unknown_backend_and_cpu_device_warning(tmp_path):
    with pytest.raises(ValueError, match="backend"):
        pates.run_pates(ROAD, STATIONS, tmp_path, backend="gpu", steps=5)
    with pytest.warns(UserWarning, match="ignored by the cpu backend"):
        pates.run_pates(ROAD, STATIONS, tmp_path, device="cuda:3", steps=5)


@pytest.mark.skipif(importlib.util.find_spec("torch") is not None, reason="torch is installed")
def test_gpu_backend_without_torch_message(tmp_path):
    with pytest.raises(RuntimeError, match="PyTorch"):
        pates.run_pates(ROAD, STATIONS, tmp_path, backend="cuda", steps=5)
    with pytest.raises(RuntimeError, match="PyTorch"):
        pates.PATESEnv(road()).arm_stations(stations(), backend="cuda-graph")


# -- road config ------------------------------------------------------------


def _road(mutate):
    cfg = road()
    mutate(cfg["scenarios"][SCENARIO])
    return cfg


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda sc: sc["network"]["paths"][0].update(links=["l1", "l4", "l5"]), "not contiguous"),
    (lambda sc: sc["network"]["paths"][0].update(links=["l1", "l9"]), "unknown link"),
    (lambda sc: sc["network"].update(arrivals={"l1": 120.0, "l3": 5.0}), "not the first link"),
    (lambda sc: sc["network"].update(arrivals={}), "no arrivals entry"),
    (lambda sc: sc.update(charging={"enabled": True}), "charging"),
    (lambda sc: sc.update(charging_links={"l2": 0.1}), "charging_links"),
    (lambda sc: sc.update(rescue={"enabled": True}), "rescue"),
    (lambda sc: sc.update(charging_stations=[{"id": 1}]), "charging_stations"),
])
def test_road_config_validation_errors(mutate, match):
    with pytest.raises(ValueError, match=match):
        pates.PATESEnv(_road(mutate))


@pytest.mark.parametrize(("nodes", "match"), [
    ([1, 2], "must map node ids"),
    ({"n1": [0, 0], "n2": [1, 0], "n3": [2, 1], "n4": [3, 0]}, r"no coordinates.*n5"),
    ({"n1": [0, 0], "n2": [1, 0], "n3": [2, 1], "n4": [3, 0], "n5": [4]}, "two finite"),
    ({"n1": [0, 0], "n2": [1, 0], "n3": [2, float("nan")], "n4": [3, 0], "n5": [4, 0]},
     "two finite"),
    ({"n1": [0, 0], "n2": [1, 0], "n3": [2, "a"], "n4": [3, 0], "n5": [4, 0]}, "two finite"),
])
def test_node_coordinates_validation(nodes, match):
    with pytest.raises(ValueError, match=match):
        pates.PATESEnv(_road(lambda sc: sc["network"].update(nodes=nodes)))


def test_node_coordinates_are_optional_and_kept(tmp_path):
    pates.PATESEnv(_road(lambda sc: sc["network"].pop("nodes")))
    pates.run_pates(ROAD, STATIONS, tmp_path, steps=5)
    cfg = json.loads((tmp_path / "config_resolved.json").read_text())
    assert cfg["scenarios"][SCENARIO]["network"]["nodes"]["n3"] == [4.0, 1.732]


def test_unknown_scenario_is_reported(tmp_path):
    with pytest.raises(KeyError, match="nope"):
        pates.run_pates(ROAD, STATIONS, tmp_path, scenario="nope", steps=5)


# -- command line -----------------------------------------------------------


def _env():
    """Subprocess environment that imports pates from this tree even when not installed."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])])
    return env


def _cli(*extra):
    return ["--config", str(ROAD), "--stations", str(STATIONS), "--out", "unused", *extra]


@pytest.mark.parametrize("value", ["{bad", "[1, 2]", "3"])
def test_cli_rejects_bad_overrides(value, capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(_cli("--overrides", value))
    assert exc.value.code == 2
    assert "--overrides" in capsys.readouterr().err


def test_cli_rejects_device_with_cpu_backend(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(_cli("--device", "cuda:1"))
    assert exc.value.code == 2


def test_cli_main_accepts_argv_and_module_entry(tmp_path):
    rc = cli_main(["--config", str(ROAD), "--stations", str(STATIONS), "--out", str(tmp_path / "a"),
                   "--steps", "20", "--overrides", '{"numerics": {"dt_minutes": 0.5}}'])
    assert rc == 0
    p = subprocess.run([sys.executable, "-m", "pates", "--help"], capture_output=True, text=True,
                       cwd=ROOT, env=_env())
    assert p.returncode == 0 and "pates-run" in p.stdout


# -- campaign ---------------------------------------------------------------


def _campaign(manifest, out):
    return subprocess.run([sys.executable, str(ROOT / "scripts/run_pates_campaign.py"),
                           "--manifest", str(manifest), "--out", str(out), "--workers", "2"],
                          capture_output=True, text=True, env=_env())


def test_campaign_duplicate_ids_rejected(tmp_path):
    m = tmp_path / "m.csv"
    m.write_text("scenario_id,config,stations,steps\n"
                 f"a,{ROAD},{STATIONS},10\na,{ROAD},{STATIONS},10\n")
    p = _campaign(m, tmp_path / "out")
    assert p.returncode == 2 and "unique" in p.stderr


def test_campaign_paths_relative_to_manifest(tmp_path):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "road.yaml").write_text(ROAD.read_text())
    (tmp_path / "cfg" / "st.json").write_text(STATIONS.read_text())
    m = tmp_path / "cfg" / "m.csv"
    m.write_text("scenario_id,config,stations,steps\na,road.yaml,st.json,10\nb,road.yaml,st.json,12\n")
    p = _campaign(m, tmp_path / "out")
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "out" / "a" / "summary.json").exists()
    assert (tmp_path / "out" / "b" / "summary.json").exists()
