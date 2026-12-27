"""Public release contract for the current closed-loop PATES model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import pates
from pates._core.cli import pates_main

ROOT = Path(__file__).resolve().parents[1]
ROAD = ROOT / "config/examples/pates_closed_loop.yaml"
STATIONS = ROOT / "config/examples/pates_closed_loop_stations.json"


def test_public_package_exposes_only_pates():
    assert pates.__version__ == "1.0.0"
    assert set(pates.__all__) == {
        "__version__",
        "BACKENDS",
        "PATESEnv",
        "RUN_SCHEMA",
        "STATION_CONFIG_SCHEMA",
        "run_pates",
        "station_inputs",
        "turn_delays_from_sumo_net",
        "nodal_load",
        "reactive_power",
        "window_average",
    }
    assert not hasattr(pates, "TrafficEnergyStateEnv")
    assert not hasattr(pates, "run_qbm")


def test_station_schema_is_strict_and_current():
    cfg = json.loads(STATIONS.read_text())
    paths, plugs, service = pates.station_inputs(cfg)
    assert cfg["schema"] == "pates/station_config/v2"
    assert len(paths) == 2
    assert plugs.tolist() == [10.0]
    assert service["plug_power_kw"] == 150.0

    legacy = dict(cfg)
    legacy["schema"] = "pates._core/pates_station_config/v1"
    with pytest.raises(ValueError, match="unsupported station config schema"):
        pates.station_inputs(legacy)


def test_closed_loop_run_writes_current_output_bundle(tmp_path):
    out = tmp_path / "run"
    summary = pates.run_pates(
        ROAD,
        STATIONS,
        out,
        scenario="closed_loop_demo",
        backend="cpu",
        steps=180,
        drain_steps=180,
    )

    assert summary["schema"] == "pates/closed_loop_run/v2"
    assert summary["station_rule"] == "proportional_service_fluid_pool"
    assert summary["station"]["station_rule"] == summary["station_rule"]
    assert "station_queue_rule" not in summary["station"]
    assert summary["station"]["total_in"] > 0
    assert summary["station"]["total_out"] > 0
    assert summary["station"]["peak_queue_veh"] > 1
    assert summary["station"]["censored"] is False
    assert abs(summary["conservation"]["vehicle_residual"]) < 1e-8
    assert set(summary["files"]) == {
        "summary.json",
        "config_resolved.json",
        "station_config_resolved.json",
        "per_station.npz",
    }
    arrays = np.load(out / "per_station.npz")
    assert arrays["load_kw"].shape == (1, 360)
    assert arrays["arrivals_veh"].shape == arrays["load_kw"].shape
    assert json.loads((out / "summary.json").read_text())["model"] == "PATES"


def test_environment_api_uses_proportional_service_and_reentry():
    road = yaml.safe_load(ROAD.read_text())
    stations = json.loads(STATIONS.read_text())
    env = pates.PATESEnv(road, "closed_loop_demo")
    env.arm_stations(stations, backend="cpu")
    env.reset()
    env.run(180)
    assert env.loop.total_in > 0
    assert env.loop.total_out > 0
    assert env.reinjected_by_station_path.sum() > 0
    assert env.pates_report()["station"]["station_rule"] == (
        "proportional_service_fluid_pool"
    )


def test_single_command_help_and_execution(tmp_path):
    with pytest.raises(SystemExit) as exc:
        pates_main(["--help"])
    assert exc.value.code == 0

    out = tmp_path / "cli"
    rc = pates_main(
        [
            "--config",
            str(ROAD),
            "--stations",
            str(STATIONS),
            "--scenario",
            "closed_loop_demo",
            "--backend",
            "cpu",
            "--steps",
            "60",
            "--drain-steps",
            "60",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert (out / "summary.json").exists()
