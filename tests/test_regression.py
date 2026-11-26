"""Regression tests: fixed cases must reproduce the stored results.

Arrays are compared bit for bit. Summary scalars allow a relative difference of
1e-12, because some of them are sums whose last bit depends on the NumPy
version's summation order.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import yaml
from conftest_helpers import DATA

import pates
from pates._core import model as _model

CASES = {
    "G3": dict(road="g3_road.yaml", st="stations_v1.json", scenario="closed_loop_demo",
               steps=180, drain_steps=0),
    "G4a": dict(road="g4a_road.yaml", st="g4_stations.json", scenario="g4", steps=150,
                drain_steps=120),
    "G4b": dict(road="g4b_road.yaml", st="g4_stations.json", scenario="g4", steps=150,
                drain_steps=120),
    "G5": dict(road="g5_road.yaml", st="stations_v1.json", scenario="closed_loop_demo",
               steps=180, drain_steps=180),
    "G6": dict(road="g6_road.yaml", st="stations_v1.json", scenario="closed_loop_demo",
               steps=180, drain_steps=180),
    "G7": dict(road="g1_road.yaml", st="stations_v1.json", scenario="closed_loop_demo",
               steps=360, drain_steps=360,
               overrides={"numerics": {"num_soc_bins": 60, "dt_minutes": 0.5}}),
}


def _road(name):
    cfg = yaml.safe_load((DATA / name).read_text())
    for sc in cfg["scenarios"].values():
        for key in ("time_varying_arrivals", "per_path_soc_distribution"):
            if key in sc and "file" in sc[key]:
                sc[key]["file"] = str(DATA / sc[key]["file"])
    return cfg


def _assert_close(actual, expected, where):
    if isinstance(expected, dict):
        assert set(actual) >= set(expected), where
        for k, v in expected.items():
            _assert_close(actual[k], v, f"{where}.{k}")
    elif isinstance(expected, float) and isinstance(actual, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-300), where
    else:
        assert actual == expected, where


@pytest.mark.parametrize("case", sorted(CASES))
def test_case_reproduces_stored_result(case, tmp_path, monkeypatch):
    spec = dict(CASES[case])
    envs = []
    arm = _model.PATESEnv.arm_stations

    def spy(self, *a, **k):
        envs.append(self)
        return arm(self, *a, **k)

    monkeypatch.setattr(_model.PATESEnv, "arm_stations", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = pates.run_pates(_road(spec.pop("road")), DATA / spec.pop("st"), tmp_path,
                                  **spec)
    env = envs[-1]
    got = np.load(tmp_path / "per_station.npz")
    exp = np.load(DATA / "expected" / f"{case}.npz")
    state = {
        "road": env.x[env.net.active_i, env.net.active_p, :],
        "origin_queue": np.array([env.origin_queue[k] for k in sorted(env.origin_queue)]),
        "exit_buf": env.loop._exit,
        "pool": env.loop.q,
    }
    for key in exp.files:
        actual = got[key] if key in got.files else state[key]
        assert np.array_equal(actual, exp[key]), f"{case}: {key} differs"
    expected = json.loads((DATA / "expected" / f"{case}.summary.json").read_text())
    _assert_close(summary, expected, case)
