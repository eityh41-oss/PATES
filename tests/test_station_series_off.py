"""record_stations=False: no per-station series, same totals."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
from conftest_helpers import ROAD, SCENARIO, STATIONS
from test_validation import _env

import pates


def _run(out, **kw):
    s = pates.run_pates(ROAD, STATIONS, out, scenario=SCENARIO, steps=180, drain_steps=180, **kw)
    return s, np.load(out / "per_station.npz")


def test_totals_identical_without_series(tmp_path):
    on, zon = _run(tmp_path / "on")
    off, zoff = _run(tmp_path / "off", record_stations=False)
    assert set(zoff.files) == {"station_ids", "plugs", "epoch_s"}
    for key in zoff.files:
        np.testing.assert_array_equal(zoff[key], zon[key])
    assert off["per_station"] is None and on["per_station"] is not None
    assert off["station"] == on["station"]
    assert off["conservation"] == on["conservation"]
    assert off["stations"] == on["stations"]


def test_cli_flag(tmp_path):
    out = tmp_path / "cli"
    cmd = [sys.executable, "-m", "pates", "--config", str(ROAD), "--stations", str(STATIONS),
           "--out", str(out), "--scenario", SCENARIO, "--steps", "60", "--drain-steps", "60",
           "--no-station-series"]
    subprocess.run(cmd, check=True, env=_env(), capture_output=True)
    assert set(np.load(out / "per_station.npz").files) == {"station_ids", "plugs", "epoch_s"}
    assert json.loads((out / "summary.json").read_text())["per_station"] is None
