"""per_link.npz: shapes, intervals and consistency with the vehicle ledger."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest_helpers import ROAD, SCENARIO, STATIONS

import pates

STATIC = ("link_ids", "from_node", "to_node", "length_km", "lanes", "free_speed_kmh",
          "jam_vehicles", "capacity_vehph")
SERIES = ("vehicles", "speed_kmh", "outflow_veh")


def _run(tmp_path, **kw):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, scenario=SCENARIO, steps=180,
                        drain_steps=180, record_links=True, **kw)
    return s, np.load(tmp_path / "per_link.npz")


def test_arrays_shapes_and_partial_last_interval(tmp_path):
    s, z = _run(tmp_path, link_interval_s=7 * 60)          # k = 7, 360 steps -> 52 intervals
    assert set(z.files) == {*STATIC, "interval_s", *SERIES}
    assert "per_link.npz" in s["files"]
    assert list(z["link_ids"]) == ["l1", "l2", "l3", "l4", "l5"]
    assert list(z["from_node"]) == ["n1", "n2", "n2", "n3", "n4"]
    assert z["interval_s"].tolist() == [420.0]
    np.testing.assert_allclose(z["jam_vehicles"], 143.0 * np.array([3, 2, 2, 2, 3]))
    np.testing.assert_allclose(z["capacity_vehph"], 1474.0)
    for key in SERIES:
        assert z[key].shape == (5, 52) and z[key].dtype == np.float32
    # The last interval holds 360 - 51*7 = 3 steps; compare with a k=1 recording.
    _, one = _run(tmp_path / "k1", link_interval_s=60)
    assert one["vehicles"].shape == (5, 360)
    np.testing.assert_allclose(z["vehicles"][:, -1], one["vehicles"][:, -3:].mean(axis=1),
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z["vehicles"][:, 0], one["vehicles"][:, :7].mean(axis=1),
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z["outflow_veh"][:, -1], one["outflow_veh"][:, -3:].sum(axis=1),
                               rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(z["speed_kmh"][:, 5], one["speed_kmh"][:, 35:42].mean(axis=1),
                               rtol=1e-6)


def test_default_interval_gives_at_most_720(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, steps=180, drain_steps=1000, record_links=True)
    z = np.load(tmp_path / "per_link.npz")
    assert z["interval_s"].tolist() == [120.0]               # k = ceil(1180/720) = 2
    assert z["vehicles"].shape == (5, 590)
    assert s["total_steps"] == 1180
    _, z = _run(tmp_path / "b")
    assert z["interval_s"].tolist() == [60.0] and z["vehicles"].shape == (5, 360)


def test_ledger_consistency(tmp_path):
    s, z = _run(tmp_path, link_interval_s=60)
    c = s["conservation"]
    exited = float(z["outflow_veh"][4].astype(float).sum())   # l5 is the only exit link
    assert abs(exited - c["vehicle_exited"]) / c["vehicle_exited"] < 1e-5
    assert z["vehicles"][:, -1].astype(float).sum() == pytest.approx(c["vehicle_on_road"],
                                                                     abs=1e-6)
    assert np.all(z["vehicles"] >= 0.0)
    assert np.all(z["vehicles"] <= z["jam_vehicles"][:, None] * (1 + 1e-6))
    assert np.all(z["speed_kmh"] <= z["free_speed_kmh"][:, None] * (1 + 1e-6))


def test_on_road_matches_ledger_mid_run(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, steps=90, record_links=True,
                        link_interval_s=60)
    z = np.load(tmp_path / "per_link.npz")
    assert z["vehicles"][:, -1].astype(float).sum() == pytest.approx(
        s["conservation"]["vehicle_on_road"], rel=1e-6)


def test_recording_does_not_change_results(tmp_path):
    a = pates.run_pates(ROAD, STATIONS, tmp_path / "a", steps=180, drain_steps=60)
    b = pates.run_pates(ROAD, STATIONS, tmp_path / "b", steps=180, drain_steps=60,
                        record_links=True, link_interval_s=300)
    za, zb = np.load(tmp_path / "a/per_station.npz"), np.load(tmp_path / "b/per_station.npz")
    assert za.files == zb.files
    for key in za.files:
        assert np.array_equal(za[key], zb[key]), key
    for s in (a, b):
        s.pop("wall_time_s")
        s.pop("files")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert not (tmp_path / "a/per_link.npz").exists()


def test_station_table(tmp_path):
    s = pates.run_pates(ROAD, STATIONS, tmp_path, steps=5, plug_scale=0.57)
    assert s["stations"] == [{"index": 0, "id": "central_fcs", "plugs": 6,
                              "charge_link_ids": ["l3", "l2"]}]


def test_bad_interval_rejected(tmp_path):
    with pytest.raises(ValueError, match="link_interval_s"):
        pates.run_pates(ROAD, STATIONS, tmp_path, steps=5, record_links=True, link_interval_s=0)


def test_cli_record_links(tmp_path):
    from pates.cli import main
    assert main(["--config", str(ROAD), "--stations", str(STATIONS), "--out", str(tmp_path),
                 "--steps", "30", "--record-links", "--link-interval-s", "600"]) == 0
    z = np.load(tmp_path / "per_link.npz")
    assert z["vehicles"].shape == (5, 3)
