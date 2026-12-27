"""The paper's run definitions, checked on a two-link scenario on the CPU."""
from __future__ import annotations

import csv
import gzip
import importlib
import json

import pytest

ROAD = {
    "energy": {"omega": [4.23e-07, -6.44e-05, 0.00259, -0.0036, 0.0403], "L_max_km": 478.2,
               "v_floor_kmh": 1.0, "v_valid_max_kmh": 60.0, "xi0_per_h": 0.0},
    "numerics": {"dt_minutes": 0.2, "num_soc_bins": 60, "boundary_mode": "deplete",
                 "dt_floor_min": 0.2},
    "fd_default": {"vf": 60.0, "capacity": 1474.0, "kc": 46.1, "kj": 143.0},
    "observables": {"low_soc_threshold": 0.85},
    "scenarios": {"case-a": {
        "horizon_minutes": 60.0,
        "arrival_soc": 0.225,
        "network": {
            "links": [{"id": "1", "from": 1, "to": 2, "length_km": 0.5, "lanes": 1},
                      {"id": "2", "from": 2, "to": 3, "length_km": 0.5, "lanes": 1}],
            "paths": [{"id": "u1", "links": ["1", "2"], "proportion": 1.0}],
            "arrivals": {"1": 60.0},
        },
    }},
}
STATIONS = {
    "schema": "pates/station_config/v2",
    "stations": [{"station_index": 0, "station_id": "s0", "plugs": 4.0}],
    "paths": [{"path_id": "u1", "charge_link_id": "1", "station_index": 0}],
    "service": {"trigger_soc": 0.3, "target_soc": 0.80833, "battery_kwh": 84.7,
                "plug_power_kw": 120.0, "efficiency": 0.95},
}


def _write_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)


@pytest.fixture
def run(tmp_path, monkeypatch):
    scenario = tmp_path / "scenarios" / "case-a"
    scenario.mkdir(parents=True)
    (scenario / "road.json").write_text(json.dumps(ROAD), encoding="utf-8")
    (scenario / "stations.json").write_text(json.dumps(STATIONS), encoding="utf-8")
    _write_gz(scenario / "vehicles.csv.gz",
              [["id", "depart_s", "initial_soc", "path"], ["v1", 0, 0.225, "u1"],
               ["v2", 5, 0.225, "u1"]])
    _write_gz(tmp_path / "soc_variation" / "twenty" / "case-a" / "w0.15.csv.gz",
              [["id", "initial_soc"], ["v1", 0.15], ["v2", 0.45]])
    (tmp_path / "steps.json").write_text(
        json.dumps({"scenarios/case-a": 120, "soc-twenty/case-a/w0.15": 120}), encoding="utf-8")
    monkeypatch.setenv("PATES_PAPER_DATA", str(tmp_path))
    from paper.common import paths
    from paper.simulate import run as module
    importlib.reload(paths)
    yield importlib.reload(module)
    monkeypatch.undo()
    importlib.reload(paths)
    importlib.reload(module)


def test_every_variant_runs_and_differs_where_it_should(run, tmp_path):
    case, = run.list_cases("scenarios")
    energy = {}
    for variant in run.VARIANTS:
        summary = run.run_case(case, variant, tmp_path / variant, "cpu", None)
        assert summary["total_steps"] == 120
        resolved = json.loads((tmp_path / variant / "station_config_resolved.json").read_text())
        energy[variant] = summary["station"]["total_in"], resolved["service"]
    assert energy["divert-all-full"][1]["target_soc"] == 1.0
    assert energy["divert-all"][1]["diversion_rule"] == "all_below_target"
    assert energy["pates"][1].get("diversion_rule", "below_trigger") == "below_trigger"


def test_vehicle_soc_changes_the_diverted_share(run, tmp_path):
    base, = run.list_cases("scenarios")
    spread, = run.list_cases("soc-twenty")
    full = run.run_case(base, "pates", tmp_path / "a", "cpu", None)["station"]["total_in"]
    half = run.run_case(spread, "pates", tmp_path / "b", "cpu", None)["station"]["total_in"]
    assert half == pytest.approx(full / 2, rel=1e-6)


def test_missing_data_names_the_archive(run):
    with pytest.raises(FileNotFoundError, match=r"paper/README\.md"):
        run.data_file("no-such-file")
