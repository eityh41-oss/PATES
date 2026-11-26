"""Tests for the local PATES browser app (``pates-app``)."""

from __future__ import annotations

import http.client
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

import pates
from pates.app import network as net_view
from pates.app import server as app_server
from pates.app import service

ROAD = service.EXAMPLES_DIR / "pates_closed_loop.yaml"
STATIONS = service.EXAMPLES_DIR / "pates_closed_loop_stations.json"
PEAK_QUEUE_REFERENCE = 106.571
DEFAULTS = {"steps": 180, "drain_steps": 180, "backend": "cpu"}


@pytest.fixture(scope="module")
def example() -> dict:
    return service.load_example("closed_loop_demo")


def _run(example: dict, job_dir: Path, **params) -> dict:
    outcome = service.run_job(
        job_dir, example["config_text"], example["config_name"], example["stations_text"],
        {**DEFAULTS, **params}, stations_name=example["stations_name"])
    assert outcome["status"] == "done", outcome.get("error")
    return outcome


@pytest.fixture(scope="module")
def baseline(example, tmp_path_factory) -> tuple[Path, dict]:
    job_dir = tmp_path_factory.mktemp("baseline")
    return job_dir, _run(example, job_dir)


def test_examples_come_from_the_package():
    example = service.load_example("closed_loop_demo")
    assert example["config_text"] == ROAD.read_text(encoding="utf-8")
    assert json.loads(example["stations_text"])["schema"] == "pates/station_config/v2"


def test_inspect_example(example):
    info = service.inspect_inputs(example["config_text"], example["config_name"],
                                  example["stations_text"], example["stations_name"])
    assert info["ok"] is True
    assert [s["name"] for s in info["scenarios"]] == ["closed_loop_demo"]
    assert info["scenarios"][0]["default_steps"] == 180
    assert info["scenarios"][0]["dt_s"] == 60.0
    assert info["scenarios"][0]["num_soc_bins"] == 40
    assert info["stations"] == [{"index": 0, "id": "central_fcs", "plugs": 10.0}]
    assert set(info["service"]) == set(service.SERVICE_KEYS)


def test_run_job_matches_direct_run(baseline, tmp_path):
    _, outcome = baseline
    direct = pates.run_pates(ROAD, STATIONS, tmp_path, scenario="closed_loop_demo",
                             backend="cpu", steps=180, drain_steps=180)
    with np.load(tmp_path / "per_station.npz") as data:
        npz_peak = float(data["queue_veh"].sum(axis=0).max())
    kpis = outcome["result"]["kpis"]
    expected = direct["station"]["peak_queue_veh"]
    assert abs(kpis["peak_queue_veh"] - expected) / expected < 1e-12
    assert abs(kpis["peak_queue_veh"] - npz_peak) / npz_peak < 1e-12
    assert abs(kpis["peak_queue_veh"] - PEAK_QUEUE_REFERENCE) < 1e-3
    assert abs(kpis["vehicle_residual"]) < 1e-8
    assert kpis["vehicle_origin_queue"] == direct["conservation"]["vehicle_origin_queue"]
    assert kpis["vehicle_clipped"] == direct["conservation"]["vehicle_clipped"]
    assert kpis["backend"] == "cpu" and kpis["total_steps"] == 360 and kpis["epoch_s"] == 60.0
    assert set(outcome["result"]["files"]) == set(service.DOWNLOADS)
    assert outcome["result"]["capacity_kw"] == 10 * 150.0
    assert outcome["result"]["demand_end_h"] == 3.0
    assert 0 < kpis["peak_queue_time_h"] <= 6.0


def test_capacity_follows_effective_station_config(example, tmp_path):
    result = _run(example, tmp_path, plug_scale=1.5, plug_power_kw=100, steps=60)["result"]
    assert result["capacity_kw"] == 15 * 100.0
    assert result["demand_end_h"] == 1.0


def test_demand_scale_doubles_injected_vehicles(example, baseline, tmp_path):
    base_dir, _ = baseline
    _run(example, tmp_path, demand_scale=2)
    one = json.loads((base_dir / "summary.json").read_text())["conservation"]["vehicle_injected"]
    two = json.loads((tmp_path / "summary.json").read_text())["conservation"]["vehicle_injected"]
    assert abs(two / (2.0 * one) - 1.0) < 1e-9


def test_scale_demand_covers_time_varying_arrivals(example, tmp_path):
    cfg = yaml.safe_load(example["config_text"])
    flows = tmp_path / "flows.csv"
    flows.write_text("time_min,path_id,flow_vehph\n0,routeA,60\n0,routeB,40\n"
                     "60,routeA,90\n60,routeB,30\n", encoding="utf-8")
    cfg["scenarios"]["closed_loop_demo"]["time_varying_arrivals"] = {
        "enabled": True, "file": str(flows), "path_id_prefix": ""}
    scaled = service.scale_demand(cfg, "closed_loop_demo", 3.0, scratch_dir=tmp_path / "s")
    assert cfg["scenarios"]["closed_loop_demo"]["time_varying_arrivals"]["file"] == str(flows)
    assert scaled["scenarios"]["closed_loop_demo"]["network"]["arrivals"] == {"l1": 360.0}
    injected = []
    for name, data in (("one", cfg), ("three", scaled)):
        summary = pates.run_pates(data, STATIONS, tmp_path / name, steps=120, drain_steps=0)
        injected.append(summary["conservation"]["vehicle_injected"])
    assert injected[0] > 0
    assert abs(injected[1] / (3.0 * injected[0]) - 1.0) < 1e-9


def test_form_overrides_apply_and_blanks_keep_file_values(example, tmp_path):
    _run(example, tmp_path / "a", plug_power_kw=120, battery_kwh="")
    resolved = json.loads((tmp_path / "a/station_config_resolved.json").read_text())
    assert resolved["service"]["plug_power_kw"] == 120.0
    assert resolved["service"]["battery_kwh"] == 60.0
    _, _, kwargs = service.build_run_inputs(
        example["config_text"], example["config_name"], example["stations_text"],
        {"dt_minutes": 0.5, "num_soc_bins": "20", "steps": ""},
        stations_name=example["stations_name"])
    assert kwargs["overrides"] == {"numerics": {"dt_minutes": 0.5, "num_soc_bins": 20}}
    assert kwargs["steps"] is None and kwargs["drain_steps"] == 0


@pytest.mark.parametrize(("change", "needle"), [
    ({"stations_text": "{not json"}, "not valid JSON"),
    ({"stations_text": json.dumps({"stations": []})}, "schema"),
    ({"stations_text": json.dumps({**json.loads(STATIONS.read_text()), "extra": 1})}, "unknown key"),
    ({"params": {"trigger_soc": 0.9}}, "trigger_soc"),
    ({"params": {"scenario": "nope"}}, "Unknown scenario"),
    ({"params": {"steps": -5}}, "steps"),
    ({"params": {"drain_steps": 1.5}}, "drain_steps"),
    ({"params": {"efficiency": 1.5}}, "efficiency"),
    ({"config_name": "road.txt"}, "Unsupported file type"),
])
def test_invalid_inputs_give_structured_errors(example, tmp_path, change, needle):
    args = {"config_text": example["config_text"], "config_name": example["config_name"],
            "stations_text": example["stations_text"], "params": dict(DEFAULTS)}
    for key, value in change.items():
        args[key] = {**args[key], **value} if key == "params" else value
    outcome = service.run_job(tmp_path, args["config_text"], args["config_name"],
                              args["stations_text"], args["params"])
    assert outcome["status"] == "error"
    assert needle in outcome["error"]
    if "params" not in change:
        info = service.inspect_inputs(args["config_text"], args["config_name"], args["stations_text"])
        assert info["ok"] is False and needle in info["error"]


def test_v1_station_file_runs_when_the_model_reads_it(example, tmp_path):
    v1 = json.loads(example["stations_text"])
    v1["schema"] = "pates/station_config/v1"
    for row in v1["paths"]:
        row["qbm_path_id"] = row.pop("path_id")
    info = service.inspect_inputs(example["config_text"], example["config_name"], json.dumps(v1))
    assert info["ok"] is True
    outcome = service.run_job(tmp_path, example["config_text"], example["config_name"],
                              json.dumps(v1), DEFAULTS)
    assert outcome["status"] == "done", outcome.get("error")
    assert abs(outcome["result"]["kpis"]["peak_queue_veh"] - PEAK_QUEUE_REFERENCE) < 1e-3


def test_model_exceptions_are_reported_not_raised(example, tmp_path):
    def broken(*args, **kwargs):
        raise RuntimeError("solver diverged\nsecond line")

    outcome = service.run_job(tmp_path, example["config_text"], example["config_name"],
                              example["stations_text"], DEFAULTS, run_fn=broken)
    assert outcome["status"] == "error"
    assert outcome["error"] == "RuntimeError: solver diverged"


def _arrays(rng, S, H):
    load = rng.random((S, H)) * 100.0
    return {"load_kw": load, "arrivals_veh": rng.random((S, H)), "queue_veh": rng.random((S, H)),
            "grid_energy_kwh": load.sum(axis=1) / 60.0, "plugs": np.full(S, 4.0),
            "peak_kw": load.max(axis=1), "peak_epoch": load.argmax(axis=1),
            "peak_queue_veh": np.ones(S), "utilisation": np.full(S, 0.5),
            "station_ids": np.array([f"s{i}" for i in range(S)]), "epoch_s": np.array(60.0)}


SUMMARY = {"epoch_s": 60.0, "total_steps": 5000, "traffic_steps": 2500, "station": {"a": 1.0},
           "conservation": {"vehicle_residual": 0.0, "vehicle_origin_queue": 3.0, "vehicle_clipped": 0.0}}


def test_result_payload_downsamples_long_runs():
    rng = np.random.default_rng(0)
    arrays = _arrays(rng, 3, 5000)
    payload = service.result_payload(SUMMARY, arrays, plug_power_kw=50.0)
    series = payload["series"]
    block = series["display_block_steps"]
    assert block == 4 and len(series["time_h"]) <= service.MAX_DISPLAY_POINTS
    total = np.asarray(series["load_kw"]["total"])
    assert abs(total.sum() * block / arrays["load_kw"].sum() - 1.0) < 1e-12
    for i, row in enumerate(series["load_kw"]["stations"]):
        assert abs(np.sum(row["values"]) * block / arrays["load_kw"][i].sum() - 1.0) < 1e-12
    assert np.allclose(series["queue_veh"]["total"],
                       arrays["queue_veh"].sum(axis=0).reshape(-1, block).max(axis=1))
    assert payload["capacity_kw"] == 3 * 4 * 50.0 and payload["demand_end_h"] == 2500 / 60
    assert payload["kpis"]["vehicle_origin_queue"] == 3.0
    assert [row["id"] for row in payload["stations"]] == ["s0", "s1", "s2"]

    many = service.result_payload(SUMMARY, _arrays(rng, 12, 10))
    assert len(many["series"]["load_kw"]["stations"]) == service.MAX_DISPLAY_STATIONS
    assert len(many["stations"]) == 12 and many["capacity_kw"] is None


def test_csv_export_is_full_resolution(baseline):
    job_dir, _ = baseline
    with np.load(job_dir / "per_station.npz") as data:
        S, H = data["load_kw"].shape
        energy = data["grid_energy_kwh"]
        epoch_s = float(np.asarray(data["epoch_s"]).reshape(-1)[0])
    lines = (job_dir / "station_load.csv").read_text().splitlines()
    assert lines[0] == "time_s,station_index,station_id,load_kw,arrivals_veh,queue_veh"
    rows = [line.split(",") for line in lines[1:]]
    assert len(rows) == S * H
    assert rows[0][0] == "0" and rows[-1][0] == str(int((H - 1) * epoch_s))
    for s in range(S):
        total = sum(float(r[3]) for r in rows if int(r[1]) == s) * epoch_s / 3600.0
        assert abs(total - energy[s]) <= 1e-9 * max(1.0, energy[s])
    assert len((job_dir / "station_summary.csv").read_text().splitlines()) == S + 1


# -- HTTP -------------------------------------------------------------------
@pytest.fixture
def live_server(tmp_path):
    started = []

    def factory(**kwargs):
        srv = app_server.create_server("127.0.0.1", 0, str(tmp_path / "work"), **kwargs)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        started.append(srv)
        return srv

    yield factory
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _request(base: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _wait(base: str, job_id: str) -> dict:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        _, body = _request(base, f"/api/job/{job_id}")
        job = json.loads(body)
        if job["status"] != "running":
            return job
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_http_smoke(live_server):
    srv = live_server()
    base = srv.url.rstrip("/")
    status, body = _request(base, "/")
    assert status == 200 and b"<title>PATES App</title>" in body
    status, body = _request(base, "/api/meta")
    meta = json.loads(body)
    assert status == 200 and meta["version"] == pates.__version__ and "cpu" in meta["backends"]
    for name in ("app.js", "charts.js", "network.js", "i18n.js", "style.css"):
        assert _request(base, f"/static/{name}")[0] == 200

    status, body = _request(base, "/api/run", {"example": "closed_loop_demo", "params": DEFAULTS})
    assert status == 202
    job_id = json.loads(body)["job_id"]
    job = _wait(base, job_id)
    assert job["status"] == "done", job.get("error")
    assert abs(job["result"]["kpis"]["peak_queue_veh"] - PEAK_QUEUE_REFERENCE) < 1e-3
    network = job["result"]["network"]
    assert network["layout"] == "coordinates" and len(network["nodes"]) == 5
    assert [s["node"] for s in network["stations"]] == ["n4"]
    assert np.array(network["frames"]["vehicles"]).shape == (360, 5)
    assert len(network["frames"]["station_load_kw"]) == 360
    status, body = _request(base, f"/api/job/{job_id}/download?file=per_link.npz")
    assert status == 200 and body[:2] == b"PK"

    status, body = _request(base, f"/api/job/{job_id}/download?file=station_load.csv")
    assert status == 200 and body.startswith(b"time_s,station_index")
    status, body = _request(base, f"/api/job/{job_id}/download?file=bundle.zip")
    assert status == 200
    with zipfile.ZipFile(io.BytesIO(body)) as zf:
        assert "pates_result/summary.json" in zf.namelist()

    for path in (f"/api/job/{job_id}/download?file=../../etc/passwd",
                 f"/api/job/{job_id}/download?file=summary.json/../../x",
                 "/api/job/..%2F..%2Fetc/download?file=summary.json",
                 "/api/job/ZZZ/download?file=summary.json",
                 "/api/job/000000000000",
                 "/static/../server.py",
                 "/nope"):
        status, body = _request(base, path)
        assert status in (400, 404), path
        assert "error" in json.loads(body)

    status, body = _request(base, "/api/run", {"example": "closed_loop_demo",
                                               "params": {"steps": 0}})
    assert status == 400 and "steps" in json.loads(body)["error"]
    status, body = _request(base, "/api/inspect", {"config_text": "a: [", "config_name": "x.yaml",
                                                   "stations_text": "{}"})
    assert status == 200 and json.loads(body)["ok"] is False

    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("POST", "/api/run", body=b"{bad json", headers={"Content-Type": "application/json"})
    assert conn.getresponse().status == 400
    conn.close()
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.putrequest("POST", "/api/run")
    conn.putheader("Content-Length", str(app_server.MAX_BODY_BYTES + 1))
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()


def test_second_run_while_busy_is_rejected(live_server):
    release = threading.Event()

    def blocking_run(cfg, station_cfg, output_dir, **kwargs):
        release.wait(10)
        return pates.run_pates(cfg, station_cfg, output_dir, **kwargs)

    srv = live_server(run_fn=blocking_run)
    base = srv.url.rstrip("/")
    body = {"example": "closed_loop_demo", "params": DEFAULTS}
    status, first = _request(base, "/api/run", body)
    assert status == 202
    status, second = _request(base, "/api/run", body)
    assert status == 409 and "already" in json.loads(second)["error"]
    release.set()
    assert _wait(base, json.loads(first)["job_id"])["status"] == "done"
    assert _request(base, "/api/run", body)[0] == 202


# ---------- network view ----------

def _scenario(links, nodes=None):
    net = {"links": [{"id": f"{a}{b}", "from": a, "to": b, "length_km": 1.0} for a, b in links]}
    if nodes is not None:
        net["nodes"] = nodes
    return {"network": net}


def test_schematic_layout_is_deterministic_and_normalised(example):
    sc = yaml.safe_load(example["config_text"])["scenarios"]["closed_loop_demo"]
    del sc["network"]["nodes"]
    first, layout = net_view.network_layout(sc)
    second, _ = net_view.network_layout(sc)
    assert layout == "schematic" and first == second
    xy = np.array([[n["x"], n["y"]] for n in first])
    assert xy.min() >= 0.0 and xy.max() <= 1.0
    assert len({(round(x, 3), round(y, 3)) for x, y in xy}) == len(first)


def test_planar_coordinates_keep_aspect_and_point_y_up():
    sc = _scenario([("a", "b"), ("b", "c")], {"a": [0, 0], "b": [1000, 0], "c": [1000, 500]})
    nodes, layout = net_view.network_layout(sc)
    pos = {n["id"]: (n["x"], n["y"]) for n in nodes}
    assert layout == "coordinates"
    assert pos["b"][0] - pos["a"][0] == pytest.approx(1.0)
    assert pos["b"][1] - pos["c"][1] == pytest.approx(0.5)      # north is up on the canvas


def test_lon_lat_coordinates_are_projected():
    sc = _scenario([("a", "b"), ("a", "c")], {"a": [10.0, 60.0], "b": [10.02, 60.0], "c": [10.0, 60.02]})
    nodes, layout = net_view.network_layout(sc)
    pos = {n["id"]: (n["x"], n["y"]) for n in nodes}
    assert layout == "coordinates"
    dx = pos["b"][0] - pos["a"][0]
    dy = pos["a"][1] - pos["c"][1]
    assert dx / dy == pytest.approx(np.cos(np.radians(60.0 + 0.02 / 3)), rel=1e-3)


def test_partial_coordinates_fall_back_and_large_networks_get_no_layout():
    small = _scenario([("a", "b"), ("b", "c")], {"a": [0, 0]})
    assert net_view.network_layout(small)[1] == "schematic"
    chain = [(f"n{i}", f"n{i + 1}") for i in range(net_view.MAX_SCHEMATIC_NODES)]
    nodes, layout = net_view.network_layout(_scenario(chain))
    assert layout == "none" and nodes == []


def test_station_sits_at_end_node_of_its_first_charge_link():
    links = [{"id": "l1", "from": "a", "to": "b"}, {"id": "l2", "from": "b", "to": "c"},
             {"id": "l3", "from": "a", "to": "d"}]
    table = [{"index": 1, "id": "east", "plugs": 2, "charge_link_ids": ["l1"]},
             {"index": 0, "id": "west", "plugs": 4, "charge_link_ids": ["l2", "l3"]}]
    out = net_view.station_placement(links, table)
    assert [(s["id"], s["node"], s["charge_link_ids"]) for s in out] == [
        ("west", "c", ["l2", "l3"]), ("east", "b", ["l1"])]


def test_example_station_follows_the_summary_table(baseline):
    job_dir, outcome = baseline
    table = json.loads((job_dir / "summary.json").read_text())["stations"]
    placed = outcome["result"]["network"]["stations"]
    assert [s["charge_link_ids"] for s in placed] == [row["charge_link_ids"] for row in table]
    assert placed[0]["node"] == "n4" and placed[0]["plugs"] == 10.0


def test_frame_merging_preserves_means_and_sums():
    rng = np.random.default_rng(1)
    L, T = 700, 721
    series = {"vehicles": rng.random((L, T)) * 50, "speed_kmh": rng.random((L, T)) * 60,
              "outflow_veh": rng.random((L, T)) * 5}
    merged, interval, block = net_view.merge_frames(series, 60.0)
    assert block == 2 and interval == 120.0
    assert merged["vehicles"].size <= net_view.MAX_FRAME_ELEMENTS
    counts = np.diff(np.append(np.arange(0, T, block), T))
    for key in ("vehicles", "speed_kmh"):
        mean = (merged[key] * counts).sum(axis=1) / T
        assert np.max(np.abs(mean / series[key].mean(axis=1) - 1)) < 1e-6
    total = merged["outflow_veh"].sum(axis=1)
    assert np.max(np.abs(total / series["outflow_veh"].sum(axis=1) - 1)) < 1e-6
    small, interval, block = net_view.merge_frames({k: v[:10] for k, v in series.items()}, 60.0)
    assert block == 1 and interval == 60.0 and small["vehicles"].shape == (10, T)


def test_network_frames_from_the_run(baseline):
    job_dir, outcome = baseline
    frames = outcome["result"]["network"]["frames"]
    with np.load(job_dir / "per_link.npz") as data:
        vehicles = data["vehicles"]
    assert frames["interval_s"] == 60.0 and len(frames["t_h"]) == 360
    assert np.allclose(np.array(frames["vehicles"]).T, vehicles, rtol=1e-3, atol=1e-9)
    load = np.array(frames["station_load_kw"])
    assert load.shape == (360, 1)
    assert load.max() == pytest.approx(outcome["result"]["kpis"]["peak_power_kw"], rel=1e-3)


def test_network_block_without_link_states(baseline, example):
    job_dir, _ = baseline
    summary = json.loads((job_dir / "summary.json").read_text())
    with np.load(job_dir / "per_station.npz") as data:
        arrays = {key: data[key] for key in data.files}
    cfg = yaml.safe_load(example["config_text"])
    net = net_view.network_payload(cfg, "closed_loop_demo", summary["stations"], 150.0, arrays,
                                   60.0, None)
    frames = net["frames"]
    assert all(frames[k] is None for k in net_view.LINK_SERIES)
    assert frames["interval_s"] == 60.0 and len(frames["t_h"]) == 360
    assert np.array(frames["station_load_kw"]).shape == (360, 1)
    assert {lk["id"] for lk in net["links"]} == {"l1", "l2", "l3", "l4", "l5"}
