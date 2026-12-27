"""Scenario input files: next to the config file, plain or gzip-compressed."""

from __future__ import annotations

import gzip
import json

import numpy as np
from conftest_helpers import two_link_road, two_link_stations

import pates

FLOWS = "time_min,path_id,flow_vehph\n0,p,600\n5,p,0\n"
SOCS = "path_id,arrival_soc\np,0.25\n"


def _write(folder, gz):
    folder.mkdir()
    cfg = two_link_road(rate=600.0, extra={
        "time_varying_arrivals": {"enabled": True, "path_id_prefix": "",
                                  "file": "flows.csv" + (".gz" if gz else "")},
        "per_path_arrival_soc": {"enabled": True, "path_id_prefix": "",
                                 "file": "soc.csv" + (".gz" if gz else "")}})
    for name, text in (("flows.csv", FLOWS), ("soc.csv", SOCS)):
        if gz:
            (folder / f"{name}.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (folder / name).write_text(text)
    (folder / "road.json").write_text(json.dumps(cfg))
    return folder / "road.json"


def test_files_next_to_the_config_plain_and_gzip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loads = []
    for gz in (False, True):
        cfg = _write(tmp_path / f"case{int(gz)}", gz)
        out = tmp_path / f"out{int(gz)}"
        pates.run_pates(cfg, two_link_stations(), out, steps=10, drain_steps=20)
        loads.append(np.load(out / "per_station.npz")["load_kw"])
    assert loads[0].sum() > 0
    assert np.array_equal(loads[0], loads[1])
