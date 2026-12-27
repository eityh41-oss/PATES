"""Files and simulator set-up shared by the two SUMO runners."""
from __future__ import annotations

import csv
import gzip
import xml.etree.ElementTree as ET
from pathlib import Path

#: Station service step of the paper's runs, in seconds.
SERVICE_DT_S = 12
#: SUMO network file of each system, under ``<data>/networks``.
NETWORK_FILE = {"I": "system1.net.xml.gz", "II": "system2.net.xml.gz"}


def _open(path, mode="rb", **kw):
    return (gzip.open if str(path).endswith(".gz") else open)(path, mode, **kw)


def read_csv(path):
    with _open(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def edge_lengths(net_path):
    """Length in metres of every normal edge of a SUMO network."""
    out = {}
    with _open(net_path) as handle:
        for _, el in ET.iterparse(handle, events=("end",)):
            if el.tag != "edge":
                continue
            if el.get("function") != "internal":
                out[el.get("id")] = float(el.find("lane").get("length"))
            el.clear()
    return out


def read_routes(path):
    """``{vehicle: (route edges, vehicle type or None)}`` of a SUMO route file."""
    out = {}
    with _open(path) as handle:
        for _, el in ET.iterparse(handle, events=("end",)):
            if el.tag != "vehicle":
                continue
            out[el.get("id")] = (tuple(el.find("route").get("edges").split()), el.get("type"))
            el.clear()
    return out


def write_sumocfg(out_dir, net, routes, *, mode, max_seconds, link_data_period=None):
    """Write the SUMO configuration; returns the command line without the binary."""
    cfg = Path(out_dir) / "run.sumocfg"
    cfg.write_text(
        f'<configuration><input><net-file value="{Path(net).resolve()}"/>'
        f'<route-files value="{Path(routes).resolve()}"/></input>'
        f'<time><begin value="0"/><end value="{max_seconds}"/></time>'
        f'<processing><mesosim value="{str(mode == "meso").lower()}"/></processing></configuration>')
    cmd = ["-c", str(cfg), "--no-step-log", "true", "--time-to-teleport", "-1"]
    if link_data_period:
        extra = Path(out_dir) / "link_data.add.xml"
        root = ET.Element("additional")
        ET.SubElement(root, "edgeData", id=f"traffic_{link_data_period}s",
                      file=str((Path(out_dir) / "link_data.xml").resolve()),
                      period=str(link_data_period), excludeEmpty="false")
        ET.ElementTree(root).write(extra, encoding="utf-8", xml_declaration=True)
        cmd += ["--additional-files", str(extra)]
    return cmd
