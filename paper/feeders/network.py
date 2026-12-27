"""The 12.66-kV Baran-Wu 33-bus feeder and its backward/forward sweep power flow.

Reads ``feeders/case33bw_lines.csv`` and ``feeders/case33bw_loads.csv``: the 32
in-service radial branches and the nominal loads of the network distributed with
pandapower as ``case33bw``. The five open tie lines are not included. Loads are
constant power; bus 0 is held at 1.0 p.u.
"""
from __future__ import annotations

import csv

import numpy as np

from paper.common.paths import data_file

VN_KV = 12.66
ZBASE_OHM = VN_KV ** 2 / 1.0  # 1 MVA base


def _read(name: str) -> dict[str, np.ndarray]:
    with open(data_file("feeders", name), newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


class Feeder:
    """Radial feeder with a vectorised sweep over many load snapshots."""

    def __init__(self):
        lines, loads = _read("case33bw_lines.csv"), _read("case33bw_loads.csv")
        self.from_bus = lines["from_bus"].astype(int)
        self.to_bus = lines["to_bus"].astype(int)
        z = (lines["r_ohm"] + 1j * lines["x_ohm"]) / ZBASE_OHM
        self.p0_mw, self.q0_mvar = loads["p_mw"], loads["q_mvar"]
        self.n_bus = len(self.p0_mw)
        self.head_lines = np.flatnonzero(self.from_bus == 0)
        incoming = {bus: line for line, bus in enumerate(self.to_bus)}
        # on_path[i, k] = 1 if line k lies between the substation and bus i
        self.on_path = np.zeros((self.n_bus, len(z)))
        for bus in range(1, self.n_bus):
            j = bus
            while j != 0:
                self.on_path[bus, incoming[j]] = 1.0
                j = self.from_bus[incoming[j]]
        self.z_path = (self.on_path * z[None, :]) @ self.on_path.T

    @property
    def nominal_mva(self) -> float:
        """Magnitude of the aggregate nominal load, S0 in the paper."""
        return float(np.hypot(self.p0_mw.sum(), self.q0_mvar.sum()))

    def solve(self, p_mw, q_mvar, tol: float = 1e-12, max_iter: int = 500):
        """Power flow for loads ``[N, bus]``.

        Returns voltage magnitude ``[N, bus]`` (p.u.), head apparent power ``[N]``
        (MVA) and a converged flag ``[N]``.
        """
        s = np.asarray(p_mw) + 1j * np.asarray(q_mvar)
        v = np.ones((len(s), self.n_bus), dtype=complex)
        for _ in range(max_iter):
            current = np.conj(s / v)
            current[:, 0] = 0.0
            v_new = 1.0 - current @ self.z_path.T
            error = np.abs(v_new - v).max(axis=1)
            v = v_new
            if np.all(error < tol):
                break
        converged = error < tol
        current = np.conj(s / v)
        current[:, 0] = 0.0
        branch = current @ self.on_path
        s_head = (v[:, :1] * np.conj(branch[:, self.head_lines])).sum(axis=1)
        return np.abs(v), np.abs(s_head), converged
