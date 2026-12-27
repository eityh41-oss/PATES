"""Station controller of the scenario runs: speed-dependent SOC, event at edge exit.

Each vehicle with a station on its path loses ``xi(v) * step`` of SOC every
road step, at its own speed. When it passes the downstream end of its charging
edge, the SOC there (on a grid of ``soc_bins``) decides whether it charges.
"""
from __future__ import annotations

import numpy as np

from .hold import StationHold


class ExitEventController(StationHold):
    """Drain SOC and intercept vehicles that leave their charging edge low."""

    def __init__(self, road, stations, reentry, *, energy, charge_edge_of_path,
                 path_of_vehicle, route_of_vehicle, soc0_of_vehicle, type_of_vehicle,
                 edge_length_m, step_s=1.0, allow_teleports=False):
        super().__init__(road, stations, reentry, allow_teleports)
        self.energy = energy
        self.path_of_vehicle = path_of_vehicle
        self.route_of_vehicle = route_of_vehicle
        self.type_of_vehicle = type_of_vehicle
        self.dt_h = step_s / 3600.0
        self.soc = {v: soc0_of_vehicle[v] for v in path_of_vehicle}
        self.decided = set()                  # vehicles past their charging edge
        self.event_index = {}                 # route index of the charging edge
        self.boundary_m = {}                  # distance to the end of that edge
        self._odometer = {}
        for vid, k in path_of_vehicle.items():
            route = route_of_vehicle[vid]
            i = route.index(charge_edge_of_path[k])
            self.event_index[vid] = i
            self.boundary_m[vid] = sum(edge_length_m[e] for e in route[: i + 1])

    def collect(self):
        """Call once per road step, before the simulator advances."""
        self.check_teleports()
        state = self.road.poll()
        running = [v for v in state if v in self.soc]
        if not running:
            return
        speed_kmh = np.array([state[v][0] for v in running], dtype=float) * 3.6
        rate = np.asarray(self.energy.xi(speed_kmh), dtype=float)
        drain = dict(zip(running, rate * self.dt_h))  # noqa: B905
        for vid in sorted(running):
            _, index, odometer = state[vid]
            self._update(vid, index, odometer, drain[vid])

    def _update(self, vid, index, odometer, drain):
        crossed = vid not in self.decided and index > self.event_index[vid]
        share = 1.0                           # part of this step driven before the boundary
        if crossed:
            previous = self._odometer.get(vid)
            if previous is not None and odometer > previous:
                share = min(1.0, max(0.0, (self.boundary_m[vid] - previous)
                                     / (odometer - previous)))
        self.soc[vid] -= drain * share
        self._odometer[vid] = odometer
        if crossed and not self._decide(vid) and share < 1.0:
            self.soc[vid] -= drain * (1.0 - share)

    def _decide(self, vid, *, at_arrival=False):
        """Apply the charging rule; True if the vehicle is taken off the road."""
        self.decided.add(vid)
        n = self.stations.n_bins
        soc_bin = int(np.clip(int(np.floor(self.soc[vid] * n)), 0, n - 1))
        if not self.stations.diverts_bin[soc_bin]:
            return False
        route = self.route_of_vehicle[vid]
        suffix = () if at_arrival else route[self.event_index[vid] + 1:]
        self.hold(vid, soc_bin, suffix, remove=not at_arrival)
        return True

    def on_arrived(self, vids):
        """Vehicles that ended their trip before their exit event was seen."""
        for vid in vids:
            if vid in self.path_of_vehicle and vid not in self.decided:
                self._decide(vid, at_arrival=True)
