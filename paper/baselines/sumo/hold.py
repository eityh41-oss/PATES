"""Holding vehicles off the SUMO road while they wait and charge.

A vehicle that needs charge is removed from the network, served by
:class:`~.stations.DiscreteStations` and inserted again on the edge after its
charging edge, so charging queues never block the road. Subclasses decide when
a vehicle is taken off the road.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np


class StationHold:
    """Queue, charge and re-insert the held vehicles, once per station step."""

    def __init__(self, road, stations, reentry, allow_teleports=False):
        self.road = road
        self.stations = stations
        self.reentry = reentry
        self.allow_teleports = allow_teleports
        self.intercepted = set()
        self.charged = set()
        self.reinserted = 0
        self.retired = set()                 # charged on the last edge of the route
        self.external = set()                # off the road now
        self.suffix_of = {}                  # vehicle -> route after the charging edge
        self.path_of_vehicle = {}
        self.bin_of_vehicle = {}
        self.type_of_vehicle = {}
        self.teleports = 0
        self._queued = defaultdict(deque)    # (arrival step, path, bin) -> vehicles
        self._busy = defaultdict(list)       # end step -> vehicles
        self._done = defaultdict(deque)      # (path, bin) -> vehicles
        shape = (stations.n_paths, stations.n_bins)
        self._pending = np.zeros(shape)
        self._pending_vids = []

    def hold(self, vid, soc_bin, suffix, *, remove=True):
        """Take ``vid`` off the road; it joins the queue at the next station step."""
        k = self.path_of_vehicle[vid]
        self.intercepted.add(vid)
        self.bin_of_vehicle[vid] = soc_bin
        self.suffix_of[vid] = suffix
        if remove:
            self.road.remove(vid)
        self.external.add(vid)
        self._pending_vids.append((k, soc_bin, vid))
        self._pending[k, soc_bin] += 1.0

    def check_teleports(self):
        self.teleports = self.road.teleports()
        if self.teleports and not self.allow_teleports:
            raise RuntimeError(f"SUMO teleported {self.teleports} vehicle(s); rerun with "
                               "--allow-teleports to continue past teleports")

    def before_admission(self):
        """Hook run between the end of charging and the admission of arrivals."""

    def step(self, t):
        self._finish_charging(t)
        self.before_admission()
        for k, b, vid in self._pending_vids:
            self._queued[(t, k, b)].append(vid)
        self._pending_vids = []
        arrivals, self._pending = self._pending, np.zeros_like(self._pending)
        self.stations.admit(t, arrivals)
        self._bind_admissions(t)
        self._reenter()

    def _bind_admissions(self, t):
        for t_arr, k, b, count in self.stations.admitted:
            queue = self._queued[(t_arr, k, b)]
            end = t + int(self.stations.duration_by_bin[b])
            for _ in range(count):
                vid = queue.popleft()
                self.charged.add(vid)
                self._busy[end].append(vid)

    def _finish_charging(self, t):
        for end in sorted(k for k in self._busy if k <= t):
            for vid in self._busy.pop(end):
                if not self.suffix_of[vid]:
                    self.external.discard(vid)
                    self.retired.add(vid)
                    continue
                k, b = self.path_of_vehicle[vid], self.bin_of_vehicle[vid]
                self._done[(k, b)].append(vid)
                self.reentry.add(k, b)

    def _reenter(self):
        room = np.zeros(self.stations.n_paths)
        next_edges = defaultdict(set)
        for (k, _), queue in self._done.items():
            next_edges[k].update(self.suffix_of[v][0] for v in queue)
        for k, edges in next_edges.items():
            room[k] = min((float(self.road.room(e)) for e in edges), default=0.0)
        entered = self.reentry.release(room)
        for k, b in np.argwhere(entered > 0):
            k, b = int(k), int(b)
            for _ in range(int(entered[k, b])):
                vid = self._done[(k, b)].popleft()
                self.road.insert(vid, self.suffix_of[vid],
                                 self.type_of_vehicle.get(vid, "DEFAULT_VEHTYPE"))
                self.external.discard(vid)
                self.reinserted += 1

    def ledger_closes(self):
        """Every intercepted vehicle is re-inserted, finished or still held."""
        held = self.stations.waiting + self.stations.charging + self.reentry.waiting
        return (len(self.intercepted) == self.reinserted + len(self.retired) + held
                and held == len(self.external))
