"""Charging stations with whole vehicles, used by every SUMO reference run.

The service rules are those of the PATES station model, applied to integer
vehicles: first come, first served by arrival step; only the oldest waiting
cohort is split when plugs run short; charged vehicles re-enter the road in
proportion, per path, to the space available. Fractions are rounded by the
largest-remainder rule, the unserved fraction being carried to the next step.
"""
from __future__ import annotations

import numpy as np


def largest_remainder_with_carry(ideal, budget, keys, carry, cap):
    """Split ``budget`` vehicles over cells with fractional shares ``ideal``.

    Ties go to the smaller key. ``carry`` (key -> owed fraction) is updated, and
    no cell receives more than ``cap``.
    """
    ideal = np.asarray(ideal, dtype=float)
    cap = np.asarray(cap, dtype=np.int64)
    budget = int(budget)
    want = np.array([ideal[i] + carry.get(k, 0.0) for i, k in enumerate(keys)])
    take = np.minimum(np.floor(np.maximum(want, 0.0)).astype(np.int64), cap)
    left = budget - int(take.sum())
    rem = want - take
    if left > 0:
        order = sorted(range(len(keys)), key=lambda i: (-rem[i], keys[i]))
        while left > 0:
            moved = False
            for i in order:
                if left and take[i] < cap[i]:
                    take[i] += 1
                    left -= 1
                    moved = True
            if not moved:
                break
    elif left < 0:
        order = sorted(range(len(keys)), key=lambda i: (rem[i], tuple(-x for x in keys[i])))
        while left < 0:
            moved = False
            for i in order:
                if left and take[i] > 0:
                    take[i] -= 1
                    left += 1
                    moved = True
            if not moved:
                break
    for i, k in enumerate(keys):
        carry[k] = want[i] - take[i]
    return take


class DiscreteStations:
    """All stations. A "path" is one charging edge; SOC is binned into ``soc_bins``."""

    def __init__(self, *, station_of_path, plugs, soc_bins, trigger_soc, target_soc,
                 battery_kwh, plug_power_kw, efficiency, dt_s):
        self.station_of_path = np.asarray(station_of_path, dtype=np.int64)
        self.n_paths = int(self.station_of_path.size)
        plugs = np.asarray(plugs, dtype=float)
        self.n_stations = max(plugs.size, int(self.station_of_path.max()) + 1)
        self.plugs = np.floor(plugs + 1e-9).astype(np.int64)
        self.n_bins = int(soc_bins)
        self.plug_power_kw = float(plug_power_kw)
        self.efficiency = float(efficiency)
        self.dt_h = float(dt_s) / 3600.0
        centers = (np.arange(self.n_bins) + 0.5) / self.n_bins
        self.diverts_bin = centers < float(trigger_soc)
        release = int(np.clip(round(float(target_soc) * self.n_bins - 0.5), 0, self.n_bins - 1))
        # Vehicles charge to the centre of the bin that holds the target SOC.
        self.need_by_bin = np.maximum(0.0, (centers[release] - centers) * float(battery_kwh))
        step_kwh = self.plug_power_kw * self.efficiency * float(dt_s) / 3600.0
        self.full_steps = np.floor(self.need_by_bin / step_kwh + 1e-9).astype(np.int64)
        self.rest_kwh = np.maximum(0.0, self.need_by_bin - self.full_steps * step_kwh)
        self.rest_kwh[self.rest_kwh <= 1e-9 * step_kwh] = 0.0
        self.duration_by_bin = np.maximum(1, self.full_steps + (self.rest_kwh > 0.0)).astype(np.int64)

        self._queues = [[] for _ in range(self.n_stations)]
        self._busy_until = [[] for _ in range(self.n_stations)]
        self.occupied = np.zeros(self.n_stations, dtype=np.int64)
        self._queue_n = np.zeros(self.n_stations, dtype=np.int64)
        self._carry = {}
        self.admitted = []                      # (arrival step, path, bin, count) of this step
        self.energy_delivered_kwh = 0.0         # battery side
        self._load = {}                         # (station, step) -> grid kW
        self._arrivals = {}                     # step -> vehicles per station
        self._queue_log = {}                    # step -> queue per station

    def admit(self, t, arrivals):
        """One step: ``arrivals [n_paths, n_bins]`` vehicle counts, then service."""
        self._release_finished(t)
        self._enqueue(t, np.asarray(arrivals, dtype=float))
        self._serve(t)
        self._queue_log[t] = self._queue_n.astype(float)

    def _release_finished(self, t):
        for s in range(self.n_stations):
            keep = [end for end in self._busy_until[s] if end > t]
            self.occupied[s] -= len(self._busy_until[s]) - len(keep)
            self._busy_until[s] = keep

    def _enqueue(self, t, arrivals):
        counts = np.rint(arrivals).astype(np.int64) * self.diverts_bin[None, :]
        by_path = counts.sum(axis=1)
        if by_path.any():
            self._arrivals[t] = np.bincount(self.station_of_path, weights=by_path.astype(float),
                                            minlength=self.n_stations)
        paths, bins = np.nonzero(counts > 0)
        if paths.size == 0:
            return
        station = self.station_of_path[paths]
        for s in np.unique(station):
            sel = station == s
            n = counts[paths[sel], bins[sel]].astype(np.int64)
            self._queues[s].append({"n": n, "path": paths[sel], "bin": bins[sel], "t": t})
            self._queue_n[s] += int(n.sum())

    def _serve(self, t):
        self.admitted = []
        for s in range(self.n_stations):
            free = int(self.plugs[s] - self.occupied[s])
            queue = self._queues[s]
            while free > 0 and queue:
                cohort = queue[0]
                if int(cohort["n"].sum()) <= free:
                    take = cohort["n"].copy()
                    queue.pop(0)
                else:
                    take = self._split(s, cohort, free)
                    cohort["n"] = cohort["n"] - take
                    if take.sum() == 0:
                        break
                n = int(take.sum())
                free -= n
                self._queue_n[s] -= n
                self.occupied[s] += n
                self._start_service(t, s, take, cohort)

    def _split(self, s, cohort, free):
        n = cohort["n"].astype(float)
        ideal = n * (float(free) / float(n.sum()))
        keys = [(int(s), int(p), int(b)) for p, b in zip(cohort["path"], cohort["bin"])]  # noqa: B905
        return largest_remainder_with_carry(ideal, free, keys, self._carry, cap=cohort["n"])

    def _start_service(self, t, s, take, cohort):
        for count, path, b in zip(take, cohort["path"], cohort["bin"]):  # noqa: B905
            count, path, b = int(count), int(path), int(b)
            if count == 0:
                continue
            self.admitted.append((int(cohort["t"]), path, b, count))
            self._busy_until[s].extend([t + int(self.duration_by_bin[b])] * count)
            self.energy_delivered_kwh += count * float(self.need_by_bin[b])
            full = int(self.full_steps[b])
            for k in range(full):
                self._load[(s, t + k)] = self._load.get((s, t + k), 0.0) + count * self.plug_power_kw
            if self.rest_kwh[b] > 0.0:
                part = count * self.rest_kwh[b] / (self.efficiency * self.dt_h)
                self._load[(s, t + full)] = self._load.get((s, t + full), 0.0) + part

    @property
    def waiting(self):
        return int(sum(int(c["n"].sum()) for q in self._queues for c in q))

    @property
    def charging(self):
        return int(self.occupied.sum())

    def series(self, n_steps):
        """``load_kw``, ``arrivals_veh``, ``queue_veh``, each ``[stations, n_steps]``."""
        load = np.zeros((self.n_stations, n_steps))
        arrivals = np.zeros_like(load)
        queue = np.zeros_like(load)
        for (s, t), kw in self._load.items():
            if t < n_steps:
                load[s, t] += kw
        for out, log in ((arrivals, self._arrivals), (queue, self._queue_log)):
            for t, values in log.items():
                if t < n_steps:
                    out[:, t] = values
        return {name: a.astype(np.float32) for name, a in
                (("load_kw", load), ("arrivals_veh", arrivals), ("queue_veh", queue))}


class Reentry:
    """Charged vehicles waiting for road space, released per path in proportion."""

    def __init__(self, n_paths, n_bins):
        self.buffer = np.zeros((int(n_paths), int(n_bins)), dtype=np.int64)
        self._carry = {}

    def add(self, path, soc_bin):
        self.buffer[path, soc_bin] += 1

    def release(self, room):
        """Vehicles ``[path, bin]`` entering now, at most ``room[path]`` per path."""
        entered = np.zeros_like(self.buffer)
        total = self.buffer.sum(axis=1)
        for k in np.nonzero(total)[0]:
            tot = int(total[k])
            budget = int(min(float(tot), max(0.0, float(room[k]))))
            if budget <= 0:
                continue
            cells = np.nonzero(self.buffer[k] > 0)[0]
            ideal = self.buffer[k, cells].astype(float) * (float(budget) / float(tot))
            keys = [(int(k), int(b)) for b in cells]
            take = largest_remainder_with_carry(ideal, budget, keys, self._carry,
                                                cap=self.buffer[k, cells])
            self.buffer[k, cells] -= take
            entered[k, cells] = take
        return entered

    @property
    def waiting(self):
        return int(self.buffer.sum())
