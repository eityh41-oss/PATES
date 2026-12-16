"""PATES station-level proportional-service fluid waiting pool.

PATES keeps `path x SOC_bin` and drops the epoch axis. What is left is the mass
waiting *now*, and free plugs go to it in proportion:

    Q_s = total waiting at station s        F_s = free plugs at s
    u_s = min(Q_s, F_s)                     u_kb = q_kb * u_s / Q_s

The pool preserves station capacity and the path/SOC composition of served
mass. Service duration, grid-power pulses, completion timing and road re-entry
share one definition through :class:`ServiceSchedule`.

This file is the CPU reference, written directly: a Python loop over
stations and dicts keyed by epoch for the calendars. The GPU pool in
`station_pool_gpu.py` is fixed-shape and device-resident; the two are written
independently so that their agreement is a meaningful check.
"""

from __future__ import annotations

import numpy as np

from .station_service import ServiceSchedule

EPS = 1e-12


class FluidStationPool:
    """Station-level proportional-service pool (CPU reference).

    The road engine calls ``admit`` and then ``release`` once per epoch.
    """

    def __init__(self, *, station_of_path, plugs, soc_bins, trigger_soc,
                 target_soc, battery_kwh, plug_power_kw, efficiency, dt_s,
                 deliver_energy=True, soc_centers=None, diversion_rule="below_trigger"):
        self.sched = ServiceSchedule(
            soc_bins=soc_bins, trigger_soc=trigger_soc, target_soc=target_soc,
            battery_kwh=battery_kwh, plug_power_kw=plug_power_kw,
            efficiency=efficiency, dt_s=dt_s, soc_centers=soc_centers,
            diversion_rule=diversion_rule)
        self.station_of_path = np.asarray(station_of_path, dtype=np.int64)
        self.plugs = np.asarray(plugs, dtype=float)
        self.K = int(self.station_of_path.size)
        self.S = int(self.plugs.size)
        self.B = int(soc_bins)
        self.deliver_energy = bool(deliver_energy)

        # Named locally because the whole file reads them; they stay the
        # schedule's values, never recomputed.
        s = self.sched
        self.centers = s.centers
        self.battery_kwh = s.battery_kwh
        self.plug_power_kw = s.plug_power_kw
        self.efficiency = s.efficiency
        self.dt_s, self.dt_h = s.dt_s, s.dt_h
        self.release_bin = s.release_bin
        self.need_by_bin = s.need_by_bin
        self.nfull_by_bin = s.nfull_by_bin
        self.rem_by_bin = s.rem_by_bin
        self.duration_by_bin = s.duration_by_bin
        self.diverts_bin = s.diverts_bin
        self._out_bin = s.out_bin(self.deliver_energy)

        # Path rows of each station, resolved once (avoids an O(S x K) scan per
        # epoch).
        self._rows_of = [np.flatnonzero(self.station_of_path == s)
                         for s in range(self.S)]

        # -- the state PATES keeps ------------------------------------------
        self.q = np.zeros((self.K, self.B))          # waiting, by path and bin
        self._occupied = np.zeros(self.S)
        self._plug_calendar: dict[int, np.ndarray] = {}   # epoch -> [S] freed
        self._completion: dict[int, np.ndarray] = {}      # epoch -> [K, B]
        self._exit = np.zeros((self.K, self.B))

        self.energy_delivered_kwh = 0.0
        self._charging_energy_kwh = 0.0
        self._t = 0
        self.total_in = 0.0
        self.total_out = 0.0
        self.peak_queue_veh = 0.0
        self.last_service_epoch = None
        self.queue_cleared_epoch = None
        # Accrued waiting (mass x epochs), carried per cell with the pool. When a
        # fraction f of a station's pool is served, the served mass takes f of
        # the accrued wait with it. This is exact because proportional service
        # takes the same share of every cell. Mean dwell divides by served mass
        # only, so mass still waiting at the end does not inflate it.
        self.w = np.zeros((self.K, self.B))
        self._dwell_wait_massxsteps = 0.0
        self._dwell_service_massxsteps = 0.0
        self._served_mass = 0.0

        self._load_delta: dict[int, float] = {}     # full-power pulse edges
        self._partial_load: dict[int, float] = {}   # final partial epoch
        self._load_delta_st: dict[int, np.ndarray] = {}
        self._partial_load_st: dict[int, np.ndarray] = {}
        self._current_load_st = np.zeros(self.S)
        self.power_kw_st: list = []
        self._last_service_st = np.full(self.S, -1, dtype=np.int64)
        self._current_load = 0.0
        self.power_kw: list[float] = []
        self.peak_power_kw = 0.0
        self._arrivals_st: dict[int, np.ndarray] = {}
        self._queue_st: dict[int, np.ndarray] = {}

    # -- ledger ----------------------------------------------------------
    @property
    def waiting_mass(self):
        return float(self.q.sum())

    @property
    def charging_mass(self):
        """Mass in service, summed from the release calendar (exact), not from
        the running occupancy counter."""
        return float(sum(float(v.sum()) for v in self._plug_calendar.values()))

    def empty_tolerance(self):
        return 1e-9 * max(1.0, self.total_in)

    @property
    def exit_mass(self):
        return float(self._exit.sum())

    @property
    def battery_energy_kwh(self):
        waiting = float((self.q * self.centers).sum())
        exiting = float((self._exit * self.centers).sum())
        return (waiting + exiting) * self.battery_kwh + self._charging_energy_kwh

    # -- one epoch -------------------------------------------------------
    def admit(self, t, arrivals):
        arrivals = np.asarray(arrivals, dtype=float)
        self._t = int(t)
        self._occupied -= self._plug_calendar.pop(t, 0.0)
        done = self._completion.pop(t, None)
        if done is not None:
            self._exit += done
            self._charging_energy_kwh -= float((done * self.centers).sum()
                                               * self.battery_kwh)
            if float(done.sum()) > self.empty_tolerance():
                self.last_service_epoch = t

        divert = arrivals * self.diverts_bin
        passed = arrivals - divert
        self.total_in += float(divert.sum())
        self._record_arrivals(self._t, divert)
        self.q += divert
        self._serve(t)

        self._current_load += self._load_delta.pop(t, 0.0)
        power = self._current_load + self._partial_load.pop(t, 0.0)
        self.power_kw.append(power)
        self._current_load_st += self._load_delta_st.pop(t, 0.0)
        self.power_kw_st.append(self._current_load_st
                                + self._partial_load_st.pop(t, np.zeros(self.S)))
        self.peak_power_kw = max(self.peak_power_kw, power)
        self._observe_queue(t)
        return passed

    def _observe_queue(self, t):
        """Sample the pool after admission (``release`` moves only the exit
        buffer) and accrue one epoch of waiting for the mass still pooled."""
        waiting = float(self.q.sum())
        # Mass admitted in the epoch it arrived accrues no waiting.
        self.w += self.q
        self._queue_st[int(t)] = np.bincount(
            self.station_of_path, weights=self.q.sum(axis=1), minlength=self.S)
        self.peak_queue_veh = max(self.peak_queue_veh, waiting)
        if waiting + float(self._occupied.sum()) <= self.empty_tolerance():
            if self.queue_cleared_epoch is None and self.total_in > EPS:
                self.queue_cleared_epoch = t
        else:
            self.queue_cleared_epoch = None

    def pending_exit(self):
        return self._exit.sum(axis=1)

    def release(self, room=None):
        entered = self._drain_exit(room)
        self.total_out += float(entered.sum())
        return entered

    # -- the PATES rule -----------------------------------------------------
    def _allocate(self):
        """Allocate each station's free plugs proportionally over its pool.

        Free plugs at a station go to the mass waiting there in proportion to
        how much of it each (path, bin) cell holds. Returns the [K, B] mass
        taking plugs now and removes it from the pool.

        Written as an explicit loop over stations; the GPU pool computes the
        same allocation with one scatter.
        """
        admit = np.zeros((self.K, self.B))
        for s, rows in enumerate(self._rows_of):
            if rows.size == 0:
                continue
            Q = float(self.q[rows].sum())
            if Q <= EPS:
                continue
            free = self.plugs[s] - self._occupied[s]
            if free <= EPS:
                continue
            u = min(Q, free)
            # `u / Q` is exactly 1.0 when the plugs can take the whole pool, so
            # the pool empties to exactly zero.
            frac = u / Q
            admit[rows] = self.q[rows] * frac
            self.q[rows] -= admit[rows]
            # The served mass takes its share of the accrued wait with it.
            self._dwell_wait_massxsteps += float(self.w[rows].sum()) * frac
            self.w[rows] -= self.w[rows] * frac
        return admit

    def _serve(self, t):
        admit = self._allocate()
        if admit.any():
            # Occupancy is incremented from the same array the plug calendar is
            # built from, so the two stay consistent.
            self._occupied += np.bincount(self.station_of_path,
                                          weights=admit.sum(axis=1),
                                          minlength=self.S)
            self._start_service(t, admit)

    def _start_service(self, t, admit):
        """``admit`` is ``[K, B]`` mass taking plugs now. The service pulse is
        ``nfull`` epochs at full plug power plus one drawing the remainder,
        with occupancy derived from the same split."""
        self._served_mass += float(admit.sum())
        self._dwell_service_massxsteps += float(
            (admit * self.duration_by_bin).sum())

        by_bin = admit.sum(axis=0)                     # [B]
        by_station_bin = np.zeros((self.S, self.B))
        np.add.at(by_station_bin, self.station_of_path, admit)

        for b in range(self.B):
            col = admit[:, b]
            if not col.any():
                continue
            end = int(t + self.duration_by_bin[b])
            cal = self._plug_calendar.setdefault(end, np.zeros(self.S))
            cal += by_station_bin[:, b]
            comp = self._completion.setdefault(end, np.zeros((self.K, self.B)))
            comp[:, self._out_bin[b]] += col

        if self.deliver_energy:
            self.energy_delivered_kwh += float((admit * self.need_by_bin).sum())
        # Energy is credited when the plug is taken, so in-service mass is
        # already carried at the SOC it will be released with.
        self._charging_energy_kwh += float(
            (admit * self.centers[self._out_bin]).sum() * self.battery_kwh)

        # Per-station service start: a station starts service in this epoch when
        # any one (path, bin) cell admits more than the empty tolerance
        # 1e-9 * max(1, total_in). The test is per cell, not on the station
        # total, so many tiny admissions do not add up to a start.
        cell = admit > self.empty_tolerance()
        if cell.any():
            started = np.bincount(self.station_of_path,
                                  weights=cell.any(axis=1).astype(float),
                                  minlength=self.S) > 0.0
            self._last_service_st[started] = np.maximum(
                self._last_service_st[started], int(t))

        if not self.deliver_energy:
            return
        grid_by_bin = by_bin * self.plug_power_kw
        grid_st_by_bin = by_station_bin * self.plug_power_kw
        part_by_bin = by_bin * self.rem_by_bin / (self.efficiency * self.dt_h)
        part_st_by_bin = (by_station_bin * self.rem_by_bin
                          / (self.efficiency * self.dt_h))
        total_grid = float(grid_by_bin.sum())
        if total_grid != 0.0:
            self._load_delta[t] = self._load_delta.get(t, 0.0) + total_grid
            self._delta_st(t)[:] += grid_st_by_bin.sum(axis=1)
        for b in range(self.B):
            if grid_by_bin[b] == 0.0 and part_by_bin[b] == 0.0:
                continue
            off = int(t + self.nfull_by_bin[b])
            self._load_delta[off] = self._load_delta.get(off, 0.0) - grid_by_bin[b]
            self._delta_st(off)[:] -= grid_st_by_bin[:, b]
            if self.rem_by_bin[b] > 0.0:
                self._partial_load[off] = (self._partial_load.get(off, 0.0)
                                           + part_by_bin[b])
                self._partial_st(off)[:] += part_st_by_bin[:, b]

    def _delta_st(self, epoch):
        d = self._load_delta_st.get(epoch)
        if d is None:
            d = self._load_delta_st[epoch] = np.zeros(self.S)
        return d

    def _partial_st(self, epoch):
        d = self._partial_load_st.get(epoch)
        if d is None:
            d = self._partial_load_st[epoch] = np.zeros(self.S)
        return d

    def _drain_exit(self, room):
        """Release charged mass; ``room`` caps each path's total and the bins
        it holds leave in proportion (``None`` releases everything)."""
        if room is None:
            entered = self._exit.copy()
        else:
            total = self._exit.sum(axis=1)
            frac = np.where(total > EPS,
                            np.minimum(1.0, np.asarray(room, dtype=float)
                                       / np.maximum(total, EPS)), 0.0)
            entered = self._exit * frac[:, None]
        self._exit -= entered
        return entered

    # -- per-station observables (read by per_station.series) -------------
    def _record_arrivals(self, t, divert):
        by_path = divert.sum(axis=1)
        if not by_path.any():
            return
        self._arrivals_st[int(t)] = np.bincount(
            self.station_of_path, weights=by_path, minlength=self.S)

    def load_curve_by_station(self, horizon):
        return self._materialise(horizon)[1]

    def _materialise(self, horizon):
        """Return total and per-station load for ``horizon`` epochs; epochs not
        yet stepped are filled from the calendars without changing state."""
        H = int(horizon)
        tot = np.zeros(H)
        per = np.zeros((self.S, H))
        n = min(H, len(self.power_kw))
        tot[:n] = np.asarray(self.power_kw[:n], dtype=float)
        if self.power_kw_st:
            per[:, :n] = np.asarray(self.power_kw_st[:n], dtype=float).T
        cur, cur_st = self._current_load, self._current_load_st.copy()
        for t in range(len(self.power_kw), H):
            cur += self._load_delta.get(t, 0.0)
            cur_st = cur_st + self._load_delta_st.get(t, 0.0)
            tot[t] = cur + self._partial_load.get(t, 0.0)
            per[:, t] = cur_st + self._partial_load_st.get(t, np.zeros(self.S))
        return tot, per

    def arrivals_by_station(self, horizon):
        H = int(horizon)
        out = np.zeros((self.S, H))
        for t, v in self._arrivals_st.items():
            if 0 <= t < H:
                out[:, t] = v
        return out

    def queue_by_station_curve(self, horizon):
        H = int(horizon)
        out = np.zeros((self.S, H))
        for t, v in self._queue_st.items():
            if 0 <= t < H:
                out[:, t] = v
        return out

    def last_service_epoch_by_station(self):
        return self._last_service_st.copy()

    def report(self, horizon):
        waiting, charging = self.waiting_mass, self.charging_mass
        occupied = waiting + charging + self.exit_mass
        tol = self.empty_tolerance()
        dwell = ((self._dwell_wait_massxsteps + self._dwell_service_massxsteps)
                 / self._served_mass if self._served_mass > EPS else None)
        return {
            "horizon_epoch": int(horizon),
            "station_queue_rule": "proportional_service_fluid_pool",
            "total_in": self.total_in,
            "total_out": self.total_out,
            "waiting_mass": waiting,
            "charging_mass": charging,
            "exit_mass": self.exit_mass,
            "unserved_mass": waiting,
            "energy_delivered_kwh": self.energy_delivered_kwh,
            "mean_dwell_steps": dwell,
            "mean_dwell_h": None if dwell is None else dwell * self.dt_h,
            "peak_power_kw": self.peak_power_kw,
            "peak_queue_veh": self.peak_queue_veh,
            "last_service_epoch": self.last_service_epoch,
            "queue_cleared_epoch": self.queue_cleared_epoch,
            "empty_tolerance": tol,
            "censored": bool(occupied > tol),
        }
