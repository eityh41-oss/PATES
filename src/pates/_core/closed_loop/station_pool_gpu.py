"""Proportional-service station pool as fixed-shape device tensors.

`FluidStationPool` (station_pool.py) is the CPU reference: a Python loop over
stations and dicts keyed by epoch. `PoolStationGPU` implements the same rule
with no host synchronisation, no data-dependent iteration count and no
allocation inside an epoch, so the whole epoch can be captured in a CUDA graph.
It serves every station with one scatter instead of a loop over stations.

The state is the waiting pool ``q [K, B]`` plus ring buffers that are one
epoch longer than the longest service: the plug-release and completion
calendars and the load calendar. Service pulse, release calendar, power
calendar and road re-entry follow the same definitions as the CPU reference.

Every tensor that carries state between epochs is updated in place, because a
CUDA graph records memory addresses, not Python names.
"""

from __future__ import annotations

import contextlib

import numpy as np

from .cuda_step import CapturedStep, graph_capture
from .station_service import ServiceSchedule

EPS = 1e-12


class PoolStationGPU:
    """Proportional-service pool, device-resident and fixed-shape."""

    def __init__(self, *, station_of_path, plugs, soc_bins, trigger_soc,
                 target_soc, battery_kwh, plug_power_kw, efficiency, dt_s,
                 deliver_energy=True, soc_centers=None, device="cpu",
                 dtype="float64", graph_safe=False, record_epochs=0,
                 diversion_rule="below_trigger"):
        import torch

        self.torch = torch
        if dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', got {dtype!r}")
        sched = ServiceSchedule(
            soc_bins=soc_bins, trigger_soc=trigger_soc, target_soc=target_soc,
            battery_kwh=battery_kwh, plug_power_kw=plug_power_kw,
            efficiency=efficiency, dt_s=dt_s, soc_centers=soc_centers,
            diversion_rule=diversion_rule)
        self.sched = sched

        self.device = torch.device(device)
        self.fdt = torch.float64 if dtype == "float64" else torch.float32

        self.K = int(np.size(station_of_path))
        self.S = int(np.asarray(plugs).size)
        self.B = int(soc_bins)
        self.deliver_energy = bool(deliver_energy)
        self.battery_kwh = sched.battery_kwh
        self.plug_power_kw = sched.plug_power_kw
        self.efficiency = sched.efficiency
        self.dt_s, self.dt_h = sched.dt_s, sched.dt_h
        self.release_bin = sched.release_bin

        sop = np.asarray(station_of_path, dtype=np.int64)
        self.station_of_path = torch.as_tensor(sop, device=self.device)
        self.plugs = self._f(np.asarray(plugs, dtype=float))
        self.centers = self._f(sched.centers)
        self.need_by_bin = self._f(sched.need_by_bin)
        self.nfull_by_bin = torch.as_tensor(sched.nfull_by_bin, device=self.device)
        self.rem_by_bin = self._f(sched.rem_by_bin)
        self.duration_by_bin = torch.as_tensor(sched.duration_by_bin,
                                               device=self.device)
        self.diverts_bin = self._f(sched.diverts_bin.astype(float))
        self.out_bin = torch.as_tensor(sched.out_bin(self.deliver_energy),
                                       device=self.device)

        self.graph_safe = bool(graph_safe)
        # Ring width: one past the longest service, the furthest any release or
        # load change is scheduled.
        self.Wr = int(sched.duration_by_bin.max()) + 1
        self.record_epochs = int(record_epochs)
        if self.record_epochs < 0:
            raise ValueError("record_epochs must be non-negative")

        def z(*s):
            return torch.zeros(*s, dtype=self.fdt, device=self.device)

        self.q = z(self.K, self.B)                 # THE POOL
        # Accrued waiting in mass x epochs, carried per cell with the pool
        # (see FluidStationPool).
        self.w = z(self.K, self.B)
        self.busy = z(self.S)
        self.plug_cal = z(self.Wr, self.S)
        self.comp_cal = z(self.Wr, self.K, self.B)
        self.exit_buf = z(self.K, self.B)

        self.load_delta = z(self.Wr, )
        self.partial_load = z(self.Wr, )
        self.current_load = z(())

        self.load_delta_station = (z(self.Wr, self.S)
                                   if self.record_epochs else None)
        self.partial_load_station = (z(self.Wr, self.S)
                                     if self.record_epochs else None)
        self.current_load_station = (z(self.S) if self.record_epochs else None)
        self.load_history_station = (z(self.record_epochs, self.S)
                                     if self.record_epochs else None)
        self.load_history_total = (z(self.record_epochs)
                                   if self.record_epochs else None)
        self.arrival_history_station = (z(self.record_epochs, self.S)
                                        if self.record_epochs else None)
        # network waiting mass sampled where the queue is decided (see
        # `_observe_queue`); the CPU pool keeps the same sample in `_queue_st`
        self.queue_history_total = (z(self.record_epochs)
                                    if self.record_epochs else None)
        self.queue_history_station = (z(self.record_epochs, self.S)
                                      if self.record_epochs else None)
        self.d_last_start_station = (
            torch.full((self.S,), -1, dtype=torch.int64, device=self.device)
            if self.record_epochs else None)

        self._power_kw: list[float] = []
        self.d_peak_power = z(())
        self.d_peak_queue = z(())
        self.d_last_service = torch.full((1,), -1, dtype=torch.int64,
                                         device=self.device)
        self.d_queue_cleared = torch.full((1,), -1, dtype=torch.int64,
                                          device=self.device)
        self.d_power = z(())
        self._neg1 = torch.full((1,), -1, dtype=torch.int64, device=self.device)
        self._z_S = z(self.S)
        self._z_1 = z(1)
        self._z_1S = z(1, self.S)
        self._z_1KB = z(1, self.K, self.B)
        self._peak_power_kw = 0.0
        self._peak_queue_veh = 0.0
        self._last_service_epoch = None
        self._queue_cleared_epoch = None

        self._ar_K = torch.arange(self.K, device=self.device)

        self.total_in = z(())
        self.total_out = z(())
        self.energy_delivered_kwh = z(())
        self.served_mass = z(())
        # Dwell in two terms: the waiting accrued in `w` and handed to the mass
        # that actually takes a plug, plus the service time. See
        # FluidStationPool for why the waiting half cannot be `sum_t Q(t)`.
        self.dwell_wait_massxsteps = z(())
        self.dwell_service_massxsteps = z(())
        self.charging_energy_kwh = z(())

        self.d_t = torch.full((1,), -1, dtype=torch.int64, device=self.device)
        self.t = 0
        self._expect = 0

    def _f(self, a):
        return self.torch.as_tensor(np.asarray(a, dtype=np.float64),
                                    device=self.device).to(self.fdt)

    # -- ring addressing ---------------------------------------------------
    def _ring(self, t, width):
        return (self.d_t % width) if self.graph_safe else int(t % width)

    @staticmethod
    def _row(buf, idx):
        return buf[idx] if isinstance(idx, int) else buf.index_select(0, idx)[0]

    @staticmethod
    def _clear_row(buf, idx, zeros):
        if isinstance(idx, int):
            buf[idx].zero_()
        else:
            buf.index_copy_(0, idx, zeros)

    @staticmethod
    def _add_row(buf, idx, value):
        if isinstance(idx, int):
            buf[idx] += value
        else:
            buf.index_add_(0, idx, value.reshape(1))

    # -- one epoch -------------------------------------------------------
    def admit(self, t, arrivals):
        passed = self._admit_head(t, arrivals)
        self._admit_tail(t)
        return passed

    def _admit_head(self, t, arrivals):
        """`t=None` means "whichever epoch the device clock is about to reach",
        which is the form a captured region needs: a Python int would bake this
        epoch's ring indices into the recording."""
        torch = self.torch
        if t is None:
            t = self._expect
        else:
            t = int(t)
            if t != self._expect:
                raise ValueError(
                    f"epoch {t} out of order; engine expects {self._expect}. The "
                    "release ring is indexed by epoch modulo its span, so a "
                    "skipped or repeated epoch would alias onto live cohorts.")
        self._expect = t + 1
        self.t = t
        self.d_t += 1
        r = self._ring(t, self.Wr)

        self.busy -= self._row(self.plug_cal, r)
        self._clear_row(self.plug_cal, r, self._z_1S)
        done = self._row(self.comp_cal, r)
        if self.graph_safe:
            served = done.sum() > 1e-9 * torch.clamp(self.total_in, min=1.0)
            self.d_last_service.copy_(
                torch.where(served, self.d_t, self.d_last_service))
        elif float(done.sum().item()) > self.empty_tolerance():
            self._last_service_epoch = t
        self.exit_buf += done
        self.charging_energy_kwh -= (done * self.centers).sum() * self.battery_kwh
        self._clear_row(self.comp_cal, r, self._z_1KB)

        arr = arrivals if torch.is_tensor(arrivals) else self._f(arrivals)
        divert = arr * self.diverts_bin
        passed = arr - divert

        self.q += divert
        self.total_in += divert.sum()
        if self.record_epochs:
            by_station = torch.zeros_like(self.busy).index_add_(
                0, self.station_of_path, divert.sum(dim=1))
            self.arrival_history_station.index_copy_(
                0, self.d_t, by_station.reshape(1, self.S))

        self._serve(t)
        return passed

    def _admit_tail(self, t):
        """The load read and the queue sample, in that order.

        `_read_load` consumes and clears this epoch's slot of the load calendar,
        so nothing may be served after it -- a cohort admitted later would book
        its grid draw `Wr` epochs into the future. PATES has no eager fallback to
        run between the two, but the ordering constraint is unchanged, and the
        split is kept so an outer graph can record the two parts separately.
        """
        self._read_load(t)
        self._observe_queue()

    def _serve(self, t):
        """THE PATES RULE, as one pass over every station at once.

            Q_s = mass waiting at s      F_s = free plugs at s
            u_s = min(Q_s, F_s)          admit_kb = q_kb * u_s / Q_s

        No loop and no data-dependent iteration count, so the serve can be
        captured in a CUDA graph.
        """
        torch = self.torch
        by_path = self.q.sum(dim=1)                             # [K]
        Q = torch.zeros_like(self.busy).index_add_(0, self.station_of_path,
                                                   by_path)     # [S]
        free = torch.clamp(self.plugs - self.busy, min=0.0)
        zero = torch.zeros_like(Q)
        # As in the CPU reference, a station with no pool or no free plug
        # serves nothing, and `u / Q` is exactly 1.0 when the plugs can take
        # the whole pool, so the pool empties to exactly zero.
        ready = (Q > EPS) & (free > EPS)
        u = torch.minimum(Q, free)
        frac = torch.where(ready, u / torch.clamp(Q, min=EPS), zero)

        fracp = frac[self.station_of_path][:, None]               # [K, 1]
        admit = self.q * fracp                                    # [K, B]
        self.q -= admit
        # The served mass takes its share of the accrued wait with it (in place).
        self.dwell_wait_massxsteps += (self.w * fracp).sum()
        self.w -= self.w * fracp
        # Occupancy is incremented from the same array the plug calendar is
        # built from, so the two stay consistent.
        self.busy += torch.zeros_like(self.busy).index_add_(
            0, self.station_of_path, admit.sum(dim=1))
        self._start_service(t, admit)

    def _start_service(self, t, admit):
        """``admit`` is ``[K, B]`` mass taking plugs now. The service pulse is
        ``nfull`` epochs at full plug power plus one drawing the remainder, with
        occupancy derived from the same split."""
        torch = self.torch
        tt = self.d_t if self.graph_safe else t
        end = (tt + self.duration_by_bin) % self.Wr               # [B]
        idx = end.unsqueeze(0).expand(self.K, self.B)             # [K, B]

        self.plug_cal.index_put_(
            (idx.reshape(-1), self.station_of_path.repeat_interleave(self.B)),
            admit.reshape(-1), accumulate=True)
        self.comp_cal.index_put_(
            (idx.reshape(-1), self._ar_K.repeat_interleave(self.B),
             self.out_bin.unsqueeze(0).expand(self.K, self.B).reshape(-1)),
            admit.reshape(-1), accumulate=True)

        self.served_mass += admit.sum()
        self.dwell_service_massxsteps += (admit * self.duration_by_bin).sum()
        self.charging_energy_kwh += ((admit * self.centers[self.out_bin]).sum()
                                     * self.battery_kwh)
        if not self.deliver_energy:
            return

        self.energy_delivered_kwh += (admit * self.need_by_bin).sum()
        by_bin = admit.sum(dim=0)                                 # [B]
        grid = by_bin * self.plug_power_kw
        self._add_row(self.load_delta, self._ring(t, self.Wr), grid.sum())
        off = (tt + self.nfull_by_bin) % self.Wr                  # [B]
        self.load_delta.index_put_((off,), -grid, accumulate=True)
        self.partial_load.index_put_(
            (off,), by_bin * self.rem_by_bin / (self.efficiency * self.dt_h),
            accumulate=True)
        if not self.record_epochs:
            return
        grid_kb = admit * self.plug_power_kw
        start_st = torch.zeros_like(self.busy).index_add_(
            0, self.station_of_path, grid_kb.sum(dim=1))
        start_slot = self._ring(t, self.Wr)
        if isinstance(start_slot, int):
            self.load_delta_station[start_slot] += start_st
        else:
            self.load_delta_station.index_add_(0, start_slot,
                                               start_st.reshape(1, self.S))
        off_kb = off.unsqueeze(0).expand(self.K, self.B)
        st_kb = self.station_of_path.unsqueeze(1).expand(self.K, self.B)
        self.load_delta_station.index_put_(
            (off_kb.reshape(-1), st_kb.reshape(-1)), -grid_kb.reshape(-1),
            accumulate=True)
        partial_kb = admit * self.rem_by_bin / (self.efficiency * self.dt_h)
        self.partial_load_station.index_put_(
            (off_kb.reshape(-1), st_kb.reshape(-1)), partial_kb.reshape(-1),
            accumulate=True)
        # Same rule as the CPU pool: a station starts service in this epoch when
        # any one of its (path, bin) cells admits more than the network-wide
        # empty tolerance 1e-9 * max(1, total_in).
        tol = 1e-9 * torch.clamp(self.total_in, min=1.0)
        cell = (admit > tol).any(dim=1).to(self.fdt)
        started = torch.zeros_like(self.busy).index_add_(
            0, self.station_of_path, cell) > 0.0
        start_epoch = (tt.expand_as(self.d_last_start_station)
                       if torch.is_tensor(tt) else
                       torch.full_like(self.d_last_start_station, int(tt)))
        self.d_last_start_station.copy_(torch.where(started, start_epoch,
                                                    self.d_last_start_station))

    def _read_load(self, t):
        torch = self.torch
        lr = self._ring(t, self.Wr)
        self.current_load += self._row(self.load_delta, lr)
        if self.record_epochs:
            self.current_load_station += self._row(self.load_delta_station, lr)
            power_station = (self.current_load_station
                             + self._row(self.partial_load_station, lr))
            self.load_history_station.index_copy_(
                0, self.d_t, power_station.reshape(1, self.S))
        if self.graph_safe:
            self.d_power.copy_(self.current_load + self._row(self.partial_load, lr))
            self.d_peak_power.copy_(torch.maximum(self.d_peak_power, self.d_power))
        else:
            self.d_power.copy_(self.current_load + self._row(self.partial_load, lr))
            power = float(self.d_power.item())
            self._power_kw.append(power)
            self._peak_power_kw = max(self._peak_power_kw, power)
        self._clear_row(self.load_delta, lr, self._z_1)
        self._clear_row(self.partial_load, lr, self._z_1)
        if self.record_epochs:
            self.load_history_total.index_copy_(0, self.d_t,
                                                self.d_power.reshape(1))
            self._clear_row(self.load_delta_station, lr, self._z_1S)
            self._clear_row(self.partial_load_station, lr, self._z_1S)

    def _observe_queue(self):
        """Sample the pool after admission.

        The waiting total is reduced from the pool each epoch rather than kept
        as a running sum, so it returns to exactly zero when the pool empties
        and ``queue_cleared_epoch`` can latch.
        """
        torch = self.torch
        waiting = self.q.sum()
        # Whatever is still pooled now waits through the coming epoch. After
        # serving, so mass admitted in its arrival epoch accrues nothing.
        self.w += self.q
        if self.record_epochs:
            self.queue_history_total.index_copy_(0, self.d_t, waiting.reshape(1))
            by_station = torch.zeros_like(self.busy).index_add_(
                0, self.station_of_path, self.q.sum(dim=1))
            self.queue_history_station.index_copy_(0, self.d_t,
                                                   by_station.reshape(1, self.S))
        if self.graph_safe:
            self.d_peak_queue.copy_(torch.maximum(self.d_peak_queue, waiting))
            tol = 1e-9 * torch.clamp(self.total_in, min=1.0)
            empty = (waiting + self.busy.sum() <= tol) & (self.total_in > EPS)
            already = self.d_queue_cleared >= 0
            self.d_queue_cleared.copy_(torch.where(
                empty,
                torch.where(already, self.d_queue_cleared, self.d_t),
                self._neg1))
        else:
            w = float(waiting.item())
            self._peak_queue_veh = max(self._peak_queue_veh, w)
            if w + float(self.busy.sum().item()) <= self.empty_tolerance():
                if (self._queue_cleared_epoch is None
                        and float(self.total_in.item()) > EPS):
                    self._queue_cleared_epoch = self.t
            else:
                self._queue_cleared_epoch = None

    # -- exit ------------------------------------------------------------
    def pending_exit(self):
        return self.exit_buf.sum(dim=1)

    def release(self, room=None):
        torch = self.torch
        if room is None:
            entered = self.exit_buf.clone()
        else:
            room_t = room if torch.is_tensor(room) else self._f(room)
            total = self.exit_buf.sum(dim=1)
            frac = torch.where(total > EPS,
                               torch.clamp(room_t / torch.clamp(total, min=EPS),
                                           max=1.0),
                               torch.zeros_like(total))
            entered = self.exit_buf * frac[:, None]
        self.exit_buf -= entered
        self.total_out += entered.sum()
        return entered

    # -- ledger ----------------------------------------------------------
    @property
    def waiting_mass(self):
        return float(self.q.sum().item())

    @property
    def charging_mass(self):
        return float(self.plug_cal.sum().item())

    @property
    def exit_mass(self):
        return float(self.exit_buf.sum().item())

    @property
    def battery_energy_kwh(self):
        waiting = float((self.q * self.centers).sum().item())
        exiting = float((self.exit_buf * self.centers).sum().item())
        return ((waiting + exiting) * self.battery_kwh
                + float(self.charging_energy_kwh.item()))

    def empty_tolerance(self):
        return 1e-9 * max(1.0, float(self.total_in.item()))

    @property
    def power_kw(self):
        return self._power_kw

    @property
    def peak_power_kw(self):
        return (float(self.d_peak_power.item()) if self.graph_safe
                else self._peak_power_kw)

    @property
    def peak_queue_veh(self):
        return (float(self.d_peak_queue.item()) if self.graph_safe
                else self._peak_queue_veh)

    @staticmethod
    def _epoch_or_none(v):
        i = int(v.item())
        return None if i < 0 else i

    @property
    def last_service_epoch(self):
        return (self._epoch_or_none(self.d_last_service) if self.graph_safe
                else self._last_service_epoch)

    @property
    def queue_cleared_epoch(self):
        return (self._epoch_or_none(self.d_queue_cleared) if self.graph_safe
                else self._queue_cleared_epoch)

    # -- CUDA graph ------------------------------------------------------
    def _capture_guard(self):
        if not self.graph_safe:
            raise RuntimeError(
                "capture needs graph_safe=True; the eager step reads diagnostics "
                "back to the host every epoch")
        if self.device.type != "cuda":
            raise RuntimeError(f"capture needs a CUDA device, got {self.device}")

    def capture_admit_head(self):
        torch = self.torch
        self._capture_guard()
        static_in = torch.zeros((self.K, self.B), dtype=self.fdt,
                                device=self.device)
        t_host, expect = self.t, self._expect
        graph = torch.cuda.CUDAGraph()
        with graph_capture(torch, graph, self.device):
            passed = self._admit_head(None, static_in)
        self.t, self._expect = t_host, expect
        return CapturedStep(self, graph, static_in, None, passed, None,
                            ticks=True)

    def capture_admit_tail(self):
        torch = self.torch
        self._capture_guard()
        graph = torch.cuda.CUDAGraph()
        with graph_capture(torch, graph, self.device):
            self._admit_tail(None)
        return CapturedStep(self, graph, None, None, None, None, ticks=False)

    def capture_release(self, with_room=True):
        torch = self.torch
        self._capture_guard()
        static_room = (torch.zeros(self.K, dtype=self.fdt, device=self.device)
                       if with_room else None)
        graph = torch.cuda.CUDAGraph()
        with graph_capture(torch, graph, self.device):
            entered = self.release(static_room)
        return CapturedStep(self, graph, None, static_room, None, entered,
                            ticks=False)

    @contextlib.contextmanager
    def recording_clock(self):
        """Hold the host shadow clock still while an OUTER graph records."""
        t_host, expect = self.t, self._expect
        try:
            yield
        finally:
            self.t, self._expect = t_host, expect

    def _tick_host_clock(self):
        self.t = self._expect
        self._expect += 1

    def report(self, horizon=None):
        horizon = self.t if horizon is None else int(horizon)
        served = float(self.served_mass.item())
        waiting, charging = self.waiting_mass, self.charging_mass
        occupied = waiting + charging + self.exit_mass
        tol = self.empty_tolerance()
        dwell = ((float(self.dwell_wait_massxsteps.item())
                  + float(self.dwell_service_massxsteps.item())) / served
                 if served > EPS else None)
        return {
            "horizon_epoch": int(horizon),
            "station_queue_rule": "proportional_service_fluid_pool",
            "total_in": float(self.total_in.item()),
            "total_out": float(self.total_out.item()),
            "waiting_mass": waiting,
            "charging_mass": charging,
            "exit_mass": self.exit_mass,
            "unserved_mass": waiting,
            "energy_delivered_kwh": float(self.energy_delivered_kwh.item()),
            "mean_dwell_steps": dwell,
            "mean_dwell_h": None if dwell is None else dwell * self.dt_h,
            "peak_power_kw": self.peak_power_kw,
            "peak_queue_veh": self.peak_queue_veh,
            "last_service_epoch": self.last_service_epoch,
            "queue_cleared_epoch": self.queue_cleared_epoch,
            "empty_tolerance": tol,
            "censored": bool(occupied > tol),
        }


class PoolStationLoop:
    """Present `PoolStationGPU` through the interface the road engines use.

    The NumPy road (``PATESEnv`` with a GPU backend) calls ``admit`` and
    ``release`` with host arrays; the GPU road engine calls the ``*_device``
    variants and keeps everything on the device.
    """

    def __init__(self, *, device="cpu", capture=False, capture_warmup=64, **kw):
        self.gpu = PoolStationGPU(device=device, graph_safe=bool(capture), **kw)
        self.centers = (np.asarray(kw.get("soc_centers"))
                        if kw.get("soc_centers") is not None
                        else self.gpu.centers.cpu().numpy())
        self.capture = bool(capture)
        self.capture_warmup = int(capture_warmup)
        self._cap_head = self._cap_tail = self._cap_release = None
        self.outer_capture = False

    def _down(self, t):
        return t.cpu().numpy()

    @property
    def captured(self):
        return self._cap_head is not None

    def _capture(self):
        torch = self.gpu.torch
        with torch.cuda.device(self.gpu.device):
            torch.cuda.synchronize()
            self._cap_head = self.gpu.capture_admit_head()
            self._cap_tail = self.gpu.capture_admit_tail()
            self._cap_release = self.gpu.capture_release(with_room=True)

    # -- device-resident variants ----------------------------------------
    def admit_head_device(self, t, arrivals):
        return self._admit_head(t, arrivals)

    def admit_finish(self):
        """Run the admission tail (load read and queue sample) on the device."""
        self._tail()

    def _tail(self):
        if self._cap_tail is None:
            self.gpu._admit_tail(self.gpu.t)
        else:
            self._cap_tail.replay()

    def pending_exit_device(self):
        return self.gpu.pending_exit()

    def release_device(self, room=None):
        if self._cap_release is not None and room is not None:
            return self._cap_release.replay(room=room)[1]
        return self.gpu.release(room)

    # -- the numpy road engine's calls ------------------------------------
    def _admit(self, t, arrivals):
        passed = self._admit_head(t, arrivals)
        self.admit_finish()
        return passed

    def _admit_head(self, t, arrivals):
        rec = self.gpu.record_epochs
        if rec and t is not None and int(t) >= rec:
            raise ValueError(
                f"epoch {int(t)} is past the station recording buffer of {rec} epochs; "
                "pass record_epochs at least equal to the number of steps")
        if (self.capture and not self.outer_capture and self._cap_head is None
                and t is not None and t >= self.capture_warmup):
            self._capture()
        if self._cap_head is None:
            return self.gpu._admit_head(t, arrivals)
        return self._cap_head.replay(arrivals)[0]

    def admit(self, t, arrivals):
        return self._down(self._admit(t, arrivals))

    def pending_exit(self):
        return self._down(self.gpu.pending_exit())

    def release(self, room=None):
        if self._cap_release is not None and room is not None:
            return self._down(self._cap_release.replay(room=room)[1])
        return self._down(self.gpu.release(room))

    def report(self, horizon):
        return dict(self.gpu.report(horizon))

    # -- per-station series (read from the recording buffers) ---------------
    def _recorded(self, buf, horizon):
        if buf is None:
            raise RuntimeError("per-station series need record_epochs > 0")
        H = int(horizon)
        if buf.shape[0] < H:
            raise ValueError(f"horizon {H} exceeds the {buf.shape[0]} recorded epochs")
        return buf[:H].detach().cpu().numpy().T.copy()

    def load_curve_by_station(self, horizon):
        return self._recorded(self.gpu.load_history_station, horizon)

    def arrivals_by_station(self, horizon):
        return self._recorded(self.gpu.arrival_history_station, horizon)

    def queue_by_station_curve(self, horizon):
        return self._recorded(self.gpu.queue_history_station, horizon)

    def last_service_epoch_by_station(self):
        if self.gpu.d_last_start_station is None:
            raise RuntimeError("per-station series need record_epochs > 0")
        return self.gpu.d_last_start_station.detach().cpu().numpy().copy()

    @property
    def plugs(self):
        return self.gpu.plugs.detach().cpu().numpy()

    @property
    def plug_power_kw(self):
        return self.gpu.plug_power_kw

    # -- ledger ----------------------------------------------------------
    @property
    def total_in(self):
        return float(self.gpu.total_in.item())

    @property
    def total_out(self):
        return float(self.gpu.total_out.item())

    @property
    def energy_delivered_kwh(self):
        return float(self.gpu.energy_delivered_kwh.item())

    @property
    def waiting_mass(self):
        return self.gpu.waiting_mass

    @property
    def charging_mass(self):
        return self.gpu.charging_mass

    @property
    def exit_mass(self):
        return self.gpu.exit_mass

    @property
    def battery_energy_kwh(self):
        return self.gpu.battery_energy_kwh

    @property
    def peak_power_kw(self):
        return self.gpu.peak_power_kw

    @property
    def peak_queue_veh(self):
        return self.gpu.peak_queue_veh

    @property
    def power_kw(self):
        return self.gpu.power_kw

    def empty_tolerance(self):
        return self.gpu.empty_tolerance()
