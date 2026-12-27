"""PATES closed loop: station service feeds back into road propagation.

`ClosedLoopPATESEnv._step_sparse` repeats `TrafficEnergyStateEnv._step_sparse`
with three insertions, because the station acts inside the step: between the
split of each row's outflow and the deposit of that outflow downstream.

1. Depleted mass is also recorded per path.
2. Outflow of a station path's charging link that the diversion rule selects
   (by default: below the trigger SOC) leaves the road and enters the station.
3. Charged vehicles rejoin the successor link after the routed traffic, limited
   by the link's remaining receiving supply; the rest waits in the station's
   exit buffer.
"""

from __future__ import annotations

import numpy as np

from ..state_env import TrafficEnergyStateEnv

EPS = 1e-12

# Station implementations of the proportional-service pool: NumPy reference,
# eager torch, and torch with CUDA graph capture.
STATION_ENGINES = ("fluid_pool", "fluid_pool_torch", "fluid_pool_graph")


class ClosedLoopPATESEnv(TrafficEnergyStateEnv):
    """TrafficEnergyStateEnv whose station arrivals leave the road, queue, charge and rejoin."""

    pates_armed = False
    pates_on = False
    _pates_needs_reset = False
    pates_station_engine = "fluid_pool"

    # -- setup -----------------------------------------------------------
    def arm_pates(self, station_paths, *, plugs, trigger_soc, target_soc,
               battery_kwh, plug_power_kw, efficiency, deliver_energy=True,
               enabled=True, station_engine="fluid_pool", station_device="cpu",
               station_capture_warmup=64, station_record_epochs=0,
               diversion_rule="below_trigger"):
        """`station_paths` is a list of dicts with ``path_id``, ``charge_link_id``
        and ``station_index``.

        `diversion_rule` selects which arriving SOC bins leave the road for the
        station (see ``station_service.ServiceSchedule``).

        `station_engine` picks which implementation runs the station. An
        unrecognised name is an error rather than a fall back to the CPU engine,
        so a run can never be reported as a GPU run while the GPU was never
        touched.

        Public callers use :meth:`pates.PATESEnv.arm_stations`, which selects a
        proportional pool backend and never exposes internal engine names."""
        if station_engine not in STATION_ENGINES:
            raise ValueError(
                f"station_engine must be one of {sorted(STATION_ENGINES)}, got "
                f"{station_engine!r}; there is no fall back")
        net = self.net
        paths, rows = [], []
        for r in station_paths:
            pid, lid = r["path_id"], r["charge_link_id"]
            if pid not in net.path_index:
                raise ValueError(f"station path {pid!r} is not a path of the road network")
            p = net.path_index[pid]
            if lid not in net.link_index:
                raise ValueError(f"station path {pid!r}: charge_link_id {lid!r} is not a "
                                 "link of the road network")
            row = net.row_of.get((net.link_index[lid], p))
            if row is None:
                raise ValueError(f"station path {pid!r} does not traverse its "
                                 f"charge_link_id {lid!r}")
            if net.exit_row[row]:
                raise ValueError(
                    f"station path {pid!r}: charge_link_id {lid!r} is the path's last "
                    "link, so charged vehicles would have no successor link to rejoin")
            paths.append(p)
            rows.append(row)
        if len(set(paths)) != len(paths):
            raise ValueError(
                "a path meets more than one station; the current state layout "
                "supports one selected charging event per path")
        self.pates_rows = np.asarray(rows, dtype=np.int64)
        origin = set(net.origin_links)
        for r, row in zip(station_paths, rows, strict=True):
            succ = int(net.active_i[net.next_row[row]])
            if succ in origin:
                raise ValueError(
                    f"station path {r['path_id']!r} rejoins on origin link "
                    f"{net.links[succ].id!r}; re-entry room is computed without "
                    "origin inflow, so a re-entry link must not be an origin link")

        self.pates_paths = np.asarray(paths, dtype=np.int64)
        self.pates_next_row = net.next_row[self.pates_rows]
        self.pates_link_u, self.pates_link_inv = np.unique(net.active_i[self.pates_next_row],
                                                     return_inverse=True)
        self.pates_loop_kw = dict(
            station_of_path=np.asarray([int(r["station_index"]) for r in station_paths]),
            plugs=np.asarray(plugs, dtype=float), soc_bins=self.B,
            trigger_soc=trigger_soc, target_soc=target_soc,
            battery_kwh=battery_kwh, plug_power_kw=plug_power_kw,
            efficiency=efficiency, dt_s=self.dt_h * 3600.0,
            deliver_energy=deliver_energy, soc_centers=self.soc_centers,
            diversion_rule=diversion_rule)
        self.pates_station_engine = station_engine
        if station_engine in ("fluid_pool_torch", "fluid_pool_graph"):
            self.pates_loop_kw.update(device=station_device,
                                   record_epochs=int(station_record_epochs))
        if station_engine == "fluid_pool_graph":
            # The capturable step, replayed once the warm-up epochs have run.
            self.pates_loop_kw.update(capture=True,
                                   capture_warmup=int(station_capture_warmup))
        self.pates_battery_kwh = float(battery_kwh)
        self.pates_armed = True
        self._pates_needs_reset = True
        self.pates_on = bool(enabled)
        return self

    def reset(self, *args, **kwargs):
        obs = super().reset(*args, **kwargs)
        self.depleted_by_path = np.zeros(self.net.P, dtype=float)
        self.pates_energy_injected_kwh = 0.0
        self.pates_energy_consumed_kwh = 0.0
        self.pates_energy_depleted_kwh = 0.0
        self.pates_reinjected = np.zeros(len(getattr(self, "pates_rows", ())))
        self.pates_blocked_epochs = 0
        self._pates_needs_reset = False
        if self.pates_armed:
            if self.pates_station_engine == "fluid_pool":
                from .station_pool import FluidStationPool
                self.loop = FluidStationPool(**self.pates_loop_kw)
            else:
                from .station_pool_gpu import PoolStationLoop
                self.loop = PoolStationLoop(**self.pates_loop_kw)
            if not np.allclose(self.loop.centers, self.soc_centers, atol=0, rtol=0):
                raise ValueError("station and road SOC grids disagree")
        return obs

    # -- ledgers ---------------------------------------------------------
    def _station_totals(self):
        if not (self.pates_armed and self.pates_on):
            return 0.0, 0.0
        return (self.loop.waiting_mass + self.loop.charging_mass + self.loop.exit_mass,
                self.loop.battery_energy_kwh)

    def vehicle_residual(self):
        """Injected vehicles minus those on the road, in stations, exited and depleted."""
        held, _ = self._station_totals()
        return float(self.injected_by_path.sum()
                     - (self.x.sum() + held + self.exited_total + self.depleted))

    def conservation_report(self):
        """Vehicle and energy ledgers at the current step.

        ``vehicle_demand`` counts every vehicle that reached its origin link:
        ``vehicle_injected`` (entered the road) plus ``vehicle_origin_queue``
        (still waiting at the origin). ``vehicle_residual`` is
        ``injected - on_road - in_station - exited - depleted`` and is zero up to
        rounding. ``vehicle_clipped`` is the cumulative mass removed by the
        non-negativity clip of the road state (normally exactly 0).
        """
        held_mass, held_energy = self._station_totals()
        batt = self.pates_battery_kwh if self.pates_armed else 0.0
        road_energy = float((self.x.sum(axis=(0, 1)) * self.soc_centers).sum()) * batt
        exit_energy = float(self.exited_soc_weighted) * batt
        charged = self.loop.energy_delivered_kwh if self.pates_armed and self.pates_on else 0.0
        residual = (self.pates_energy_injected_kwh + charged
                    - self.pates_energy_consumed_kwh - self.pates_energy_depleted_kwh
                    - exit_energy - road_energy - held_energy)
        scale = max(self.pates_energy_injected_kwh + charged, 1.0)
        injected = float(self.injected_by_path.sum())
        origin_queue = float(sum(self.origin_queue.values()))
        return {
            "vehicle_demand": injected + origin_queue,
            "vehicle_injected": injected,
            "vehicle_origin_queue": origin_queue,
            "vehicle_on_road": float(self.x.sum()),
            "vehicle_in_station": held_mass,
            "vehicle_exited": float(self.exited_total),
            "vehicle_depleted": float(self.depleted),
            "vehicle_clipped": float(self.clipped_mass),
            "vehicle_residual": self.vehicle_residual(),
            "energy_injected_kwh": self.pates_energy_injected_kwh,
            "energy_charged_kwh": charged,
            "energy_consumed_kwh": self.pates_energy_consumed_kwh,
            "energy_lost_to_depletion_kwh": self.pates_energy_depleted_kwh,
            "energy_exited_kwh": exit_energy,
            "energy_on_road_kwh": road_energy,
            "energy_in_station_kwh": held_energy,
            "energy_residual_kwh": residual,
            "energy_rel_residual": residual / scale,
            "blocked_epochs": self.pates_blocked_epochs,
        }

    # -- the step --------------------------------------------------------
    def _step_sparse(self):
        """Sparse traffic-energy step with the three PATES coupling insertions."""
        if self._pates_needs_reset:
            raise RuntimeError("stations were armed after the last reset(); call reset() "
                               "before step() so the station loop is built")
        self._apply_incident()
        net = self.net
        ai, ap = net.active_i, net.active_p
        x = self.x
        xr = x[ai, ap, :]
        rowmass = xr.sum(axis=1)
        X = net.seg_sum_L(rowmass)
        k, demand, supply, speed = self._fd_from_X(X)
        xi = self._xi_eval(speed)
        moving = self._moving_share(speed, X, rowmass)
        if moving is not None:                      # turn delays: time, not distance
            xi = xi * moving

        out_r, in_r = self._transfer_flows_sparse_vec(xr, demand, supply, X, rowmass)
        exit_r = self._sink_exit_sparse(xr, demand, rowmass)
        out_r = out_r + exit_r
        origin_in, new_queue = self._origin_inflow_sparse(supply, in_r)
        flows = {"k": k, "demand": demand, "supply": supply, "speed": speed, "xi": xi,
                 "in_flux_r": in_r, "out_flux_r": out_r, "exit_flux_r": exit_r,
                 "origin_in": origin_in, "new_queue": new_queue}
        self._last_flows = flows

        c = self._net_drift_courant(xi)
        obs = self._build_obs_sparse(xr, flows, X)

        dt = self.dt_h
        cm = -c[ai]
        adv = cm[:, None] * xr
        x1r = xr - adv
        x1r[:, :-1] += adv[:, 1:]
        step_depleted = float(adv[:, 0].sum())
        # --- insertion 1: depleted mass per path (observation only) ----------
        np.add.at(self.depleted_by_path, ap, adv[:, 0])
        self._pates_account_drift(adv)

        out_total_row = out_r.sum(axis=1)
        avail = x1r.sum(axis=1)
        pos = (out_total_row > 0.0) & (avail > 0.0)
        mass = np.where(pos, np.minimum(out_total_row * dt, avail), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(avail > 0.0, mass / avail, 0.0)
        share = frac[:, None] * x1r
        x1r = x1r - share
        em = net.exit_row

        # --- insertion 2: station arrivals leave the road here ----------------
        #     Mass the diversion rule selects enters the station; the rest is routed.
        loop_on = self.pates_armed and self.pates_on
        if loop_on:
            share[self.pates_rows] = self.loop.admit(self.t, share[self.pates_rows])

        exit_mass = float(mass[em].sum())
        exit_soc_mass = float((share[em] * self.soc_centers[None, :]).sum())
        exit_low_soc = float(share[em][:, self._low_mask].sum())
        pending = np.zeros_like(xr)
        tr = ~em
        np.add.at(pending, net.next_row[tr], share[tr])
        x1r = x1r + pending
        for i in net.origin_links:
            for (p, _pr) in net.origin_paths[i]:
                m_in = origin_in[i, p] * dt
                row = net.row_of[(i, p)]
                if self.per_path_soc_dist_enabled:
                    x1r[row, :] += m_in * self.arrival_dist_p[p]
                    self.pates_energy_injected_kwh += m_in * float(
                        self.arrival_dist_p[p] @ self.soc_centers) * self._pates_batt()
                else:
                    x1r[row, self.arrival_bin_p[p]] += m_in
                    self.pates_energy_injected_kwh += (
                        m_in * self.soc_centers[self.arrival_bin_p[p]] * self._pates_batt())
                self.injected_by_path[p] += m_in

        # --- insertion 3: charged mass rejoins after routed traffic ----------
        #     Whatever the link cannot receive stays in the exit buffer.
        if loop_on:
            self._pates_reinject(x1r, pending, supply, dt)

        neg = np.minimum(x1r, 0.0)
        self.clipped_mass += float(-neg.sum())
        np.maximum(x1r, 0.0, out=x1r)

        x[ai, ap, :] = x1r
        self.x = x
        self.depleted += step_depleted
        self.origin_queue = new_queue
        self.exited_total += exit_mass
        self.exited_soc_weighted += exit_soc_mass
        self.last_exit_count = exit_mass
        self.last_exit_low_soc = exit_low_soc
        below_full = net.seg_sum_L(x1r[:, :-1].sum(axis=1))
        self.last_grid_load = float((self.charge_rate * below_full).sum())
        if self._link_recorder is not None:
            self._link_recorder.add(self.t, net.seg_sum_L(x1r.sum(axis=1)),
                                    speed if moving is None else speed * moving,
                                    net.seg_sum_L(mass))
        self.t += 1
        for key, val in obs.items():
            self.history[key].append(val)
        if self._tv_enabled:
            self.history["arrival_rate_vehph"].append(self._tv_current_arrival_rate)
            self.history["profile_multiplier"].append(self._tv_current_mult)
            if self.t < self.horizon_steps:
                self._tv_apply(self.t)
        return obs

    # -- closed-loop internals -------------------------------------------
    # Optional per-link series recorder (``link_series.LinkRecorder``); read-only.
    _link_recorder = None

    def _pates_batt(self):
        return self.pates_battery_kwh if self.pates_armed else 0.0

    def _pates_account_drift(self, adv):
        """Book the battery energy used this step.

        Mass moving from bin ``b`` to ``b - 1`` uses one bin width of energy;
        mass leaving bin 0 is depleted and its remaining energy is booked as
        lost to depletion."""
        batt = self._pates_batt()
        if batt <= 0.0:
            return
        self.pates_energy_consumed_kwh += float(adv[:, 1:].sum()) * batt / self.B
        self.pates_energy_depleted_kwh += (float(adv[:, 0].sum())
                                           * self.soc_centers[0] * batt)

    def _pates_reinject(self, x1r, pending, supply, dt):
        want = self.loop.pending_exit()
        if want.sum() <= EPS:
            return
        # Room is what the link can still receive after the routed traffic has
        # been placed: charged mass merges last.
        in_by_link = self.net.seg_sum_L(pending.sum(axis=1))
        room = np.maximum(0.0, supply[self.pates_link_u] * dt - in_by_link[self.pates_link_u])
        want_by_link = np.bincount(self.pates_link_inv, weights=want,
                                   minlength=len(self.pates_link_u))
        with np.errstate(invalid="ignore", divide="ignore"):
            take = np.where(want_by_link > EPS,
                            np.minimum(1.0, room / np.maximum(want_by_link, EPS)), 0.0)
        entered = self.loop.release(want * take[self.pates_link_inv])
        np.add.at(x1r, self.pates_next_row, entered)
        self.pates_reinjected += entered.sum(axis=1)
        if self._pates_exit_is_blocked():
            self.pates_blocked_epochs += 1

    def _pates_exit_is_blocked(self):
        """Whether charged vehicles are still waiting to rejoin after this step.

        Judged against the station's empty tolerance ``1e-9 * max(1, total_in)``
        rather than an absolute threshold, so rounding residue does not count.
        """
        return self.loop.exit_mass > self.loop.empty_tolerance()
