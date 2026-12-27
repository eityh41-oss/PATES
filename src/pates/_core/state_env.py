"""Sparse path-link-energy road model used by PATES.

The road state ``x[link, path, soc_bin]`` holds vehicle counts. SOC bins go from
index 0 (lowest battery) to index B-1 (highest); ``de = 1/B``. Without charging
the battery only drifts toward lower indices. Only the M (link, path) cells that
a path traverses are advanced, as an ``[M, B]`` array.

The class is a plain object with ``__init__(config, scenario)``, ``reset``,
``step`` and ``run``. The closed loop with stations is
``closed_loop.road_env.ClosedLoopPATESEnv``.
"""
import gzip
import math
import os
import warnings
from collections import defaultdict

import numpy as np

from pates._core.energy import EnergyModel
from pates._core.network import Network
from pates._core.state_projection import check_state_projection, make_numpy_projector


def _input_path(fpath):
    """Resolve an input file name: absolute as given, otherwise relative to this
    module's directory if such a file exists, else relative to the working directory."""
    fpath = str(fpath)
    if not os.path.isabs(fpath):
        cand = os.path.join(os.path.dirname(os.path.abspath(__file__)), fpath)
        if os.path.exists(cand):
            fpath = cand
    return fpath


def _open_text(fpath):
    """Open a UTF-8 text file, transparently decompressing a ``.gz`` name."""
    if fpath.endswith(".gz"):
        return gzip.open(fpath, "rt", encoding="utf-8", newline="")
    return open(fpath, encoding="utf-8", newline="")


class TrafficEnergyStateEnv:
    def __init__(self, config, scenario):
        self.cfg = config
        self.scenario_name = scenario
        self.scenario = config["scenarios"][scenario]

        num = config["numerics"]
        sc_num = self.scenario.get("numerics", {})   # optional per-scenario override
        self.dt_min = float(sc_num.get("dt_minutes", num["dt_minutes"]))
        self.dt_h = self.dt_min / 60.0
        # Optional CFL relief: when set, dt may exceed the shortest link
        # traversal time at the cost of a bounded advection error. Default None
        # keeps the strict check.
        _dtf = sc_num.get("dt_floor_min", num.get("dt_floor_min", None))
        self.dt_floor_min = None if _dtf is None else float(_dtf)
        self.B = int(sc_num.get("num_soc_bins", num["num_soc_bins"]))
        # Optional diagnostic projection of the on-road state (state_projection.py);
        # the default "none" leaves the model unchanged.
        self.state_projection = check_state_projection(
            sc_num.get("state_projection", num.get("state_projection", "none")))
        self.de = 1.0 / self.B
        self.energy = EnergyModel.from_config(config)
        self.net = Network.from_config(self.scenario, config["fd_default"], self.B)

        self.low_soc_threshold = float(config["observables"]["low_soc_threshold"])
        self.xi0 = float(config["energy"].get("xi0_per_h", 0.0))
        self.horizon_steps = round(float(self.scenario["horizon_minutes"]) / self.dt_min)

        # Energy-speed mode: 'dynamic' (default) evaluates the consumption rate xi
        # at the link speed; 'fixed' evaluates it at a constant reference speed
        # (`energy_speed_ref_kmh`, default 40 km/h). Only the SOC drift changes;
        # the traffic flow does not.
        self.energy_speed_mode = str(self.scenario.get("energy_speed_mode", "dynamic"))
        if self.energy_speed_mode not in ("dynamic", "fixed"):
            raise ValueError("scenario.energy_speed_mode must be 'dynamic' or 'fixed', "
                             f"got {self.energy_speed_mode!r}")
        self.energy_speed_ref_kmh = float(self.scenario.get("energy_speed_ref_kmh", 40.0))
        self._xi_fixed = (float(np.asarray(self.energy.xi(self.energy_speed_ref_kmh)))
                          if self.energy_speed_mode == "fixed" else None)
        self.incident = self.scenario.get("incident")

        # SOC bin centres (index 0 lowest). Vehicles enter at `arrival_soc` (default full).
        self.soc_centers = (np.arange(self.B) + 0.5) * self.de
        self._state_projector = make_numpy_projector(
            self.state_projection, row_link=self.net.active_i, n_links=self.net.L,
            soc_centers=self.soc_centers, de=self.de)
        self._low_mask = self.soc_centers < self.low_soc_threshold
        self.arrival_soc = float(self.scenario.get("arrival_soc", 1.0))
        # The bin that contains arrival_soc (bins are [b/B, (b+1)/B)).
        self.arrival_bin = int(np.clip(np.floor(self.arrival_soc * self.B + 1e-9), 0, self.B - 1))

        # Optional time-varying per-path departure rates read from a CSV.
        self._parse_time_varying_arrivals(self.scenario.get("time_varying_arrivals", {}))
        # Optional per-path arrival SOC (a CSV of path id -> SOC).
        self._parse_per_path_arrival_soc(self.scenario.get("per_path_arrival_soc", {}))
        # Optional per-path arrival SOC distribution (truncated normal per path, or
        # one discrete pmf for all listed paths).
        self._parse_per_path_soc_distribution(self.scenario.get("per_path_soc_distribution", {}))

        self._check_spatial_cfl()
        self.reset()

    # -- time-varying arrivals -------------------------------------------------

    def _parse_time_varying_arrivals(self, tv):
        """Resolve the optional `time_varying_arrivals` block to a [T, P] flow grid.

        CSV columns used: time_min, <path_id_column>, flow_vehph. The path id maps to
        the path id `<path_id_prefix><id>` and thence to a path index. Defaults
        (path_id_column='path_id', path_id_prefix='p') reproduce the original single-
        period behaviour unchanged. A multi-slice series can use
        path_id_column='path_id_global' with the same 'p' prefix (path id 'ps0_p12').
        Paths not present in this scenario (dropped as inactive) are skipped.
        Builds self._tv_times [T] and self._tv_flow [T, P] (veh/h, per path).
        """
        self._tv_enabled = bool(tv.get("enabled", False))
        self._tv_current_mult = 1.0
        self._tv_current_arrival_rate = float(sum(self.net.origin_arrival.values()))
        if not self._tv_enabled:
            self._tv_flow = None
            return
        pid_col = str(tv.get("path_id_column", "path_id"))
        pid_prefix = str(tv.get("path_id_prefix", "p"))
        mode = str(tv.get("mode", "path_flow"))
        if mode != "path_flow":
            raise ValueError(f"unsupported time_varying_arrivals.mode {mode!r} "
                             "(only 'path_flow' is implemented)")
        interp = str(tv.get("interpolation", "step"))
        if interp != "step":
            raise ValueError(f"unsupported time_varying_arrivals.interpolation {interp!r} "
                             "(only 'step' is implemented)")
        units = str(tv.get("units", "vehph"))
        if units != "vehph":
            raise ValueError(f"unsupported time_varying_arrivals.units {units!r} "
                             "(only 'vehph' is implemented)")
        self._tv_mode = mode

        import csv as _csv
        fpath = _input_path(tv["file"])
        rows = []
        time_set = set()
        with _open_text(fpath) as f:
            for r in _csv.DictReader(f):
                pj = self.net.path_index.get(f"{pid_prefix}{r[pid_col]}")
                if pj is None:
                    continue                       # path not active in this scenario
                t = round(float(r["time_min"]), 6)
                rows.append((t, pj, float(r["flow_vehph"])))
                time_set.add(t)
        if not time_set:
            raise ValueError(f"time_varying_arrivals file {fpath} matched no scenario paths")
        times = np.array(sorted(time_set), float)
        tidx = {t: i for i, t in enumerate(times)}
        flow = np.zeros((len(times), self.net.P), float)
        for (t, pj, fv) in rows:
            flow[tidx[t], pj] = fv
        self._tv_times = times
        self._tv_flow = flow
        # Per-origin path-index arrays, in the SAME order as origin_paths[i]
        # (so origin_split[i] aligns positionally with the configured proportions).
        self._tv_origin_pidx = {
            i: np.array([p for (p, _pr) in self.net.origin_paths[i]], dtype=int)
            for i in self.net.origin_links
        }
        # Static reference = time-mean of the total inflow rate over the grid. For a
        # mean_1-normalised single-period profile this equals sum(origin_arrival)
        # exactly (mean(m)=1); for a multi-slice series (where the static
        # origin_arrival is the SUM over all slices, ~N_slices x the average) it is the
        # genuine time-average rate, so profile_multiplier reads the slice m_k.
        self._tv_static_total = float(flow.sum(axis=1).mean())

    def _tv_apply(self, step):
        """Set arrival_scale + origin_split for `step` from the f_p(t) grid.

        Step interpolation: use the last grid time <= step*dt. Per origin link i,
        arrival_scale[i] = (sum_p f_p) / origin_arrival[i] and origin_split[i] = the
        per-path f_p vector; TrafficEnergyStateEnv normalises split, so the effective per-path rate
        becomes exactly f_p(t) (route proportions vary in time). Total f_p=0 at an
        origin -> arrival_scale[i]=0 (no injection there).
        """
        if not self._tv_enabled:
            return
        t_min = step * self.dt_min
        idx = int(np.searchsorted(self._tv_times, t_min + 1e-9, side="right") - 1)
        idx = min(max(idx, 0), len(self._tv_times) - 1)
        frow = self._tv_flow[idx]
        tot_net = 0.0
        for i in self.net.origin_links:
            pidx = self._tv_origin_pidx[i]
            vals = frow[pidx]
            tot = float(vals.sum())
            base = self.net.origin_arrival[i]
            self.arrival_scale[i] = (tot / base) if base > 0 else 0.0
            self.origin_split[i] = vals.copy()
            tot_net += tot
        self._tv_current_arrival_rate = tot_net
        self._tv_current_mult = (tot_net / self._tv_static_total
                                 if self._tv_static_total > 0 else 0.0)

    # -- per-path arrival SOC -------------------------------------------------

    def _parse_per_path_arrival_soc(self, pp):
        """Resolve an optional per-path arrival-SOC map to a per-path arrival bin array.

        Builds self.arrival_bin_p [P] (int): the SOC bin at which each path's origin
        inflow enters. Default (disabled) -> every entry equals the single global
        arrival_bin, so injection is byte-for-byte identical to the scalar-SOC model.
        When enabled, a CSV maps path ids (`<prefix><id>`, same convention as the
        time-varying flows) to an arrival SOC in [0,1]; paths absent from the CSV keep
        the global arrival_soc. Rescue paths (appended, never origin-injected) keep the
        default and are inert here.
        """
        self.per_path_arrival_soc_enabled = bool(pp.get("enabled", False))
        self.arrival_bin_p = np.full(self.net.P, self.arrival_bin, dtype=int)
        self.arrival_soc_p = np.full(self.net.P, self.arrival_soc, dtype=float)
        if not self.per_path_arrival_soc_enabled:
            return
        pid_col = str(pp.get("path_id_column", "path_id"))
        pid_prefix = str(pp.get("path_id_prefix", "p"))
        soc_col = str(pp.get("soc_column", "arrival_soc"))
        fpath = _input_path(pp["file"])
        import csv as _csv
        n_matched = 0
        with _open_text(fpath) as f:
            for r in _csv.DictReader(f):
                pj = self.net.path_index.get(f"{pid_prefix}{r[pid_col]}")
                if pj is None:
                    continue                       # path not active in this scenario
                soc = float(r[soc_col])
                self.arrival_soc_p[pj] = soc
                self.arrival_bin_p[pj] = int(np.clip(round(soc * self.B - 0.5), 0, self.B - 1))
                n_matched += 1
        if n_matched == 0:
            raise ValueError(f"per_path_arrival_soc file {fpath} matched no scenario paths")
        self._per_path_arrival_n_matched = n_matched

    def _truncnorm_pmf(self, mean, std, lower, upper):
        """Discretise a truncated normal N(mean, std^2) on [lower, upper] onto the B SOC
        bins. Returns a length-B probability vector p_b (sum 1) over bins [b*de, (b+1)*de].

        Implemented with the analytic normal CDF (math.erf, no scipy dependency): a bin's
        mass is Phi(min(edge_hi,upper)) - Phi(max(edge_lo,lower)), clipped so bins outside
        [lower, upper] get exactly 0, then renormalised. Degenerate inputs (std<=0, empty
        support, or a mean far outside [lower,upper]) fall back to a one-hot at the bin
        nearest the clamped mean -- so the result is ALWAYS a valid pmf and conserves mass.
        """
        B, de = self.B, self.de
        edges = np.arange(B + 1, dtype=float) * de            # [B+1] bin edges in SOC
        lo = max(float(lower), 0.0)
        hi = min(float(upper), 1.0)
        if std is not None and float(std) > 0.0 and hi > lo:
            e = np.clip(edges, lo, hi)                        # confine integration to [lo,hi]
            z = (e - float(mean)) / (float(std) * math.sqrt(2.0))
            cdf = 0.5 * (1.0 + np.array([math.erf(v) for v in z]))
            pmf = np.diff(cdf)                                # [B] per-bin truncated mass
            s = float(pmf.sum())
            if s > 1e-300:
                return pmf / s
        # degenerate -> one-hot at the bin holding the clamped mean
        b = int(np.clip(round(min(max(float(mean), lo), hi) * B - 0.5), 0, B - 1))
        pmf = np.zeros(B, dtype=float)
        pmf[b] = 1.0
        return pmf

    def _discrete_soc_pmf(self, pairs):
        """Discretise an EXPLICIT discrete SOC distribution onto the B SOC bins.

        `pairs` is a list of (soc_value, mass) -- each mass is placed at the bin whose
        centre is nearest its SOC value (the same rounding the degenerate one-hot in
        `_truncnorm_pmf` uses), then the vector is renormalised to sum 1. Used by
        per_path_soc_distribution when a `discrete_pmf` list is given, so the injection can
        reproduce an exact 3-point distribution such as {0.25:0.2, 0.35:0.6, 0.45:0.2}
        (a discrete SOC distribution) instead of a continuous truncated normal.
        """
        B = self.B
        pmf = np.zeros(B, dtype=float)
        for soc, mass in pairs:
            b = int(np.clip(round(float(soc) * B - 0.5), 0, B - 1))
            pmf[b] += float(mass)
        s = float(pmf.sum())
        if s <= 0.0:
            raise ValueError(f"discrete_pmf masses sum to {s} (must be > 0)")
        return pmf / s

    def _parse_per_path_soc_distribution(self, pd_block):
        """Resolve an optional per-path SOC-distribution map to a per-path pmf over bins.

        Builds self.arrival_dist_p [P, B] (each row sums to 1): the SOC-bin probability
        vector at which each path's origin inflow is injected. Default (disabled) ->
        per_path_soc_dist_enabled is False and arrival_dist_p is None, so the single-bin
        injection path (arrival_bin_p) runs unchanged -> byte-for-byte identical. When
        enabled, a CSV maps path ids (`<prefix><id>`) to (mean,std,lower,upper); each
        matched path gets the discretised truncated-normal pmf. Paths absent from the CSV
        fall back to a one-hot at their
        arrival_bin_p, so they inject exactly as before. Instead of `file`, the block may
        give per-vehicle SOC files (see `_per_path_soc_from_vehicles`).
        """
        self.per_path_soc_dist_enabled = bool(pd_block.get("enabled", False))
        self.arrival_dist_p = None
        if not self.per_path_soc_dist_enabled:
            return
        by_vehicle = [k for k in ("vehicle_soc_file", "vehicle_path_file") if k in pd_block]
        if ("file" in pd_block) == bool(by_vehicle) or len(by_vehicle) == 1:
            raise ValueError(
                "per_path_soc_distribution needs either 'file' (per-path distribution "
                "parameters) or both 'vehicle_soc_file' and 'vehicle_path_file' (per-vehicle "
                "SOC), not both and not neither")
        if by_vehicle:
            self._per_path_soc_from_vehicles(pd_block)
            return
        pid_col = str(pd_block.get("path_id_column", "path_id"))
        pid_prefix = str(pd_block.get("path_id_prefix", "p"))
        mean_col = str(pd_block.get("mean_column", "mean_soc"))
        std_col = str(pd_block.get("std_column", "std_soc"))
        lo_col = str(pd_block.get("lower_column", "lower_soc"))
        hi_col = str(pd_block.get("upper_column", "upper_soc"))
        fpath = _input_path(pd_block["file"])
        # Optional EXPLICIT discrete distribution (default None -> continuous truncated normal,
        # unchanged). When given, every matched path gets this same discrete pmf
        # (e.g. {0.25:0.2, 0.35:0.6, 0.45:0.2}); the CSV's mean/std/lower/upper
        # columns are then only kept for provenance.
        discrete_spec = pd_block.get("discrete_pmf")
        discrete_vec = self._discrete_soc_pmf(discrete_spec) if discrete_spec else None
        # default every path to a one-hot at its single-bin arrival_bin_p (default behaviour)
        dist = np.zeros((self.net.P, self.B), dtype=float)
        dist[np.arange(self.net.P), self.arrival_bin_p] = 1.0
        self.arrival_soc_dist_params = {}                    # path index -> (mean,std,lo,hi)
        import csv as _csv
        n_matched = 0
        with _open_text(fpath) as f:
            for r in _csv.DictReader(f):
                pj = self.net.path_index.get(f"{pid_prefix}{r[pid_col]}")
                if pj is None:
                    continue                                 # path not active in this scenario
                mean = float(r[mean_col])
                std = float(r[std_col])
                lower = float(r[lo_col])
                upper = float(r[hi_col])
                pmf = discrete_vec if discrete_vec is not None \
                    else self._truncnorm_pmf(mean, std, lower, upper)
                if abs(float(pmf.sum()) - 1.0) > 1e-9:
                    raise ValueError(f"per_path_soc_distribution pmf for path {pj} sums to "
                                     f"{pmf.sum()} (expected 1)")
                dist[pj] = pmf
                self.arrival_soc_dist_params[pj] = (mean, std, lower, upper)
                n_matched += 1
        if n_matched == 0:
            raise ValueError(f"per_path_soc_distribution file {fpath} matched no scenario paths")
        self.arrival_dist_p = dist
        self._per_path_soc_dist_n_matched = n_matched

    def _per_path_soc_from_vehicles(self, pd_block):
        """Per-path SOC pmf aggregated from the initial SOC of individual vehicles.

        ``vehicle_soc_file`` (CSV, optionally ``.gz``) gives each vehicle's SOC in
        columns ``vehicle_id_column`` (default ``vehicle_id``) and ``soc_column``
        (default ``initial_soc``); ``vehicle_path_file`` gives its path in columns
        ``vehicle_id_column`` and ``path_id_column`` (default ``path_id``), with the
        path id ``<path_id_prefix><id>`` (default prefix ``p``) as for the other
        per-path inputs. Each vehicle counts once in the bin whose centre is
        nearest its SOC (the rounding of ``per_path_arrival_soc``), and each path's
        counts are normalised to a pmf. Paths without vehicles keep the one-hot at
        their ``arrival_bin_p``; vehicles on paths outside the scenario are skipped.
        When all vehicles of a path share one SOC bin the pmf is that one-hot, so
        the injection equals the single-bin input for the same SOC.
        """
        if pd_block.get("discrete_pmf"):
            raise ValueError("per_path_soc_distribution.discrete_pmf cannot be combined "
                             "with vehicle_soc_file / vehicle_path_file")
        import csv as _csv
        vid_col = str(pd_block.get("vehicle_id_column", "vehicle_id"))
        soc_col = str(pd_block.get("soc_column", "initial_soc"))
        pid_col = str(pd_block.get("path_id_column", "path_id"))
        pid_prefix = str(pd_block.get("path_id_prefix", "p"))
        soc_path = _input_path(pd_block["vehicle_soc_file"])
        veh_path = _input_path(pd_block["vehicle_path_file"])
        soc_of = {}
        with _open_text(soc_path) as f:
            for r in _csv.DictReader(f):
                vid = r[vid_col]
                if vid in soc_of:
                    raise ValueError(f"vehicle {vid!r} appears twice in {soc_path}")
                soc = float(r[soc_col])
                if not math.isfinite(soc):
                    raise ValueError(f"vehicle {vid!r} in {soc_path} has SOC {soc!r}")
                soc_of[vid] = soc
        B = self.B
        counts = np.zeros((self.net.P, B), dtype=float)
        seen = set()
        n_vehicles = 0
        with _open_text(veh_path) as f:
            for r in _csv.DictReader(f):
                vid = r[vid_col]
                if vid in seen:
                    raise ValueError(f"vehicle {vid!r} appears twice in {veh_path}")
                seen.add(vid)
                pj = self.net.path_index.get(f"{pid_prefix}{r[pid_col]}")
                if pj is None:
                    continue                       # path not active in this scenario
                if vid not in soc_of:
                    raise ValueError(f"vehicle {vid!r} of {veh_path} has no SOC in {soc_path}")
                b = int(np.clip(round(soc_of[vid] * B - 0.5), 0, B - 1))
                counts[pj, b] += 1.0
                n_vehicles += 1
        if n_vehicles == 0:
            raise ValueError(f"per_path_soc_distribution vehicle file {veh_path} matched no "
                             "scenario paths")
        dist = np.zeros((self.net.P, B), dtype=float)
        dist[np.arange(self.net.P), self.arrival_bin_p] = 1.0
        total = counts.sum(axis=1)
        has = total > 0.0
        dist[has] = counts[has] / total[has, None]
        self.arrival_dist_p = dist
        self.arrival_soc_dist_params = {}
        self._per_path_soc_dist_n_matched = int(has.sum())

    # -- CFL (spatial part) ----------------------------------------------------

    def _check_spatial_cfl(self):
        min_traversal_h = float(np.min(self.net.length / self.net.vf))
        if self.dt_h > min_traversal_h + 1e-12:
            msg = (f"CFL (spatial): dt={self.dt_min:.3f} min exceeds the "
                   f"shortest link traversal time {min_traversal_h * 60:.3f} min.")
            if self.dt_floor_min is None:
                raise ValueError(msg + " (set numerics.dt_floor_min to allow this.)")
            if not getattr(self, "_dt_floor_warned", False):
                self._dt_floor_warned = True
                warnings.warn(msg + " Proceeding because numerics.dt_floor_min is set "
                              "(bounded advection error).", stacklevel=2)

    # -- lifecycle -----------------------------------------------------------
    def reset(self, initial_x=None):
        self.t = 0
        if initial_x is None:
            self.x = np.zeros((self.net.L, self.net.P, self.B))
        else:
            self.x = np.asarray(initial_x, float).copy()
        self.net.reset_capacity_factors()
        self.depleted = 0.0            # cumulative vehicles drained at e=0
        self.exited_total = 0.0        # cumulative vehicles that left via sinks
        self.exited_soc_weighted = 0.0
        self.clipped_mass = 0.0        # cumulative mass removed by non-negativity clipping
        # Per-path injected mass [P] (sum == injected total).
        self.injected_by_path = np.zeros(self.net.P, dtype=float)
        # Per-link arrival multiplier (time-varying arrivals set it each step).
        self.arrival_scale = np.ones(self.net.L)
        # Upward SOC drift per link (SOC/h). Always zero: charging happens only in
        # stations; the term is kept so the drift formula reads (charge - xi).
        self.charge_rate = np.zeros(self.net.L)
        self.last_exit_count = 0.0
        self.last_exit_low_soc = 0.0
        self.last_grid_load = 0.0
        self.origin_queue = {
            (i, p): 0.0
            for i in self.net.origin_links
            for (p, _pr) in self.net.origin_paths[i]
        }
        # Per-origin route split (proportions over that origin's paths).
        self.origin_split = {
            i: np.array([pr for (_p, pr) in self.net.origin_paths[i]], dtype=float)
            for i in self.net.origin_links
        }
        self.history = defaultdict(list)
        # Prime the time-varying arrival state for step 0 (inert when disabled).
        if self._tv_enabled:
            self._tv_apply(0)
        return self.x

    def _apply_incident(self):
        self.net.reset_capacity_factors()
        if self.incident:
            t_min = self.t * self.dt_min
            if self.incident["start_min"] <= t_min < self.incident["end_min"]:
                # Exit-junction bottleneck: caps only the outflow of a terminal link.
                self.net.set_exit_capacity_factor(self.incident["link"],
                                                  self.incident["capacity_factor"])

    # -- energy / flow computation (read-only) ------------------------------

    def _xi_eval(self, speed):
        """Energy consumption rate xi [L] (1/h) per the configured energy-speed mode.

        'dynamic' (default) uses the per-link dynamic speed v_l(t); 'fixed' evaluates
        the SAME xi(.) at a constant reference speed for every link, so the SOC drift
        does not depend on congestion while the traffic field is untouched.
        """
        if self.energy_speed_mode == "fixed":
            return np.full(self.net.L, self._xi_fixed, dtype=float)
        return np.asarray(self.energy.xi(speed), float)              # [L], 1/h

    def _net_drift_courant(self, xi):
        """Signed SOC Courant number per link: (charge_rate - xi)*dt/de.

        Positive -> net charging (drift to higher SOC); negative -> net consumption.
        Raises ValueError if the CFL bound |c| <= 1 is violated anywhere.
        """
        c = (self.charge_rate - xi) * self.dt_h / self.de
        worst = float(np.max(np.abs(c))) if c.size else 0.0
        if worst > 1.0 + 1e-9:
            i = int(np.argmax(np.abs(c)))
            raise ValueError(
                f"CFL (energy/charge advection) violated on link {self.net.links[i].id}: "
                f"c = |charge_rate - xi|*dt/de = {c[i]:.4f} (|c|={abs(c[i]):.4f}) > 1. "
                f"Reduce dt or increase de."
            )
        return c

    # -- [M,B] sparse engine ---------------------------------------------------

    def _fd_from_X(self, X):
        """Fundamental diagram from a precomputed per-link total X [L] (same math as
        per-lane triangular/trapezoidal diagram of network.py)."""
        net = self.net
        k = X / (net.length * net.lanes)
        Ceff = net.capacity * net.capacity_factor
        demand = np.minimum(net.vf * k, Ceff) * net.lanes
        supply = np.clip(np.minimum(net.w * (net.kj - k), Ceff), 0.0, None) * net.lanes
        q = np.clip(np.minimum.reduce([net.vf * k, Ceff, net.w * (net.kj - k)]), 0.0, None)
        speed = np.where(k > 1e-12, q / np.maximum(k, 1e-12), net.vf)
        speed = np.clip(speed, 0.0, net.vf)
        return k, demand, supply, speed

    def _moving_share(self, speed, X, rowmass):
        """Share of the residence time on each link spent driving [L], or ``None``.

        With turn delays, a vehicle on link a heading to b spends
        ``T = length / speed`` driving and ``delay_ab`` turning; the share is the
        vehicle-weighted mean of ``T / (T + delay_ab)`` (1 for vehicles that leave
        the network on a). It multiplies the consumption rate, so energy per
        vehicle-km does not change, and the reported link speed.
        """
        net = self.net
        if net.turn_delay_h is None:
            return None
        ent_a = net.jt_ent_a
        T = net.length[ent_a] / np.maximum(speed[ent_a], 1e-9)
        row_share = np.ones(net.M, float)
        row_share[net.jt_rows_a] = (T / (T + net.turn_delay_h))[net.jt_row_ent]
        num = net.seg_sum_L(row_share * rowmass)
        return np.where(X > 1e-12, num / np.maximum(X, 1e-12), 1.0)

    def _transfer_flows_sparse_vec(self, xr, demand, supply, X, rowmass):
        """Vectorised [M,B] junction transfer driven by the flat indices net.jt_*.

        For every junction cell (downstream link b), the demand of each upstream
        link a heading to b is ``demand[a] * X_ab / X[a]``; the cell admits
        ``min(supply[b], total demand)`` and splits it in proportion to the
        demands. Zero masses and demands contribute nothing (np.where masks,
        never NaN). ``tests/test_transfer.py`` checks it against a loop version.
        """
        net = self.net
        out_r = np.zeros_like(xr)
        in_r = np.zeros_like(xr)
        E, C = net.jt_E, net.jt_C
        if E == 0:
            return out_r, in_r
        ent_a = net.jt_ent_a
        cell = net.jt_ent_cell
        # per-entry mass on (a) heading to (b), and its share of link a's total
        X_ab = np.bincount(net.jt_row_ent, weights=rowmass[net.jt_rows_a], minlength=E)  # [E]
        Xa = X[ent_a]
        with np.errstate(divide="ignore", invalid="ignore"):
            P_ab = np.where(Xa > 0.0, X_ab / Xa, 0.0)
        if net.turn_phi is None:
            ca = demand[ent_a] * P_ab                                        # [E] >= 0
        else:
            # Turn delays scale the free-flow part of the demand, before the capacity cap.
            k_a = Xa / (net.length[ent_a] * net.lanes[ent_a])
            Ceff_a = net.capacity[ent_a] * net.capacity_factor[ent_a]
            ca = (np.minimum(net.turn_phi * net.vf[ent_a] * k_a, Ceff_a)
                  * net.lanes[ent_a] * P_ab)
        Dem = np.bincount(cell, weights=ca, minlength=C)                     # [C] per-cell demand
        f_into = np.minimum(supply[net.jt_cell_b], Dem)                     # [C] supply cap
        Dem_e = Dem[cell]
        with np.errstate(divide="ignore", invalid="ignore"):
            f_ab = np.where(Dem_e > 0.0, f_into[cell] * ca / Dem_e, 0.0)     # [E]
            scale = np.where(X_ab > 0.0, f_ab / X_ab, 0.0)                   # [E]
        shares = scale[net.jt_row_ent][:, None] * xr[net.jt_rows_a, :]       # [R, B]
        np.add.at(out_r, net.jt_rows_a, shares)
        np.add.at(in_r, net.jt_rows_b, shares)
        return out_r, in_r

    def _sink_exit_sparse(self, xr, demand, rowmass):
        net = self.net
        exit_r = np.zeros_like(xr)
        for a in net.sink_links:
            rows = net.sink_rows.get(a)
            if rows is None or rows.size == 0:
                continue
            X_exit = float(rowmass[rows].sum())
            if X_exit <= 0.0:
                continue
            exit_cap = net.exit_capacity_factor[a] * net.capacity[a] * net.lanes[a]
            f_out = min(demand[a], exit_cap)
            exit_r[rows, :] += (f_out / X_exit) * xr[rows, :]
        return exit_r

    def _origin_inflow_sparse(self, supply, in_r):
        """Origin source inflow with a per-path origin queue, writing into the [M,B] in-flux `in_r` at each
        path's arrival bin. Returns (origin_in [L,P] rate, new origin queue)."""
        net = self.net
        new_queue = dict(self.origin_queue)
        origin_in = np.zeros((net.L, net.P))
        for i in net.origin_links:
            members = net.origin_paths[i]
            arrival_i = net.origin_arrival[i] * self.arrival_scale[i]
            split = self.origin_split[i]
            split = split / split.sum() if split.sum() > 0 else split
            desired = {}
            tot_desired = 0.0
            for kk, (p, _pr) in enumerate(members):
                lam_p = arrival_i * split[kk]
                d_p = lam_p + self.origin_queue[(i, p)] / self.dt_h
                desired[p] = d_p
                tot_desired += d_p
            f_in_total = min(tot_desired, supply[i])
            for kk, (p, _pr) in enumerate(members):
                f_in_p = f_in_total * desired[p] / tot_desired if tot_desired > 0 else 0.0
                lam_p = arrival_i * split[kk]
                new_queue[(i, p)] = max(0.0, self.origin_queue[(i, p)] + (lam_p - f_in_p) * self.dt_h)
                row = net.row_of[(i, p)]
                if self.per_path_soc_dist_enabled:
                    in_r[row, :] += f_in_p * self.arrival_dist_p[p]
                else:
                    in_r[row, self.arrival_bin_p[p]] += f_in_p
                origin_in[i, p] = f_in_p
        return origin_in, new_queue

    def _build_obs_sparse(self, xr, flows, X):
        net = self.net
        link_x = X
        per_link_soc = net.seg_sum_LB(xr)                            # [L, B]
        with np.errstate(invalid="ignore", divide="ignore"):
            avg_soc_by_link = np.where(
                link_x > 0,
                (per_link_soc * self.soc_centers).sum(axis=1) / np.maximum(link_x, 1e-12), np.nan)
        xi = flows["xi"]
        queue_total = float(sum(self.origin_queue.values()))
        e_net = float((xi * link_x).sum() + self.xi0 * queue_total)
        e_per_length = xi * link_x / net.length
        k_rel = float(np.mean(flows["k"] / net.kj))
        exit_flux_r = flows["exit_flux_r"]
        exit_rate = float(exit_flux_r.sum())
        if exit_rate > 0:
            theta_out = float((exit_flux_r.sum(axis=0) * self.soc_centers).sum() / exit_rate)
        else:
            theta_out = np.nan
        exit_avg_soc_cum = (self.exited_soc_weighted / self.exited_total
                            if self.exited_total > 0 else np.nan)
        low_soc_count = float(xr[:, self._low_mask].sum())
        total_veh = float(link_x.sum())
        low_soc_frac = low_soc_count / total_veh if total_veh > 0 else 0.0
        in_by_link = net.seg_sum_L(flows["in_flux_r"].sum(axis=1))
        out_by_link = net.seg_sum_L(flows["out_flux_r"].sum(axis=1))
        return {
            "time_min": self.t * self.dt_min, "avg_soc_by_link": avg_soc_by_link,
            "e_net": e_net, "e_per_length": e_per_length, "k_rel": k_rel,
            "theta_out": theta_out, "exit_avg_soc_cum": exit_avg_soc_cum,
            "low_soc_count": low_soc_count, "low_soc_frac": low_soc_frac,
            "total_vehicles": total_veh, "depleted_total": self.depleted,
            "exited_total": self.exited_total, "demand": flows["demand"].copy(),
            "supply": flows["supply"].copy(), "inflow": in_by_link, "outflow": out_by_link,
            "density": flows["k"].copy(), "speed": flows["speed"].copy(),
        }

    def _step_sparse(self):
        """One road time step on the [M, B] rows (no stations)."""
        self._apply_incident()
        net = self.net
        ai, ap = net.active_i, net.active_p
        x = self.x
        xr = x[ai, ap, :]                                # gather active rows -> [M, B]
        rowmass = xr.sum(axis=1)                          # [M]
        X = net.seg_sum_L(rowmass)                        # [L] link totals
        k, demand, supply, speed = self._fd_from_X(X)
        xi = self._xi_eval(speed)
        moving = self._moving_share(speed, X, rowmass)
        if moving is not None:                            # turn delays: time, not distance
            xi = xi * moving

        out_r, in_r = self._transfer_flows_sparse_vec(xr, demand, supply, X, rowmass)
        exit_r = self._sink_exit_sparse(xr, demand, rowmass)
        out_r = out_r + exit_r                            # sinks add to outflow
        origin_in, new_queue = self._origin_inflow_sparse(supply, in_r)
        flows = {"k": k, "demand": demand, "supply": supply, "speed": speed, "xi": xi,
                 "in_flux_r": in_r, "out_flux_r": out_r, "exit_flux_r": exit_r,
                 "origin_in": origin_in, "new_queue": new_queue}
        self._last_flows = flows

        c = self._net_drift_courant(xi)                   # signed; no-charge => c<=0
        obs = self._build_obs_sparse(xr, flows, X)

        dt = self.dt_h
        # (a) advection toward lower SOC (consumption), vectorised over all rows.
        cm = -c[ai]                                       # per-row Courant >= 0
        adv = cm[:, None] * xr
        x1r = xr - adv
        x1r[:, :-1] += adv[:, 1:]
        # Mass that drifts below the lowest bin has an empty battery and leaves.
        step_depleted = float(adv[:, 0].sum())

        # (b) outflow: draw from the post-advection SOC composition, cap at available mass.
        out_total_row = out_r.sum(axis=1)                 # [M] per-row outflow rate
        avail = x1r.sum(axis=1)                           # [M]
        pos = (out_total_row > 0.0) & (avail > 0.0)
        mass = np.where(pos, np.minimum(out_total_row * dt, avail), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(avail > 0.0, mass / avail, 0.0)
        share = frac[:, None] * x1r                       # [M, B]
        x1r = x1r - share
        em = net.exit_row                                 # rows that exit the network here
        exit_mass = float(mass[em].sum())
        exit_soc_mass = float((share[em] * self.soc_centers[None, :]).sum())
        exit_low_soc = float(share[em][:, self._low_mask].sum())
        # (c) transfer routed inflow to downstream rows, then origin inflow.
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
                else:
                    x1r[row, self.arrival_bin_p[p]] += m_in
                self.injected_by_path[p] += m_in

        # (d) non-negativity dust clamp.
        neg = np.minimum(x1r, 0.0)
        self.clipped_mass += float(-neg.sum())
        np.maximum(x1r, 0.0, out=x1r)

        # scatter back into the [L, P, B] interface array (inactive cells stay 0).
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
        self.t += 1
        for key, val in obs.items():
            self.history[key].append(val)
        if self._tv_enabled:
            # Record the just-processed step's departure driver, then advance the
            # arrival state to the next step.
            self.history["arrival_rate_vehph"].append(self._tv_current_arrival_rate)
            self.history["profile_multiplier"].append(self._tv_current_mult)
            if self.t < self.horizon_steps:
                self._tv_apply(self.t)
        return obs

    # -- step / driver --------------------------------------------------------
    def step(self):
        """Advance one time step and return the step's observables.

        With ``numerics.state_projection`` other than ``"none"``, the on-road
        rows are projected after every other update of the step; the returned
        observables are those of the step itself.
        """
        obs = self._step_sparse()
        if self._state_projector is not None:
            ai, ap = self.net.active_i, self.net.active_p
            self.x[ai, ap, :] = self._state_projector(self.x[ai, ap, :])
        return obs

    def run(self, num_steps=None):
        n = self.horizon_steps if num_steps is None else int(num_steps)
        for _ in range(n):
            self.step()
        return self.history
