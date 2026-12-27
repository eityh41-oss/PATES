"""Device-resident sparse traffic-energy engine used by the GPU backends.

Advances S scenarios at once in one ``[S, M, B]`` torch tensor, reusing the CPU
``Network``'s static sparse-support arrays as index tensors. Every operation of
the CPU sparse step (``state_env._step_sparse`` and
``_transfer_flows_sparse_vec``) maps to a batched torch operation
(``np.bincount``/``reduceat`` become ``index_add_``). In float64 the result
agrees with the CPU sparse engine to about 1e-9 relative or better.

Supported: static or time-varying arrivals, an optional exit-capacity incident
(eager stepping only; CUDA-graph capture refuses it), per-path initial SOC
distributions, and the ``polynomial`` energy model with dynamic or fixed speed.
The optional on-road state projection (``numerics.state_projection``, see
``state_projection.py``) runs at the end of each step, eagerly and inside a
captured graph. Anything else is refused at construction with ``ValueError``.
The closed-loop
station is attached with :meth:`SparseGPUExecutor.attach_pates` (one scenario).
Torch is imported lazily; importing this module does not require it.
"""
import contextlib

import numpy as np

from .closed_loop.cuda_step import graph_capture
from .state_projection import make_torch_projector


def _active_sink_indices(sink_links, rows_by_sink):
    """Dense sink destinations, even when declared sinks have no active paths."""
    rows, owners, links = [], [], []
    for link in sink_links:
        active = rows_by_sink.get(link)
        if active is None or len(active) == 0:
            continue
        owners.append(np.full(len(active), len(links), dtype=np.intp))
        rows.append(np.asarray(active, dtype=np.intp))
        links.append(link)
    return (np.concatenate(rows) if rows else np.zeros(0, dtype=np.intp),
            np.concatenate(owners) if owners else np.zeros(0, dtype=np.intp),
            np.asarray(links, dtype=np.intp))


def _require_torch():
    """Import torch or raise a clear error (PATES GPU execution runs only where torch+CUDA exist)."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "the PATES GPU executor requires torch (CUDA-enabled environment); it is not "
            f"available here ({exc}). Use backend='cpu' (pates-run --backend cpu) instead."
        ) from exc
    return torch


def _is_env(obj):
    return hasattr(obj, "net") and hasattr(obj, "arrival_scale") and hasattr(obj, "x")


def _check_env_supported(e, s):
    """Raise ``ValueError`` if scenario ``e`` uses a feature this engine does not run.

    Time-varying arrivals, per-path SOC distributions and
    ``energy_speed_mode='fixed'`` are supported and not refused here."""
    reasons = []
    # A road env with stations armed must not be advanced as a plain road: the
    # station coupling is attached separately with `attach_pates`, which takes
    # the armed env as the station side.
    if getattr(e, "pates_armed", False):
        reasons.append("pates_closed_loop station loop (armed)"
                       if getattr(e, "pates_on", False) else
                       "pates_closed_loop (armed but disabled; depleted_by_path unsupported)")
    esm = str(getattr(e, "energy_speed_mode", "dynamic"))
    if esm not in ("dynamic", "fixed"):
        reasons.append(f"energy_speed_mode={esm!r}")
    em = getattr(e, "energy", None)
    if em is not None and getattr(em, "model", "polynomial") != "polynomial":
        reasons.append(f"energy.model={em.model!r} (only 'polynomial' is supported)")
    if reasons:
        raise ValueError(
            f"scenario {s}: the GPU engine does not support {reasons}. Supported: static or "
            "time-varying arrivals, an optional exit-capacity incident and dynamic- or "
            "fixed-speed polynomial energy. Use backend='cpu' otherwise.")


class SparseGPUExecutor:
    """Advance sparse scenario states in one ``[S, M, B]`` torch tensor."""

    def __init__(self, net, scenarios, *, dtype="float64", device="cuda",
                 track_soc_hist=False, fcs_observer=None):
        torch = _require_torch()
        self._torch = torch
        if dtype not in ("float64", "float32"):
            raise ValueError(f"dtype must be 'float64' or 'float32', got {dtype!r}")
        for s, sc in enumerate(scenarios):
            if not _is_env(sc):
                raise TypeError(f"scenario {s} must be a TrafficEnergyStateEnv")
            _check_env_supported(sc, s)
        self.net = net
        self.scenarios = list(scenarios)
        self.S = len(scenarios)
        self.M = int(net.M)
        self.B = int(net.B)
        self.L = int(net.L)
        self.dtype = dtype
        self._fdt = torch.float64 if dtype == "float64" else torch.float32
        self.device = torch.device(device)
        self.track_soc_hist = bool(track_soc_hist)
        self.link_observer_enabled = False
        self._configure_fcs_observer(fcs_observer)
        self.t = 0
        self._built = False
        self.graph = None
        # One projection for the whole [S, M, B] batch; built in reset().
        projections = sorted({sc.state_projection for sc in self.scenarios})
        if len(projections) > 1:
            raise ValueError(
                f"scenarios disagree on numerics.state_projection {projections}; one "
                "batch applies one projection, so run them in separate batches")
        self.state_projection = projections[0] if projections else "none"
        self._state_projector = None

    def enable_link_observer(self, num_steps, bin_steps):
        """Accumulate per-link road series into fixed device bins (observation only).

        Must be called before graph capture so the buffers keep their addresses.
        Interval ``j`` covers steps ``j*bin_steps .. (j+1)*bin_steps - 1``; the
        last interval may be shorter. Per step it adds the link vehicle total at
        the end of the step, the fundamental-diagram speed of the step and the
        vehicles that left the link. The end-of-step total of step ``t`` is the
        start-of-step total of step ``t+1``, so it is added one bin-step late:
        bin 0 of ``link_veh_bins`` receives the initial state and is dropped,
        and :meth:`link_series_sums` adds the final state.
        """
        if self.graph is not None:
            raise RuntimeError("enable_link_observer must precede graph capture")
        n = int(num_steps)
        b = int(bin_steps)
        if n <= 0 or b <= 0:
            raise ValueError("num_steps and bin_steps must be positive")
        T = -(-n // b)

        def z(bins):
            return self._torch.zeros(self.S, bins, self.L, dtype=self._fdt, device=self.device)

        self.link_observer_enabled = True
        self.link_observer_steps = n
        self.link_observer_bin_steps = b
        self.link_veh_bins = z(T + 1)
        self.link_speed_bins = z(T)
        self.link_left_bins = z(T)
        return self

    def _link_observer_add(self, buf, value, graph_mode, shift=0):
        b = self.link_observer_bin_steps
        idx = ((self.step_dev + shift) // b) if graph_mode else (self.t + shift) // b
        if isinstance(idx, int):
            buf[:, idx, :] += value
        else:
            buf.index_add_(1, idx, value.unsqueeze(1))

    def link_series_sums(self):
        """Return ``[L, T]`` numpy sums (vehicles, speed, outflow) for scenario 0."""
        if not self.link_observer_enabled:
            raise RuntimeError("enable_link_observer was not called")
        if int(self.t) != self.link_observer_steps:
            raise RuntimeError(f"link observer covers {self.link_observer_steps} steps, "
                               f"the engine ran {self.t}")
        veh = self.link_veh_bins[:, 1:, :].clone()
        final = self._torch.zeros(self.S, self.L, dtype=self._fdt, device=self.device)
        final.index_add_(1, self.row_link, self.state.sum(-1))
        veh[:, -1, :] += final
        return tuple(a[0].T.detach().cpu().numpy()
                     for a in (veh, self.link_speed_bins, self.link_left_bins))

    def _configure_fcs_observer(self, spec):
        """Validate an optional, read-only first-FCS crossing observer.

        ``event_rows[k]`` is the sparse row whose routed outflow marks a path's first
        FCS arrival and ``event_station[k]`` is its zero-based station index.  The
        observer changes no propagated state: it only aggregates the already-computed
        SOC-resolved ``share`` tensor into a fixed GPU buffer.  Epoch zero is kept empty;
        flow routed during step ``t`` is stored at epoch ``t + 1``. The optional key
        ``num_steps`` sizes the history (default: the scenario horizon); include any
        drain steps in it.
        """
        self.fcs_observer_enabled = spec is not None
        self._fcs_event_rows_np = np.empty(0, dtype=np.int64)
        self._fcs_event_station_np = np.empty(0, dtype=np.int64)
        self.n_fcs_stations = 0
        if spec is None:
            return
        if not isinstance(spec, dict):
            raise TypeError("fcs_observer must be None or a dict")
        missing = {"event_rows", "event_station", "num_stations"} - set(spec)
        if missing:
            raise ValueError(f"fcs_observer missing required key(s): {sorted(missing)}")
        rows = np.asarray(spec["event_rows"], dtype=np.int64)
        stations = np.asarray(spec["event_station"], dtype=np.int64)
        nst = int(spec["num_stations"])
        if rows.ndim != 1 or stations.ndim != 1 or rows.shape != stations.shape:
            raise ValueError("fcs_observer event_rows/event_station must be equal-length 1-D arrays")
        if nst <= 0:
            raise ValueError("fcs_observer num_stations must be positive")
        if rows.size == 0:
            raise ValueError("fcs_observer requires at least one observed event row")
        if bool(((rows < 0) | (rows >= self.M)).any()):
            raise ValueError(f"fcs_observer event_rows must lie in [0, {self.M})")
        if bool(((stations < 0) | (stations >= nst)).any()):
            raise ValueError(f"fcs_observer event_station must lie in [0, {nst})")
        self._fcs_event_rows_np = rows
        self._fcs_event_station_np = stations
        self.n_fcs_stations = nst
        steps = spec.get("num_steps")
        if steps is not None and int(steps) <= 0:
            raise ValueError("fcs_observer num_steps must be positive")
        self._fcs_num_steps = None if steps is None else int(steps)

    # -- static topology (shared across S) -----------------------------------
    def _long(self, a):
        return self._torch.as_tensor(np.asarray(a, dtype=np.int64), device=self.device)

    def _flt(self, a):
        return self._torch.as_tensor(np.asarray(a, dtype=np.float64), device=self.device).to(self._fdt)

    def _build_static(self):
        torch, net = self._torch, self.net
        # per-active-row link id (active_lp is link-major, so this is net.active_i)
        self.row_link = self._long(net.active_i)                        # [M]
        self.row_path = self._long(net.active_p)                        # [M]
        self._pates = None                 # set by attach_pates(); see _step_impl
        # junction-transfer flat indices
        self.jt_ent_a = self._long(net.jt_ent_a)
        self.jt_ent_cell = self._long(net.jt_ent_cell)
        self.jt_cell_b = self._long(net.jt_cell_b)
        self.jt_rows_a = self._long(net.jt_rows_a)
        self.jt_rows_b = self._long(net.jt_rows_b)
        self.jt_row_ent = self._long(net.jt_row_ent)
        self.jt_E = int(net.jt_E)
        self.jt_C = int(net.jt_C)
        # outflow routing
        self.next_row = self._long(net.next_row)                        # [M] (-1 at exits)
        self.exit_row = torch.as_tensor(np.asarray(net.exit_row, bool), device=self.device)  # [M]
        self.tr_rows = torch.nonzero(~self.exit_row, as_tuple=False).flatten()  # non-exit rows
        # Precompute both integer row sets before capture. Boolean indexing inside a
        # CUDA graph lowers to a dynamic nonzero() and is therefore not capturable.
        self.exit_rows = torch.nonzero(self.exit_row, as_tuple=False).flatten()
        self.next_row_tr = self.next_row[self.tr_rows]
        # sink exit: flatten sink rows across sink links
        sink_rows, sink_of, sink_link = _active_sink_indices(net.sink_links, net.sink_rows)
        self.n_sink = len(sink_link)
        self.sink_rows_flat = self._long(sink_rows)
        self.sink_of_row = self._long(sink_of)
        self.sink_link_id = self._long(sink_link)
        # FD params [L]
        self.length = self._flt(net.length)
        self.lanes = self._flt(net.lanes)
        self.vf = self._flt(net.vf)
        self.capacity = self._flt(net.capacity)
        self.kj = self._flt(net.kj)
        self.w = self._flt(net.w)
        # FD demand/supply cap factor (net.capacity_factor; incidents only touch the SEPARATE
        # exit_capacity_factor, so this static base stays 1 in the no-charge regime).
        self.capacity_factor_base = self._flt(net.capacity_factor)      # [L]
        # Turn delays per transfer entry [E]; None keeps the step without them.
        has_delay = net.turn_phi is not None
        self.turn_phi = self._flt(net.turn_phi) if has_delay else None
        self.turn_delay_h = self._flt(net.turn_delay_h) if has_delay else None
        # energy (polynomial) + SOC grid params (shared; taken from the first env at reset)
        self._built = True

    @staticmethod
    def _check_batch_consistent(envs):
        """Refuse a batch whose scenarios disagree on any config the engine takes from envs[0] and
        applies to the WHOLE [S,M,B] tensor: the SOC grid (de/soc_centers), time step (dt), horizon,
        boundary mode, the energy law (L_max / omega / v_floor) and the road network, including
        the base origin arrival rates and path splits. Per-scenario arrival scale, tv grid,
        incident, arrival SOC and fixed-speed reference DO vary and are handled per row -- but a
        differing dt/de/energy-law/network would silently advance that scenario with scenario 0's
        constants (e.g. an L_max range sweep), so it must fail loudly, not run wrong."""
        e0 = envs[0]

        def _net(e):
            n = e.net
            return ([lk.id for lk in n.links], [list(q) for q in n._path_seq],
                    [n.length, n.lanes, n.vf, n.capacity, n.kc, n.kj, n.w],
                    sorted(n.origin_arrival.items()), sorted(n.origin_paths.items()),
                    None if n.turn_delay_h is None else n.turn_delay_h.tolist())
        net0 = _net(e0)

        def _same_net(a, b):
            return (a[0] == b[0] and a[1] == b[1] and a[3] == b[3] and a[4] == b[4]
                    and a[5] == b[5]
                    and all(np.array_equal(x, y) for x, y in zip(a[2], b[2], strict=True)))

        def _key(e):
            em = e.energy
            return (float(e.dt_h), float(e.dt_min), float(e.de), int(e.horizon_steps),
                    em.model, float(em.L_max_km), float(em.v_floor_kmh))
        names = ("dt_h", "dt_min", "de", "horizon_steps",
                 "energy.model", "energy.L_max_km", "energy.v_floor_kmh")
        k0 = _key(e0)
        soc0 = np.asarray(e0.soc_centers)
        om0 = np.asarray(e0.energy.omega)
        for s, e in enumerate(envs[1:], start=1):
            diffs = [nm for nm, a, b in zip(names, _key(e), k0, strict=True) if a != b]
            if not np.array_equal(np.asarray(e.soc_centers), soc0):
                diffs.append("soc_centers")
            if not np.array_equal(np.asarray(e.energy.omega), om0):
                diffs.append("energy.omega")
            if e.net is not e0.net and not _same_net(_net(e), net0):
                diffs.append("network (links, paths, base arrivals, path splits or turn delays)")
            if diffs:
                raise ValueError(
                    f"scenario {s} disagrees with scenario 0 on batch-shared config {diffs}; the "
                    "PATES GPU executor advances every scenario with scenario 0's numerics/energy/"
                    "boundary constants. Split into one batch per distinct config.")

    # -- per-scenario dynamic config (from ref envs) -------------------------
    def _clone_from_envs(self):
        """Extract initial state + arrival config from the scenario items (built TrafficEnergyStateEnv refs).
        Requires every scenario item to be a TrafficEnergyStateEnv (the equivalence-test path)."""
        torch, net = self._torch, self.net
        envs = self.scenarios
        self._check_batch_consistent(envs)
        e0 = envs[0]
        # shared scalars / grids (same cfg across the batch)
        self.dt_h = float(e0.dt_h)
        self.dt_min = float(e0.dt_min)
        self.de = float(e0.de)
        self.soc_centers = self._flt(e0.soc_centers)                   # [B]
        self.charge_rate_L = self._flt(np.asarray(e0.charge_rate))     # [L] (0 in no-charge)
        em = e0.energy
        self.en_omega = self._flt(np.asarray(em.omega))                # [deg+1] high->low
        self.en_Lmax = float(em.L_max_km)
        self.en_vfloor = float(em.v_floor_kmh)
        self.en_model = em.model
        if self.en_model != "polynomial":
            raise NotImplementedError(
                f"the GPU engine supports energy.model='polynomial' only (got {self.en_model!r})")
        self.horizon_steps = int(e0.horizon_steps)
        if self.fcs_observer_enabled:
            self.fcs_event_rows = self._long(self._fcs_event_rows_np)
            self.fcs_event_station = self._long(self._fcs_event_station_np)
            # Fixed address/shape is required by CUDA Graph.  One final device-to-host
            # transfer replaces the synchronous per-step reads. The history holds
            # spec["num_steps"] steps (default: the scenario horizon).
            self.fcs_num_steps = (self._fcs_num_steps if self._fcs_num_steps is not None
                                  else self.horizon_steps)
            self.fcs_arrivals = torch.zeros(
                self.S, self.fcs_num_steps + 1, self.n_fcs_stations, self.B,
                dtype=self._fdt, device=self.device)
            self._fcs_arrivals_flat = self.fcs_arrivals.view(
                self.S, (self.fcs_num_steps + 1) * self.n_fcs_stations, self.B)
        # per-scenario energy-speed mode: 'fixed' evaluates xi at a constant reference speed
        # (energy_speed_ref_kmh) for every link, instead of the dynamic link speed. xi_fixed[s]
        # uses the same polynomial law as _xi_torch, so it bit-matches the CPU _xi_fixed. Non-fixed
        # scenarios keep the default ref (unused, masked out in step()).
        S = self.S
        is_fixed = np.zeros(S, bool)
        ref_kmh = np.full(S, 40.0)
        for s, e in enumerate(envs):
            if str(getattr(e, "energy_speed_mode", "dynamic")) == "fixed":
                is_fixed[s] = True
                ref_kmh[s] = float(e.energy_speed_ref_kmh)
        self.is_fixed = torch.as_tensor(is_fixed, device=self.device)
        self._any_fixed = bool(is_fixed.any())
        self.ref_kmh = self._flt(ref_kmh)
        self.xi_fixed = self._xi_torch(self.ref_kmh)                    # [S]  xi(ref) per scenario
        # per-scenario incident (exit-capacity bottleneck), cloned from each env's scenario block
        S = self.S
        inc_active = np.zeros(S, bool)
        inc_start = np.zeros(S)
        inc_end = np.zeros(S)
        inc_link = np.full(S, -1, np.int64)
        inc_factor = np.ones(S)
        for s, e in enumerate(envs):
            inc = getattr(e, "incident", None)
            if inc:
                inc_active[s] = True
                inc_start[s] = float(inc["start_min"])
                inc_end[s] = float(inc["end_min"])
                inc_link[s] = int(net.link_index[inc["link"]])
                inc_factor[s] = float(inc["capacity_factor"])
        self.inc_active = torch.as_tensor(inc_active, device=self.device)
        self.inc_start = self._flt(inc_start)
        self.inc_end = self._flt(inc_end)
        self.inc_link = self._long(inc_link)
        self.inc_factor = self._flt(inc_factor)
        self._has_incident = bool(inc_active.any())
        # origin (link, path) flat enumeration (shared topology; params batched over S)
        op_row, op_link_local, origin_link_id = [], [], list(net.origin_links)
        link_to_local = {i: k for k, i in enumerate(origin_link_id)}
        for i in origin_link_id:
            for (p, _pr) in net.origin_paths[i]:
                op_row.append(net.row_of[(i, p)])
                op_link_local.append(link_to_local[i])
        self.OP = len(op_row)
        self.O = len(origin_link_id)
        self.op_row = self._long(op_row)                               # [OP] -> M row
        self.op_link_local = self._long(op_link_local)                 # [OP] -> 0..O-1
        self.origin_link_id = self._long(origin_link_id)               # [O] -> L link id
        origin_arrival_L = np.asarray([net.origin_arrival[i] for i in origin_link_id], float)  # [O]
        self.origin_arrival_O = self._flt(origin_arrival_L)            # [O]
        # per-scenario batched arrays
        S, OP, n_orig, M, B = self.S, self.OP, self.O, self.M, self.B
        ai, ap = net.active_i, net.active_p
        x0 = np.zeros((S, M, B))
        ascale = np.zeros((S, n_orig))
        pr = np.zeros((S, OP))
        obin = np.zeros((S, OP), np.int64)
        q0 = np.zeros((S, OP))
        op_dist = np.zeros((S, OP, B), dtype=float)
        any_soc_dist = any(bool(getattr(e, "per_path_soc_dist_enabled", False))
                           for e in envs)
        for s, e in enumerate(envs):
            x0[s] = e.x[ai, ap, :]
            for k, i in enumerate(origin_link_id):
                ascale[s, k] = e.arrival_scale[i]
            j = 0
            for i in origin_link_id:
                split = np.asarray(e.origin_split[i], float)
                ssum = split.sum()
                split = split / ssum if ssum > 0 else split
                for kk, (p, _pr) in enumerate(net.origin_paths[i]):
                    pr[s, j] = split[kk]
                    obin[s, j] = int(e.arrival_bin_p[p])
                    q0[s, j] = e.origin_queue[(i, p)]
                    if bool(getattr(e, "per_path_soc_dist_enabled", False)):
                        op_dist[s, j] = np.asarray(e.arrival_dist_p[p], dtype=float)
                    else:
                        op_dist[s, j, obin[s, j]] = 1.0
                    j += 1
        self.state = self._flt(x0)                                     # [S, M, B]
        self.arrival_scale = self._flt(ascale)                         # [S, O]
        self.op_pr = self._flt(pr)                                     # [S, OP]
        self.op_bin = self._long(obin)                                 # [S, OP]
        self._op_bin_shared = bool(np.all(obin == obin[0:1]))
        self._any_soc_dist = bool(any_soc_dist)
        self.op_dist = self._flt(op_dist) if self._any_soc_dist else None  # [S,OP,B]
        self.queue = self._flt(q0)                                     # [S, OP]
        # accumulators
        self.depleted = torch.zeros(S, dtype=self._fdt, device=self.device)
        self.exited_total = torch.zeros(S, dtype=self._fdt, device=self.device)
        # Mass removed by the non-negativity clamp of the road state (normally 0).
        self.clipped = torch.zeros(S, dtype=self._fdt, device=self.device)
        if self.track_soc_hist:
            self.injected_soc = torch.zeros(S, B, dtype=self._fdt, device=self.device)
            self.exited_soc = torch.zeros(S, B, dtype=self._fdt, device=self.device)
            # These observability accumulators receive 18k small additions in the full
            # benchmark. Compensated summation keeps their audit residual below 1e-8
            # without changing the propagated state or the traffic/SOC physics.
            self._injected_soc_c = torch.zeros_like(self.injected_soc)
            self._exited_soc_c = torch.zeros_like(self.exited_soc)
            self._depleted_c = torch.zeros_like(self.depleted)
            self._exited_total_c = torch.zeros_like(self.exited_total)
        # per-scenario time-varying arrival grids (built once; resolved per step in _tv_resolve_now).
        # Any scenario without tv gets a degenerate T=1 grid reproducing its constant arrival_scale/
        # op_pr, so a mixed tv/static batch resolves through one uniform gather.
        self._tv_any = any(bool(getattr(e, "_tv_enabled", False)) for e in envs)
        if self._tv_any:
            self._build_tv_grids(envs, origin_link_id)

    def _build_tv_grids(self, envs, origin_link_id):
        """Precompute, per scenario, the step-interpolated arrival config on its tv grid.

        Mirrors state_env._tv_apply exactly: for grid time g and origin link i, arrival_scale =
        (sum_p f_p) / origin_arrival[i] and the per-path split is f_p / sum_p f_p (normalised, as
        _origin_inflow_sparse normalises origin_split). Result tensors:
          tv_times  [S, Tmax]  grid times (min), padded with +inf so padded rows are never selected
          tv_ascale [S, Tmax, O]   per-grid-time arrival_scale (indexed like origin_link_id)
          tv_oppr   [S, Tmax, OP]  per-grid-time normalised path split (indexed like op_row)
        A non-tv scenario contributes a single grid time reproducing its constant config, computed
        the SAME numpy way _clone_from_envs builds arrival_scale/op_pr (so it is bit-identical)."""
        torch, net = self._torch, self.net
        n_orig, OP = self.O, self.OP
        per = []                                                       # (times[T], ascale[T,O], oppr[T,OP])
        for e in envs:
            if bool(getattr(e, "_tv_enabled", False)):
                times = np.asarray(e._tv_times, float)                 # [T]
                flow = np.asarray(e._tv_flow, float)                   # [T, P] veh/h per path
                T = len(times)
                ascale = np.zeros((T, n_orig))
                oppr = np.zeros((T, OP))
                for g in range(T):
                    frow = flow[g]
                    j = 0
                    for k, i in enumerate(origin_link_id):
                        pidx = np.asarray([p for (p, _pr) in net.origin_paths[i]], int)
                        vals = frow[pidx]
                        tot = float(vals.sum())
                        base = net.origin_arrival[i]
                        ascale[g, k] = (tot / base) if base > 0 else 0.0
                        for kk in range(len(pidx)):
                            oppr[g, j] = (vals[kk] / tot) if tot > 0 else 0.0
                            j += 1
            else:                                                      # static -> single grid row
                times = np.array([0.0])
                ascale = np.zeros((1, n_orig))
                oppr = np.zeros((1, OP))
                j = 0
                for k, i in enumerate(origin_link_id):
                    ascale[0, k] = e.arrival_scale[i]
                    split = np.asarray(e.origin_split[i], float)
                    ssum = split.sum()
                    split = split / ssum if ssum > 0 else split
                    for kk, (_p, _pr) in enumerate(net.origin_paths[i]):
                        oppr[0, j] = split[kk]
                        j += 1
            per.append((times, ascale, oppr))
        Tmax = max(len(t) for (t, _, _) in per)
        S = self.S
        times_p = np.full((S, Tmax), 1e18)
        ascale_p = np.zeros((S, Tmax, n_orig))
        oppr_p = np.zeros((S, Tmax, OP))
        for s, (t, a, o) in enumerate(per):
            T = len(t)
            times_p[s, :T] = t
            ascale_p[s, :T] = a
            oppr_p[s, :T] = o
            if Tmax > T:
                # Pad with the last real row. The pad time 1e18 is never selected
                # for a finite time, so the padding only guards against misuse.
                ascale_p[s, T:] = a[-1]
                oppr_p[s, T:] = o[-1]
        # tv_times stays float64 (index selection identical across engine dtypes); values follow dtype.
        self.tv_times = torch.as_tensor(times_p, dtype=torch.float64, device=self.device)
        self.tv_ascale = self._flt(ascale_p)
        self.tv_oppr = self._flt(oppr_p)
        self._tv_row_idx = torch.arange(S, device=self.device)
        self._tv_times_host = [np.asarray(t, float) for (t, _, _) in per]

    def _tv_resolve_now(self):
        """Set arrival_scale [S,O] and op_pr [S,OP] for the current step by step interpolation on
        each scenario's tv grid (idx = last grid time <= t*dt_min, per scenario). Mirrors the
        searchsorted in _tv_apply (side='right' on t_min + 1e-9)."""
        torch = self._torch
        t_min = self.t * self.dt_min
        q = torch.full((self.S, 1), t_min + 1e-9, dtype=torch.float64, device=self.device)
        pos = torch.searchsorted(self.tv_times, q, right=True)         # [S,1]
        # upper clamp is Tmax-1, but the 1e18 time padding means searchsorted never returns a padded
        # position for a finite t_min -> idx stays within each scenario's real T (matching the CPU's
        # per-scenario [0, T-1] clamp); pad value rows carry the last real config as a fallback.
        idx = (pos.squeeze(-1) - 1).clamp_(0, self.tv_times.shape[1] - 1)   # [S]
        self.arrival_scale = self.tv_ascale[self._tv_row_idx, idx]     # [S,O]
        self.op_pr = self.tv_oppr[self._tv_row_idx, idx]               # [S,OP]

    def attach_pates(self, env):
        """Attach the PATES station and re-entry loop to the GPU road step.

        `env` is a built `ClosedLoopPATESEnv` with its loop armed: it already owns the
        station engine and every index the coupling needs (`pates_rows` and their
        successors, the link grouping used for the re-entry receiving room).

        Single scenario only: the station pool is ``[K, B]`` while this engine is
        ``[S, M, B]``, so a batch would share one station queue across scenarios.
        """
        torch = self._torch
        if self.S != 1:
            raise ValueError(
                f"attach_pates requires a single scenario, got S={self.S}: the "
                "station loop is single-scenario, so a batch would share one "
                "queue across every scenario")
        if not getattr(env, "pates_armed", False):
            raise ValueError("attach_pates needs a ClosedLoopPATESEnv with the loop armed")
        if self._pates is not None:
            raise ValueError("this engine already has a PATES loop attached")
        # This engine records the station's head and release inside its own step,
        # so the adapter must not also capture them: two capture authorities over
        # the same operators would mean two sets of address assumptions.
        if hasattr(env.loop, "outer_capture"):
            env.loop.outer_capture = True
        self._pates = {
            "env": env,
            "loop": env.loop,
            "rows": self._long(env.pates_rows),
            "next_row": self._long(env.pates_next_row),
            "link_u": self._long(env.pates_link_u),
            "link_inv": self._long(env.pates_link_inv),
        }
        self.depleted_by_path = torch.zeros(int(env.depleted_by_path.size),
                                            dtype=self.state.dtype,
                                            device=self.device)
        return self

    def _pates_admit(self, share, t):
        """Insertion 2: station arrivals leave the road here.

        Order matters and follows `road_env._step_sparse` exactly: `share` has
        already been subtracted from the road in full, so replacing the station
        rows' share with what the station let pass is what keeps diverted mass
        from both entering the station and continuing downstream. The `pending`
        scatter below reads the modified `share`.

        Only the head of admission runs here; the tail (load read and queue
        sample) runs in `_pates_finish()` after the step. The tail only reads
        station state that the rest of the step does not change.
        """
        rows = self._pates["rows"]
        sub = share.index_select(1, rows)[0]                     # [R, B], S=1
        passed = self._pates["loop"].admit_head_device(t, sub)
        share[0, rows, :] = passed
        return share

    def _pates_finish(self):
        """Close the station's epoch by running the admission tail.

        Called after the road step. A no-op without a PATES
        loop, so `step()` and `replay()` can call it unconditionally.
        """
        if self._pates is not None:
            self._pates["loop"].admit_finish()

    def _pates_reinject(self, x1r, pending, supply, dt):
        """Insertion 3: charged mass rejoins after the routed traffic.

        Room is what the link can still receive after the routed traffic has
        been placed, so charged mass merges last. The update runs every step
        without a data-dependent branch (with nothing waiting it moves nothing),
        so it can be recorded in a CUDA graph.
        """
        torch = self._torch
        loop = self._pates["loop"]
        want = loop.pending_exit_device()          # [R] per-row totals, on device
        link_u, link_inv = self._pates["link_u"], self._pates["link_inv"]
        in_by_link = torch.zeros(self.L, dtype=x1r.dtype, device=self.device)
        in_by_link.index_add_(0, self.row_link, pending[0].sum(dim=-1))
        room = torch.clamp(supply[0][link_u] * dt - in_by_link[link_u], min=0.0)
        want_by_link = torch.zeros(link_u.numel(), dtype=x1r.dtype,
                                   device=self.device)
        want_by_link.index_add_(0, link_inv, want)
        take = torch.where(want_by_link > 1e-12,
                           torch.clamp(room / torch.clamp(want_by_link, min=1e-12),
                                       max=1.0),
                           torch.zeros_like(want_by_link))
        entered = loop.release_device(want * take[link_inv])
        x1r[0].index_add_(0, self._pates["next_row"], entered)

    def reset(self):
        if not self._built:
            self._build_static()
        self._clone_from_envs()
        self._state_projector = make_torch_projector(
            self.state_projection, self._torch, row_link=self.row_link, n_links=self.L,
            soc_centers=self.soc_centers, de=self.de)
        self._check_cfl()
        self.t = 0
        self.graph = None
        self._graph_last_tv_idx = None
        return self

    def _check_cfl(self):
        """State-independent CFL guard (mirrors _net_drift_courant's |c|<=1, evaluated at the
        WORST-case xi over the whole reachable speed range [v_floor, max vf] rather than the CPU's
        per-step check, so a step that is fine at free flow cannot fail later at another speed).
        charge_rate is 0 in the no-charge regime, so |c| = xi*dt/de."""
        torch = self._torch
        lo = float(self.en_vfloor)
        hi = max(float(self.vf.max().item()), lo + 1e-6)
        v_grid = torch.linspace(lo, hi, 2000, dtype=self._fdt, device=self.device)
        xi_max = float(self._xi_torch(v_grid).max().item())
        # fixed-speed scenarios evaluate xi at an arbitrary reference speed that may sit outside
        # [v_floor, max vf] -> fold each fixed ref's xi into the worst-case bound explicitly.
        if getattr(self, "_any_fixed", False):
            xi_max = max(xi_max, float(self.xi_fixed[self.is_fixed].max().item()))
        worst = xi_max * self.dt_h / self.de
        if worst > 1.0 + 1e-9:
            raise ValueError(
                f"CFL (energy advection) violated: worst |c| = max_xi*dt/de = {worst:.4f} > 1 "
                f"(max xi={xi_max:.4f} over speeds [{lo:.1f},{hi:.1f}] km/h). "
                "Reduce dt or increase numerics.num_soc_bins.")

    # -- energy (polynomial) -------------------------------------------------
    def _xi_torch(self, v):
        torch = self._torch
        v_eff = torch.clamp(v, min=self.en_vfloor)
        phi = torch.zeros_like(v_eff)
        for coef in self.en_omega:                     # Horner, high->low degree (np.polyval order)
            phi = phi * v_eff + coef
        rate = torch.where(phi > 0.0, v_eff / (self.en_Lmax * phi), torch.zeros_like(v_eff))
        return torch.clamp(rate, min=0.0)

    # -- batched building blocks --------------------------------------------
    @staticmethod
    def _kahan_add_(total, comp, value):
        """In-place compensated addition, safe for eager execution and graph replay."""
        y = value - comp
        t = total + y
        comp.copy_((t - total) - y)
        total.copy_(t)

    def _moving_share(self, speed, X, rowmass):
        """Driving share of the link residence time [S,L]; see the numpy version."""
        torch = self._torch
        T = self.length[self.jt_ent_a] / torch.clamp(speed[:, self.jt_ent_a], min=1e-9)
        row_share = torch.ones_like(rowmass)                                      # [S,M]
        row_share[:, self.jt_rows_a] = (T / (T + self.turn_delay_h))[:, self.jt_row_ent]
        num = torch.zeros_like(X)
        num.index_add_(1, self.row_link, row_share * rowmass)
        return torch.where(X > 1e-12, num / torch.clamp(X, min=1e-12), torch.ones_like(X))

    def _transfer_batched(self, xr, demand, supply, X, rowmass, k):
        """Batched [S,M,B] junction transfer, mirroring _transfer_flows_sparse_vec."""
        torch = self._torch
        S, _M, _B = self.S, self.M, self.B
        out_r = torch.zeros_like(xr)
        in_r = torch.zeros_like(xr)
        if self.jt_E == 0:
            return out_r, in_r
        E, C = self.jt_E, self.jt_C
        X_ab = torch.zeros(S, E, dtype=xr.dtype, device=self.device)
        X_ab.index_add_(1, self.jt_row_ent, rowmass[:, self.jt_rows_a])       # [S,E]
        Xa = X[:, self.jt_ent_a]
        P_ab = torch.where(Xa > 0.0, X_ab / Xa, torch.zeros_like(Xa))
        if self.turn_phi is None:
            ca = demand[:, self.jt_ent_a] * P_ab                               # [S,E]
        else:
            a = self.jt_ent_a
            Ceff_a = self.capacity[a] * self.capacity_factor_base[a]
            ca = (torch.minimum(self.turn_phi * self.vf[a] * k[:, a], Ceff_a)
                  * self.lanes[a] * P_ab)
        Dem = torch.zeros(S, C, dtype=xr.dtype, device=self.device)
        Dem.index_add_(1, self.jt_ent_cell, ca)                                # [S,C]
        f_into = torch.minimum(supply[:, self.jt_cell_b], Dem)                 # [S,C]
        Dem_e = Dem[:, self.jt_ent_cell]
        f_ab = torch.where(Dem_e > 0.0, f_into[:, self.jt_ent_cell] * ca / Dem_e, torch.zeros_like(ca))
        scale = torch.where(X_ab > 0.0, f_ab / X_ab, torch.zeros_like(X_ab))   # [S,E]
        shares = scale[:, self.jt_row_ent].unsqueeze(-1) * xr[:, self.jt_rows_a, :]  # [S,R,B]
        out_r.index_add_(1, self.jt_rows_a, shares)
        in_r.index_add_(1, self.jt_rows_b, shares)
        return out_r, in_r

    def _sink_exit_batched(self, xr, demand, rowmass, cap_factor):
        torch = self._torch
        exit_r = torch.zeros_like(xr)
        if self.n_sink == 0:
            return exit_r
        S = self.S
        X_exit = torch.zeros(S, self.n_sink, dtype=xr.dtype, device=self.device)
        X_exit.index_add_(1, self.sink_of_row, rowmass[:, self.sink_rows_flat])
        exit_cap = (cap_factor[:, self.sink_link_id] * self.capacity[self.sink_link_id]
                    * self.lanes[self.sink_link_id])                              # [S, n_sink]
        f_out = torch.minimum(demand[:, self.sink_link_id], exit_cap)             # [S, n_sink]
        Xe = X_exit[:, self.sink_of_row]                                          # [S, SR]
        scale = torch.where(Xe > 0.0, f_out[:, self.sink_of_row] / Xe, torch.zeros_like(Xe))
        shares = scale.unsqueeze(-1) * xr[:, self.sink_rows_flat, :]              # [S, SR, B]
        exit_r.index_add_(1, self.sink_rows_flat, shares)
        return exit_r

    def _origin_inflow_batched(self, supply, arrival_scale=None, op_pr=None):
        """Returns origin_in [S,OP] rate and the new origin queue [S,OP]."""
        torch = self._torch
        S, n_orig = self.S, self.O
        arrival_scale = self.arrival_scale if arrival_scale is None else arrival_scale
        op_pr = self.op_pr if op_pr is None else op_pr
        arrival_i = self.origin_arrival_O.unsqueeze(0) * arrival_scale            # [S,O]
        lam = arrival_i[:, self.op_link_local] * op_pr                            # [S,OP]
        d = lam + self.queue / self.dt_h                                          # [S,OP]
        tot = torch.zeros(S, n_orig, dtype=lam.dtype, device=self.device)
        tot.index_add_(1, self.op_link_local, d)                                  # [S,O]
        f_in_total = torch.minimum(tot, supply[:, self.origin_link_id])           # [S,O]
        tot_e = tot[:, self.op_link_local]
        ratio = torch.where(tot_e > 0.0, d / tot_e, torch.zeros_like(d))
        f_in = f_in_total[:, self.op_link_local] * ratio                          # [S,OP]
        new_queue = torch.clamp(self.queue + (lam - f_in) * self.dt_h, min=0.0)
        return f_in, new_queue

    def _exit_cap_factor_now(self):
        """[S,L] exit-capacity factor for the current step: 1 everywhere except a scenario's
        incident link while its window [start,end) is active (mirrors _apply_incident, which
        resets to 1 then sets the incident link's exit_capacity_factor)."""
        torch = self._torch
        capf = torch.ones(self.S, self.L, dtype=self._fdt, device=self.device)
        if not self._has_incident:
            return capf
        t_min = self.t * self.dt_min
        in_win = self.inc_active & (self.inc_start <= t_min) & (t_min < self.inc_end)   # [S]
        idx = torch.nonzero(in_win, as_tuple=False).flatten()
        if idx.numel():
            capf[idx, self.inc_link[idx]] = self.inc_factor[idx]
        return capf

    # -- one step (mirrors _step_sparse, no-charge regime) -------------------
    def _step_impl(self, *, graph_mode=False):
        torch = self._torch
        S, M, B, dt = self.S, self.M, self.B, self.dt_h
        xr = self.state
        if graph_mode:
            arrival_scale = self.graph_arrival_scale
            op_pr = self.graph_op_pr
            exit_capf = self.graph_exit_capf
        else:
            if self._tv_any:
                self._tv_resolve_now()                                           # [S,O]/[S,OP] arrivals for step t
            arrival_scale = self.arrival_scale
            op_pr = self.op_pr
            exit_capf = self._exit_cap_factor_now()                              # [S,L] (incident)
        rowmass = xr.sum(-1)                                                      # [S,M]
        X = torch.zeros(S, self.L, dtype=xr.dtype, device=self.device)
        X.index_add_(1, self.row_link, rowmass)                                  # [S,L]
        k = X / (self.length * self.lanes)
        Ceff = self.capacity * self.capacity_factor_base                         # FD cap (static)
        demand = torch.minimum(self.vf * k, Ceff) * self.lanes
        supply = torch.clamp(torch.minimum(self.w * (self.kj - k), Ceff), min=0.0) * self.lanes
        q = torch.clamp(torch.minimum(torch.minimum(self.vf * k, Ceff), self.w * (self.kj - k)), min=0.0)
        speed = torch.where(k > 1e-12, q / torch.clamp(k, min=1e-12), self.vf.expand_as(k))
        speed = torch.minimum(torch.clamp(speed, min=0.0), self.vf)
        xi = self._xi_torch(speed)                                               # [S,L] dynamic-speed
        if self._any_fixed:                                                      # fixed-speed scenarios: xi(ref)
            xi = torch.where(self.is_fixed.view(S, 1),
                             self.xi_fixed.view(S, 1).expand(S, self.L), xi)
        seen_speed = speed
        if self.turn_delay_h is not None:                                        # time, not distance
            moving = self._moving_share(speed, X, rowmass)
            xi = xi * moving
            seen_speed = speed * moving

        if self.link_observer_enabled:
            # X is the end-of-step total of the previous step (see enable_link_observer).
            self._link_observer_add(self.link_veh_bins, X, graph_mode,
                                    shift=self.link_observer_bin_steps - 1)
            self._link_observer_add(self.link_speed_bins, seen_speed, graph_mode)

        out_r, _in_r = self._transfer_batched(xr, demand, supply, X, rowmass, k)
        exit_r = self._sink_exit_batched(xr, demand, rowmass, exit_capf)
        out_r = out_r + exit_r
        origin_in, new_queue = self._origin_inflow_batched(
            supply, arrival_scale=arrival_scale, op_pr=op_pr)

        c = (self.charge_rate_L - xi) * dt / self.de                             # [S,L]
        cm = -c[:, self.row_link]                                                # [S,M] >= 0
        adv = cm.unsqueeze(-1) * xr
        x1r = xr - adv
        x1r[:, :, :-1] = x1r[:, :, :-1] + adv[:, :, 1:]
        step_dep = adv[:, :, 0].sum(dim=1)
        if self._pates is not None:
            # Insertion 1: the same tally per path. Write-only, exactly as on
            # the numpy side (`np.add.at(depleted_by_path, ap, adv[:, 0])`).
            self.depleted_by_path.index_add_(0, self.row_path, adv[0, :, 0])

        out_total = out_r.sum(-1)
        avail = x1r.sum(-1)
        pos = (out_total > 0.0) & (avail > 0.0)
        mass = torch.where(pos, torch.minimum(out_total * dt, avail), torch.zeros_like(avail))
        if self.link_observer_enabled:
            left = torch.zeros(S, self.L, dtype=xr.dtype, device=self.device)
            left.index_add_(1, self.row_link, mass)
            self._link_observer_add(self.link_left_bins, left, graph_mode)
        frac = torch.where(avail > 0.0, mass / avail, torch.zeros_like(avail))
        share = frac.unsqueeze(-1) * x1r
        if self.fcs_observer_enabled:
            event_share = share.index_select(1, self.fcs_event_rows)
            if graph_mode:
                # step_dev is a one-element device counter updated inside the graph.
                # Hence the destination changes at replay time without a host read or
                # pointer change, while the graph itself remains fixed-address.
                flat_station_epoch = (
                    (self.step_dev + 1) * self.n_fcs_stations
                    + self.fcs_event_station)
                self._fcs_arrivals_flat.index_add_(
                    1, flat_station_epoch, event_share)
            else:
                self.fcs_arrivals[:, self.t + 1].index_add_(
                    1, self.fcs_event_station, event_share)
        x1r = x1r - share
        exit_mass = mass.index_select(1, self.exit_rows).sum(dim=1)
        exit_soc_step = (share.index_select(1, self.exit_rows).sum(dim=1)
                         if self.track_soc_hist else None)

        if self._pates is not None:
            # `None` means "whichever epoch the station's device clock is about
            # to reach". A Python int would bake this epoch's ring indices into
            # the recording, so every replay would redo the captured epoch.
            share = self._pates_admit(share, None if graph_mode else self.t)

        pending = torch.zeros_like(xr)
        pending.index_add_(1, self.next_row_tr, share[:, self.tr_rows, :])
        x1r = x1r + pending
        # Origin injection: into each path's arrival bin, or spread with the
        # path's normalised [B] SOC distribution when one is configured.
        m_in = origin_in * dt                                                    # [S,OP]
        if self._any_soc_dist:
            injected_by_op = m_in.unsqueeze(-1) * self.op_dist                   # [S,OP,B]
            x1r.index_add_(1, self.op_row, injected_by_op)
        elif self._op_bin_shared:
            flat = self.op_row * B + self.op_bin[0]                              # [OP]
            x1r.view(S, M * B).index_add_(1, flat, m_in)
        else:                                                                    # per-scenario bins
            for s in range(S):
                x1r[s].view(M * B).index_add_(0, self.op_row * B + self.op_bin[s], m_in[s])
        if self.track_soc_hist:
            if self._any_soc_dist:
                injected_soc_step = injected_by_op.sum(dim=1)
            else:
                injected_soc_step = torch.zeros(S, B, dtype=xr.dtype, device=self.device)
                injected_soc_step.scatter_add_(1, self.op_bin, m_in)

        if self._pates is not None:
            self._pates_reinject(x1r, pending, supply, dt)

        clipped_step = -torch.clamp(x1r, max=0.0).sum(dim=(1, 2))
        x1r = torch.clamp(x1r, min=0.0)
        if self._state_projector is not None:
            # After every other update of the step, as on the NumPy side.
            x1r = self._state_projector(x1r)
        if graph_mode:
            # CUDA graph replay keeps the addresses captured here. Rebinding any of these
            # attributes would make later replays read or update a stale tensor.
            self.state.copy_(x1r)
            self.queue.copy_(new_queue)
            self.clipped.add_(clipped_step)
            if self.track_soc_hist:
                self._kahan_add_(self.depleted, self._depleted_c, step_dep)
                self._kahan_add_(self.exited_total, self._exited_total_c, exit_mass)
                self._kahan_add_(
                    self.injected_soc, self._injected_soc_c, injected_soc_step)
                self._kahan_add_(self.exited_soc, self._exited_soc_c, exit_soc_step)
            else:
                self.depleted.add_(step_dep)
                self.exited_total.add_(exit_mass)
            self.step_dev.add_(1)
        else:
            self.state = x1r
            self.queue = new_queue
            self.clipped = self.clipped + clipped_step
            if self.track_soc_hist:
                self._kahan_add_(self.depleted, self._depleted_c, step_dep)
                self._kahan_add_(self.exited_total, self._exited_total_c, exit_mass)
                self._kahan_add_(
                    self.injected_soc, self._injected_soc_c, injected_soc_step)
                self._kahan_add_(self.exited_soc, self._exited_soc_c, exit_soc_step)
            else:
                self.depleted = self.depleted + step_dep
                self.exited_total = self.exited_total + exit_mass
        return self

    def _check_history_room(self):
        """Refuse a step the fixed-size observer histories cannot hold."""
        if self.fcs_observer_enabled and self.t >= self.fcs_num_steps:
            raise RuntimeError(f"fcs_observer history holds {self.fcs_num_steps} steps; "
                               "pass a larger num_steps")
        if self.link_observer_enabled and self.t >= self.link_observer_steps:
            raise RuntimeError(f"link observer holds {self.link_observer_steps} steps")

    def step(self):
        self._check_history_room()
        self._step_impl(graph_mode=False)
        self._pates_finish()
        self.t += 1
        return self

    # -- optional single-device CUDA Graph path -----------------------------
    def _init_graph_buffers(self):
        """Create fixed-address inputs used by the captured step.

        Time-varying arrivals are resolved outside the graph and copied only when their
        source row changes. Incidents are refused in the captured step: the incident
        path uses ``nonzero`` and a host-side time test, neither of which belongs inside
        a capture.
        """
        torch = self._torch
        if self._has_incident:
            raise ValueError("CUDA Graph SparseGPUExecutor does not yet support incidents")
        if not self._op_bin_shared and not self._any_soc_dist:
            raise ValueError(
                "CUDA Graph SparseGPUExecutor requires one shared origin SOC bin layout")
        self.graph_arrival_scale = self.arrival_scale.clone()
        self.graph_op_pr = self.op_pr.clone()
        self.graph_exit_capf = torch.ones(
            self.S, self.L, dtype=self._fdt, device=self.device)
        self.step_dev = torch.as_tensor(
            [self.t], dtype=torch.int64, device=self.device)
        self._graph_last_tv_idx = None

    def _prepare_graph_inputs(self, step, *, force=False):
        """Copy the time-varying demand row for ``step`` into the graph's fixed buffers."""
        if not self._tv_any:
            return
        idx = tuple(
            int(np.searchsorted(t, step * self.dt_min + 1e-9, side="right") - 1)
            for t in self._tv_times_host)
        idx = tuple(max(0, min(i, len(t) - 1))
                    for i, t in zip(idx, self._tv_times_host, strict=True))
        if not force and idx == self._graph_last_tv_idx:
            return
        it = self._long(idx)
        a = self.tv_ascale[self._tv_row_idx, it]
        p = self.tv_oppr[self._tv_row_idx, it]
        self.graph_arrival_scale.copy_(a)
        self.graph_op_pr.copy_(p)
        self._graph_last_tv_idx = idx

    def capture(self, warmup_steps=3):
        """Capture one step as a CUDA graph; the warm-up steps are real steps."""
        torch = self._torch
        if self.device.type != "cuda":
            raise RuntimeError("CUDA graph capture requires a CUDA device")
        if self.graph is not None:
            raise RuntimeError("engine already has a captured CUDA graph")
        if self._pates is not None and not self._pates["loop"].gpu.graph_safe:
            # Reaching the capture with this station aborts inside CUDA with
            # "operation failed due to a previous error during capture", which
            # names nothing that would let anyone find the cause -- and leaves
            # the context poisoned for whatever runs next.
            raise RuntimeError(
                "the attached station backend is not graph-safe; "
                "a host-side `.any()` that cannot be recorded in a CUDA graph. "
                "Arm the env with station_engine='fluid_pool_graph', whose serve is "
                "the sync-free one. There is no fall back: a run must never be "
                "reported as captured while the capture never happened.")
        # Streams and the graph belong to the current device, so make the
        # engine's device current for the whole capture (it may not be cuda:0).
        with torch.cuda.device(self.device):
            self._init_graph_buffers()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(int(warmup_steps)):
                    self._check_history_room()
                    self._prepare_graph_inputs(self.t, force=(self.t == 0))
                    self._step_impl(graph_mode=True)
                    self._pates_finish()
                    self.t += 1
            torch.cuda.current_stream().wait_stream(side)
            self._prepare_graph_inputs(self.t, force=True)
            self.graph = torch.cuda.CUDAGraph()
            with self._pates_recording_clock(), graph_capture(torch, self.graph, self.device):
                self._step_impl(graph_mode=True)
        # Recording does not execute, so the station's epoch is NOT closed here:
        # the first replay runs it, and `replay()` closes it. Calling
        # `_pates_finish()` now would serve a fallback for an epoch that never ran.
        return int(warmup_steps)

    def _pates_recording_clock(self):
        """Hold the station's host shadow clock still while the graph records.

        Recording walks the Python of `_admit_head` without running its kernels,
        so the station would count an epoch that has not happened.
        """
        if self._pates is None:
            return contextlib.nullcontext()
        return self._pates["loop"].gpu.recording_clock()

    def replay(self):
        """Advance one step with the captured graph."""
        if self.graph is None:
            raise RuntimeError("capture() must be called before replay()")
        self._check_history_room()
        self._prepare_graph_inputs(self.t)
        self.graph.replay()
        # The station's admission tail runs after the graph on both paths.
        self._pates_finish()
        self.t += 1
        return self

    def fcs_arrivals_cpu(self, *, include_epoch_zero=False):
        """Return observed SOC-resolved FCS arrivals as ``[S,T,Nstation,B]`` numpy.

        The device is synchronized only by this final transfer.  By default the empty
        epoch zero is omitted, yielding one row per simulated step.
        """
        if not self.fcs_observer_enabled:
            raise RuntimeError("this SparseGPUExecutor was built without an fcs_observer")
        out = self.fcs_arrivals if include_epoch_zero else self.fcs_arrivals[:, 1:]
        return out.detach().cpu().numpy()
