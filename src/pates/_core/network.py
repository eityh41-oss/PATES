"""Road network: topology, fundamental-diagram parameters and sparse junction indices.

State convention everywhere: ``x`` has shape [num_links, num_paths, num_soc_bins]
and holds VEHICLE COUNTS (not densities). A path only has non-zero entries on the
links it traverses.

Fundamental diagram (per lane):
    demand(k) = min(vf*k, C)
    supply(k) = max(0, min(w*(kj-k), C))          w = C / (kj - kc)
    speed(k)  = Q(k)/k  with Q(k)=min(vf*k, C, w*(kj-k)),  speed(0)=vf
The critical density ``kc`` defaults to ``C / vf``, which gives a triangular
diagram. A larger ``kc`` gives a trapezoid with a capacity plateau between
``C / vf`` and ``kc``. Total link flow multiplies the per-lane value by the
number of lanes.

Junction flux (general form; reduces to the linear, diverge and merge cases):
    f_{a->b} = min( s_b , sum_a' d_a'*P_{a'->b} ) * ( d_a*P_{a->b} / sum_a' d_a'*P_{a'->b} )
where P_{a->b} is the share of link-a vehicles whose next link is b.

Turn delays (optional, ``network.turn_delays``): a movement a->b with delay
delta uses min(phi*vf*k, C) per lane instead of d_a, with
phi = tau_a / (tau_a + delta) and tau_a = length_a / vf_a. The mean free-flow
residence time on a becomes tau_a + delta; capacity and supply do not change.
"""
import numpy as np


class Link:
    """Static description of one directed link (one cell in the link-queue model)."""

    def __init__(self, id, from_node, to_node, length_km, lanes,
                 vf, capacity, kc, kj):
        """``kc=None`` sets the critical density to ``capacity / vf``."""
        self.id = id
        self.from_node = from_node
        self.to_node = to_node
        self.length_km = float(length_km)
        self.lanes = int(lanes)
        self.vf = float(vf)
        self.capacity = float(capacity)      # per lane, veh/h
        self.kc = self.capacity / self.vf if kc is None else float(kc)  # per lane, veh/km
        self.kj = float(kj)                  # per lane, veh/km
        if self.kj <= self.kc:
            raise ValueError(f"link {id}: jam density kj must exceed kc")
        self.w = self.capacity / (self.kj - self.kc)  # congestion wave speed


class Path:
    """An ordered list of links (a route) plus its origin split proportion."""

    def __init__(self, id, links, proportion):
        self.id = id
        self.links = list(links)
        self.proportion = float(proportion)


class Network:
    def __init__(self, links, paths, arrivals, num_soc_bins, turn_delays=None):
        """``turn_delays`` maps ``(from link id, to link id)`` to seconds."""
        self.links = list(links)
        self.paths = list(paths)
        self.num_soc_bins = int(num_soc_bins)

        self.link_index = {lk.id: i for i, lk in enumerate(self.links)}
        self.path_index = {p.id: i for i, p in enumerate(self.paths)}
        self.L = len(self.links)
        self.P = len(self.paths)
        self.B = self.num_soc_bins
        self._arrivals = dict(arrivals)   # kept so topology can be rebuilt when paths are added

        # Vectorised FD parameter arrays (per lane), shape [L].
        self.length = np.array([lk.length_km for lk in self.links], float)
        self.lanes = np.array([lk.lanes for lk in self.links], float)
        self.vf = np.array([lk.vf for lk in self.links], float)
        self.capacity = np.array([lk.capacity for lk in self.links], float)
        self.kc = np.array([lk.kc for lk in self.links], float)
        self.kj = np.array([lk.kj for lk in self.links], float)
        self.w = np.array([lk.w for lk in self.links], float)
        # Mutable per-link multipliers used to inject incidents.
        #   capacity_factor      scales the whole link FD (reserved for link-wide events)
        #   exit_capacity_factor caps only the outflow on a sink link (an "exit-junction"
        #                        bottleneck: the link keeps accepting inflow as density rises)
        self.capacity_factor = np.ones(self.L, float)
        self.exit_capacity_factor = np.ones(self.L, float)

        # Path link-index sequences.
        self._path_seq = [[self.link_index[lid] for lid in p.links] for p in self.paths]

        self._build_topology(arrivals)
        self._build_turn_delays(turn_delays or {})

    # -- turn delays ---------------------------------------------------------
    def _build_turn_delays(self, turn_delays):
        """Per-transfer-entry delay [h] and free-flow demand factor, or ``None``.

        Both stay ``None`` when no used movement has a positive delay, so the
        engines then run exactly the code path without turn delays.
        """
        self.turn_delay_h = None        # [E] delay of each transfer entry, hours
        self.turn_phi = None            # [E] tau / (tau + delay)
        if not turn_delays:
            return
        ent_a = self.jt_ent_a
        ent_b = self.jt_cell_b[self.jt_ent_cell]
        ids = [lk.id for lk in self.links]
        delay_h = np.array([float(turn_delays.get((ids[a], ids[b]), 0.0)) / 3600.0
                            for a, b in zip(ent_a, ent_b, strict=True)], float)
        if not (delay_h > 0.0).any():
            return
        tau = self.length[ent_a] / self.vf[ent_a]
        self.turn_delay_h = delay_h
        self.turn_phi = tau / (tau + delay_h)

    # -- topology ------------------------------------------------------------
    def _build_topology(self, arrivals):
        incoming = {}   # node -> [link idx ...]
        outgoing = {}
        for i, lk in enumerate(self.links):
            outgoing.setdefault(lk.from_node, []).append(i)
            incoming.setdefault(lk.to_node, []).append(i)

        # Junctions = nodes with both upstream and downstream links.
        self.junctions = []
        for node in set(list(incoming) + list(outgoing)):
            up = incoming.get(node, [])
            down = outgoing.get(node, [])
            if up and down:
                self.junctions.append({"node": node, "up": up, "down": down,
                                       "paths_ab": {}})
        junction_by_node = {j["node"]: j for j in self.junctions}

        # Per (a,b) transfer: which paths use it. Also exit/origin path lists.
        # path_next[(link, path)] = next link index for that path, or -1 if the
        # path terminates (exits the network) on that link.
        self.exit_paths = {i: [] for i in range(self.L)}    # link -> [path idx]
        self.path_next = {}
        for p_idx, seq in enumerate(self._path_seq):
            for k in range(len(seq) - 1):
                a, b = seq[k], seq[k + 1]
                node = self.links[a].to_node
                j = junction_by_node[node]
                j["paths_ab"].setdefault((a, b), []).append(p_idx)
                self.path_next[(a, p_idx)] = b
            self.exit_paths[seq[-1]].append(p_idx)  # last link of the route exits
            self.path_next[(seq[-1], p_idx)] = -1

        # Sink links: terminal (their to_node has no outgoing link).
        self.sink_links = [i for i in range(self.L) if self.links[i].to_node not in outgoing]

        # Origin links and their paths/proportions.
        self.origin_links = []          # [link idx ...]
        self.origin_arrival = {}        # link idx -> arrival rate veh/h
        self.origin_paths = {}          # link idx -> [(path idx, proportion) ...]
        for lid, rate in arrivals.items():
            i = self.link_index[lid]
            self.origin_links.append(i)
            self.origin_arrival[i] = float(rate)
            members = [(p_idx, self.paths[p_idx].proportion)
                       for p_idx, seq in enumerate(self._path_seq) if seq[0] == i]
            tot = sum(pr for _, pr in members)
            # Normalise proportions among the paths that share this origin link.
            self.origin_paths[i] = [(p_idx, pr / tot) for p_idx, pr in members]

        # Active (link, path) pairs = the structurally non-zero cells of the [L, P, B]
        # state (a path only occupies the links it traverses). Ordered (link-major,
        # path-minor) so iterating it visits exactly the same active cells, in the same
        # order, as nested `for i in range(L): for p in range(P)` loops -> float
        # accumulation is bit-identical. `set` dedups a link revisited by one path (the
        # state merges both visits into one cell). Rebuilt here whenever paths change.
        active = sorted({(i, p_idx) for p_idx, seq in enumerate(self._path_seq) for i in seq})
        self.active_lp = (np.array(active, dtype=np.intp) if active
                          else np.zeros((0, 2), dtype=np.intp))
        self.active_i = self.active_lp[:, 0]
        self.active_p = self.active_lp[:, 1]

        self._build_sparse_support()

    # -- sparse [M,B] engine support -----------------------------------------
    def _build_sparse_support(self):
        """Precompute the static structure for the [M,B] sparse-storage engine (row map,
        contiguous per-link segments for segment-sum reductions, per-junction transfer row
        indices, outflow routing rows, sink rows). Built ALWAYS (cheap, static); only USED
        when the env runs with numerics.state_layout='sparse'. The dense engine ignores it,
        so dense runs stay byte-identical. Rebuilt with topology whenever paths change."""
        ai, ap = self.active_i, self.active_p
        M = ai.shape[0]
        self.M = M
        self.row_of = {(int(ai[m]), int(ap[m])): m for m in range(M)}
        # Contiguous per-link row segments: active_lp is link-major sorted, so all rows of a
        # given link are consecutive -> reductions to [L]/[L,B] use np.add.reduceat (fast).
        if M:
            starts = np.concatenate(([0], 1 + np.flatnonzero(np.diff(ai)))).astype(np.intp)
            self.seg_starts = starts
            self.seg_links = ai[starts].astype(np.intp)     # link id owning each segment
        else:
            self.seg_starts = np.zeros(0, np.intp)
            self.seg_links = np.zeros(0, np.intp)
        # Outflow routing: the active row a path's mass transfers INTO (or -1 if it exits here).
        next_row = np.full(M, -1, np.intp)
        for m in range(M):
            b = self.path_next.get((int(ai[m]), int(ap[m])), -1)
            if b != -1:
                next_row[m] = self.row_of[(b, int(ap[m]))]
        self.next_row = next_row
        self.exit_row = (next_row < 0)
        # Junction transfer, grouped by downstream link b: per (b) a list of
        # (a, rows_a, rows_b) where rows_a/rows_b are the row indices of (a,p)/(b,p) for the
        # paths p that traverse (a->b). Mirrors transfer_flows' junction/down/up iteration.
        self.junction_sparse = []
        for j in self.junctions:
            per_b = {}
            for (a, b), paths_ab in j["paths_ab"].items():
                rows_a = np.array([self.row_of[(a, p)] for p in paths_ab], np.intp)
                rows_b = np.array([self.row_of[(b, p)] for p in paths_ab], np.intp)
                per_b.setdefault(b, []).append((a, rows_a, rows_b))
            self.junction_sparse.append({"down": list(j["down"]), "per_b": per_b})
        # Flat index arrays for the VECTORIZED junction transfer (numeric-equivalent to the
        # per-(junction,down,entry) loop, used by TrafficEnergyStateEnv._transfer_flows_sparse_vec). An
        # "entry" is one (a, rows_a, rows_b); a "cell" is a (junction, down-link b) group.
        # Static: only per-step scalars change, so this whole grouping is built once here.
        jt_ent_a, jt_ent_cell, jt_cell_b = [], [], []
        jt_rows_a_parts, jt_rows_b_parts, jt_row_ent_parts = [], [], []
        c = 0
        e = 0
        # Iterating per_b.items() directly (not gated through j["down"]) is equivalent to the
        # loop reference: per_b's keys are exactly the downstream links b with >=1 entry, and
        # keys(per_b) is a subset of j["down"] by path-contiguity construction, so both visit
        # the identical (b, entries) set.
        for j in self.junction_sparse:
            for b, entries in j["per_b"].items():
                jt_cell_b.append(int(b))
                for (a, rows_a, rows_b) in entries:
                    jt_ent_a.append(int(a))
                    jt_ent_cell.append(c)
                    jt_rows_a_parts.append(rows_a)
                    jt_rows_b_parts.append(rows_b)
                    jt_row_ent_parts.append(np.full(rows_a.shape[0], e, np.intp))
                    e += 1
                c += 1
        self.jt_E = e
        self.jt_C = c
        self.jt_ent_a = np.array(jt_ent_a, np.intp)
        self.jt_ent_cell = np.array(jt_ent_cell, np.intp)
        self.jt_cell_b = np.array(jt_cell_b, np.intp)
        self.jt_rows_a = (np.concatenate(jt_rows_a_parts) if jt_rows_a_parts
                          else np.zeros(0, np.intp))
        self.jt_rows_b = (np.concatenate(jt_rows_b_parts) if jt_rows_b_parts
                          else np.zeros(0, np.intp))
        self.jt_row_ent = (np.concatenate(jt_row_ent_parts) if jt_row_ent_parts
                           else np.zeros(0, np.intp))
        # Sink exit rows per terminal link.
        self.sink_rows = {a: np.array([self.row_of[(a, p)] for p in self.exit_paths[a]], np.intp)
                          for a in self.sink_links}

    def seg_sum_L(self, vals_row):
        """Segment-sum a per-row [M] array to per-link [L] using the contiguous segments."""
        out = np.zeros(self.L, float)
        if self.M:
            out[self.seg_links] = np.add.reduceat(vals_row, self.seg_starts)
        return out

    def seg_sum_LB(self, arr_row):
        """Segment-sum a per-row [M,B] array to per-link [L,B]."""
        out = np.zeros((self.L, self.B), float)
        if self.M:
            out[self.seg_links] = np.add.reduceat(arr_row, self.seg_starts, axis=0)
        return out

    # -- incidents -----------------------------------------------------------
    def set_exit_capacity_factor(self, link_id, factor):
        self.exit_capacity_factor[self.link_index[link_id]] = float(factor)

    def reset_capacity_factors(self):
        self.capacity_factor[:] = 1.0
        self.exit_capacity_factor[:] = 1.0

    # -- construction from config -------------------------------------------
    @classmethod
    def from_config(cls, scenario_cfg, fd_default, num_soc_bins):
        net = scenario_cfg["network"]
        links = []
        for d in net["links"]:
            links.append(Link(
                id=d["id"], from_node=d["from"], to_node=d["to"],
                length_km=d["length_km"], lanes=d["lanes"],
                vf=d.get("vf", fd_default["vf"]),
                capacity=d.get("capacity", fd_default["capacity"]),
                kc=d.get("kc", fd_default.get("kc")),
                kj=d.get("kj", fd_default["kj"]),
            ))
        paths = [Path(p["id"], p["links"], p["proportion"]) for p in net["paths"]]
        arrivals = dict(net["arrivals"])
        turn_delays = {(d["from"], d["to"]): float(d["delay_s"])
                       for d in net.get("turn_delays") or []}
        return cls(links, paths, arrivals, num_soc_bins, turn_delays)
