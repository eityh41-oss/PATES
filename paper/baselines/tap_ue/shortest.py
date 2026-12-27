"""Path pricing by exact shortest walks (no solver needed).

Part of the column-generation TAP-UE solver; base solver author: Tao Qian.

A column is returned only when the shortest walk is a simple, energy-feasible
path whose charging regime matches the bound used to find it. If the
road-shortest walk would charge although charging is not unavoidable, the
optimum is the cheaper of two exactly solved regimes: the shortest walk that
reaches the station at or above the trigger, and the shortest walk under the
charge-always cost. Otherwise ``None`` is returned and the caller solves the
mixed-integer program.
"""
from __future__ import annotations

import heapq
import itertools

from .policy import initial_energy, replay, station_edges

#: Branch-and-bound nodes used to remove repeated links from a walk.
MAX_BRANCHES = 256


class _Pricing:
    """Data of one pricing problem."""

    def __init__(self, w, prices, vn, va, config, network):
        self.w, self.prices, self.config = w, prices, config
        self.links = network["links"]
        self.outgoing = network["outgoing"]
        t0, cap = network["t0"], network["capacity"]
        battery = config["battery"]
        self.events = station_edges(w, config)
        self.required = bool(self.events)
        self.node = next(iter(self.events))[1] if self.events else None
        self.price = prices[self.node] if self.node is not None else 0.0
        omega = config["omega"]
        self.road = {e: omega * (t0[e] * (1 + .15 * (va[e] / cap[e]) ** 4)) for e in self.links}
        self.energy = config["link_energy"]
        self.delay = omega * (5 * (1 + .15 * (vn[self.node] / (2 * config["evcs_capacity"])) ** 4)) \
            if self.node else 0.0
        self.trigger_kwh = config["trigger"] * battery
        self.initial = initial_energy(w, config)

    def must_charge(self):
        """True if every legal walk to the station arrives below the trigger."""
        if self.initial < self.trigger_kwh - 1e-10:
            return True
        cache = self.config["min_energy_to_station"]
        event = next(iter(self.events))
        key = (self.w[0], event)
        if key not in cache:
            cache[key] = self._least_energy(event)
        return cache[key] > self.initial - self.trigger_kwh + 1e-9

    def _least_energy(self, event):
        forbidden = self.config["forbidden_turns"]
        best, ids, heap = {None: 0.0}, itertools.count(), []
        heap.append((0.0, next(ids), None))
        while heap:
            value, _, prev = heapq.heappop(heap)
            if value != best[prev]:
                continue
            if prev == event:
                return value
            at = prev[1] if prev else self.w[0]
            for e in self.outgoing[at]:
                if (prev, e) in forbidden:
                    continue
                new = value + self.energy[e]
                if new < best.get(e, float("inf")):
                    best[e] = new
                    heapq.heappush(heap, (new, next(ids), e))
        return float("inf")

    def shortest(self, blocked, charging):
        """Cheapest walk over states (last link, station passed); ``(cost, path, phases)``."""
        forbidden, origin, destination = self.config["forbidden_turns"], self.w[0], self.w[1]
        efficiency = self.config["efficiency"]
        start = (None, False)
        offset = 0.0
        if charging:
            target_kwh = self.config["target"] * self.config["battery"]
            offset = (target_kwh - self.initial) * self.price / efficiency + self.delay
        best, pred, count = {start: offset}, {}, itertools.count()
        heap = [(offset, next(count), start)]
        goal = None
        while heap:
            cost, _, state = heapq.heappop(heap)
            if cost != best[state]:
                continue
            prev, seen = state
            at = prev[1] if prev else origin
            if at == destination and (seen or not self.required):
                goal = state
                break
            for e in self.outgoing[at]:
                if (prev, e) in forbidden or (e, seen) in blocked:
                    continue
                value = self.road[e]
                if charging and not seen:
                    value += self.price * self.energy[e] / efficiency
                nxt = (e, seen or e in self.events)
                new = cost + value
                if new < best.get(nxt, float("inf")) - 1e-12:
                    best[nxt] = new
                    pred[nxt] = state
                    heapq.heappush(heap, (new, next(count), nxt))
        if goal is None:
            return None
        path, phases, state = [], [], goal
        while state != start:
            path.append(state[0])
            phases.append(pred[state][1])
            state = pred[state]
        return best[goal], path[::-1], phases[::-1]

    def shortest_without_charge(self, blocked):
        """Road-shortest walk that never charges; labels keep cost and remaining energy."""
        forbidden, origin, destination = self.config["forbidden_turns"], self.w[0], self.w[1]
        start = (None, False)
        count = itertools.count()
        labels = [(start, 0.0, self.initial, None)]
        front = {start: [(0.0, self.initial)]}
        heap = [(0.0, next(count), 0)]
        goal = None
        while heap:
            cost, _, i = heapq.heappop(heap)
            state, _, rem, _ = labels[i]
            if (cost, rem) not in front[state]:
                continue
            prev, seen = state
            at = prev[1] if prev else origin
            if at == destination and (seen or not self.required):
                goal = i
                break
            for e in self.outgoing[at]:
                if (prev, e) in forbidden or (e, seen) in blocked:
                    continue
                left = rem - self.energy[e]
                if not seen:
                    if left < self.trigger_kwh - 1e-10:     # would charge or run out
                        continue
                    now = e in self.events
                else:
                    if left < -1e-8:
                        continue
                    now = True
                nxt = (e, now)
                new = cost + self.road[e]
                frontier = front.setdefault(nxt, [])
                if any(c <= new and r >= left for c, r in frontier):
                    continue
                frontier[:] = [(c, r) for c, r in frontier if not (new <= c and left >= r)]
                frontier.append((new, left))
                labels.append((nxt, new, left, i))
                heapq.heappush(heap, (new, next(count), len(labels) - 1))
        if goal is None:
            return None
        path, phases, i = [], [], goal
        while labels[i][3] is not None:
            state, _, _, parent = labels[i]
            path.append(state[0])
            phases.append(labels[parent][0][1])
            i = parent
        return labels[goal][1], path[::-1], phases[::-1]

    def audited(self, candidate):
        try:
            return replay(candidate[1], self.w, self.config)
        except ValueError:
            return None


def _simple_walk(solve):
    """Cheapest walk without repeated links: ``("ok"|"infeasible"|"limit", walk)``."""
    first = solve(frozenset())
    if first is None:
        return "infeasible", None
    count = itertools.count()
    frontier = [(first[0], next(count), frozenset(), first[1], first[2])]
    tried = {frozenset()}
    for _ in range(MAX_BRANCHES):
        if not frontier:
            return "infeasible", None
        bound, _, blocked, path, phases = heapq.heappop(frontier)
        positions, repeat = {}, None
        for i, e in enumerate(path):
            if e in positions:
                repeat = (positions[e], i)
                break
            positions[e] = i
        if repeat is None:
            return "ok", (bound, path, phases)
        for i in repeat:
            child = blocked | {(path[i], phases[i])}
            if child in tried:
                continue
            tried.add(child)
            candidate = solve(child)
            if candidate is not None:
                heapq.heappush(frontier, (candidate[0], next(count), child, candidate[1],
                                          candidate[2]))
    return "limit", None


def _n_charges(charges):
    return sum(q > 0 for q in charges.values())


def _cheaper_regime(p):
    """Compare the never-charge and charge-always optima: ``(walk, charges, charged)``."""
    status_a, best_a = _simple_walk(p.shortest_without_charge)
    if status_a == "limit":
        return None
    status_b, best_b = _simple_walk(lambda blocked: p.shortest(blocked, True))
    if status_b != "ok":
        return None
    audit_b = p.audited(best_b)
    if audit_b is None:
        return None
    charged_b = _n_charges(audit_b)
    if best_a is None:
        return (best_b, audit_b, charged_b) if charged_b else None
    audit_a = p.audited(best_a)
    if audit_a is None or _n_charges(audit_a):
        return None
    if charged_b and best_b[0] < best_a[0]:
        return best_b, audit_b, charged_b
    return best_a, audit_a, 0


def certified_shortest(w, prices, vn, va, config, network):
    """The optimal column ``(path, charges, cost)`` if it can be certified, else ``None``."""
    p = _Pricing(w, prices, vn, va, config, network)
    always = p.required and p.must_charge()
    status, best = _simple_walk(lambda blocked: p.shortest(blocked, always))
    if status != "ok":
        return None
    charges = p.audited(best)
    if charges is None:
        return None
    charged = _n_charges(charges)
    if not always and charged:
        regime = _cheaper_regime(p)
        if regime is None:
            return None
        best, charges, charged = regime
    bound, path, _ = best
    actual = sum(p.road[e] for e in path) + sum(charges[n] * prices[n] for n in charges) \
        + (p.delay if charged else 0)
    if abs(actual - bound) > 1e-7 * max(1, abs(actual)):
        return None
    return list(path), charges, actual
