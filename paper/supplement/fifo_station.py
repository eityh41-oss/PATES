"""First-in-first-out stations used as comparators of the PATES station pool.

Both serve arrival groups in the order of their arrival step and split only the
group at the head of the queue. ``whole_vehicles=False`` splits it by mass;
``True`` admits whole vehicles, by largest remainder with the fraction owed to
each SOC bin carried forward. Service times come from the same schedule as the
pool of ``pates``. One station, no limit on the flow back to the road.
"""
from __future__ import annotations

import numpy as np

from pates._core.closed_loop.station_service import ServiceSchedule

EPS = 1e-12


def whole_split(group: dict, free: int, carry: dict) -> dict:
    """Admit ``free`` vehicles of the head group in proportion to its SOC bins."""
    bins = sorted(group)
    total = sum(group.values())
    want = {b: group[b] * (free / total) + carry.get(b, 0.0) for b in bins}
    take = {b: min(int(np.floor(max(want[b], 0.0))), int(group[b])) for b in bins}
    left = free - sum(take.values())
    # Short of the budget: add to the largest remainders first. Over it: remove
    # from the smallest first. Ties favour the lower bin in both directions.
    step = 1 if left > 0 else -1
    order = sorted(bins, key=lambda b: (-step * (want[b] - take[b]), step * b))
    while left != 0:
        moved = False
        for b in order:
            if left and (take[b] < group[b] if step > 0 else take[b] > 0):
                take[b] += step
                left -= step
                moved = True
        if not moved:
            break
    for b in bins:
        carry[b] = want[b] - take[b]
    return take


def run_fifo(arrivals: np.ndarray, plugs: int, schedule: ServiceSchedule,
             whole_vehicles: bool) -> tuple[np.ndarray, np.ndarray]:
    """Power (kW) and vehicles waiting in every step.

    ``arrivals`` is ``[steps, SOC bins]`` in vehicles.
    """
    horizon = arrivals.shape[0]
    load = np.zeros(horizon)
    waiting = np.zeros(horizon)
    release = np.zeros(horizon + int(schedule.duration_by_bin.max()) + 1)
    queue: list[dict] = []
    carry: dict = {}
    busy = 0.0
    for t in range(horizon):
        busy -= release[t]
        group = {int(b): float(arrivals[t, b])
                 for b in np.flatnonzero((arrivals[t] > 0) & schedule.diverts_bin)}
        if group:
            queue.append(group)
        free = plugs - busy
        while free > EPS and queue:
            head = queue[0]
            total = sum(head.values())
            if total <= free:
                admitted = queue.pop(0)
            elif whole_vehicles:
                admitted = whole_split(head, round(free), carry)
                queue[0] = {b: head[b] - admitted[b] for b in head}
            else:
                admitted = {b: m * (free / total) for b, m in head.items()}
                queue[0] = {b: head[b] - admitted[b] for b in head}
            for b, mass in admitted.items():
                if mass == 0:
                    continue
                free -= mass
                busy += mass
                release[t + int(schedule.duration_by_bin[b])] += mass
                full = int(schedule.nfull_by_bin[b])
                load[t:t + full] += mass * schedule.plug_power_kw
                if schedule.rem_by_bin[b] > 0 and t + full < horizon:
                    load[t + full] += (mass * schedule.rem_by_bin[b]
                                       / (schedule.efficiency * schedule.dt_h))
        waiting[t] = sum(sum(g.values()) for g in queue)
    return load, waiting
