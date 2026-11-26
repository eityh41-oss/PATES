"""Per-link road time series, aggregated over fixed intervals of road steps.

The recorder only reads quantities the road step has already computed; it
never changes the state. Column ``j`` of every ``[L, T]`` array covers road
steps ``j*k .. min((j+1)*k, H) - 1``, i.e. the time interval
``[j*k*epoch_s, min((j+1)*k, H)*epoch_s)``, with the same step indexing as
``per_station.npz``. The last interval may hold fewer than ``k`` steps; it is
averaged over the steps it holds.

* ``vehicles``: mean over the interval's steps of the link's vehicle total at
  the end of each step.
* ``speed_kmh``: mean over the interval's steps of the fundamental-diagram
  speed used to advance the step (computed from the state at its start).
* ``outflow_veh``: vehicles that left the link during the interval, including
  those that entered a station or left the network.
"""

from __future__ import annotations

import math

import numpy as np

MAX_INTERVALS = 720


def interval_steps(total_steps: int, epoch_s: float, link_interval_s: float | None) -> int:
    """Number of road steps per output interval.

    ``link_interval_s=None`` picks the smallest ``k`` with
    ``ceil(total_steps / k) <= 720``.
    """
    if link_interval_s is None:
        return max(1, math.ceil(int(total_steps) / MAX_INTERVALS))
    value = float(link_interval_s)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"link_interval_s must be a positive number, got {link_interval_s!r}")
    return max(1, round(value / float(epoch_s)))


def step_counts(total_steps: int, k: int) -> np.ndarray:
    """Steps per interval, ``[T]``."""
    H = int(total_steps)
    T = math.ceil(H / k)
    counts = np.full(T, k, dtype=float)
    if T:
        counts[-1] = H - (T - 1) * k
    return counts


def static_arrays(net) -> dict[str, np.ndarray]:
    """Link descriptors written next to the series."""
    links = net.links
    return {
        "link_ids": np.asarray([str(lk.id) for lk in links]),
        "from_node": np.asarray([str(lk.from_node) for lk in links]),
        "to_node": np.asarray([str(lk.to_node) for lk in links]),
        "length_km": np.asarray(net.length, dtype=float),
        "lanes": np.asarray([lk.lanes for lk in links], dtype=np.int64),
        "free_speed_kmh": np.asarray(net.vf, dtype=float),
        "jam_vehicles": np.asarray(net.kj * net.length * net.lanes, dtype=float),
        "capacity_vehph": np.asarray(net.capacity * net.lanes, dtype=float),
    }


def finalise(net, veh_sum, speed_sum, out_sum, total_steps, k, epoch_s) -> dict[str, np.ndarray]:
    """Turn ``[L, T]`` interval sums into the ``per_link.npz`` arrays."""
    counts = step_counts(total_steps, k)
    arrays = static_arrays(net)
    arrays["interval_s"] = np.asarray([k * float(epoch_s)], dtype=float)
    arrays["vehicles"] = (np.asarray(veh_sum) / counts).astype(np.float32)
    arrays["speed_kmh"] = (np.asarray(speed_sum) / counts).astype(np.float32)
    arrays["outflow_veh"] = np.asarray(out_sum).astype(np.float32)
    return arrays


class LinkRecorder:
    """Accumulates per-link interval sums on the CPU backend."""

    def __init__(self, num_links: int, total_steps: int, k: int):
        self.k = int(k)
        self.total_steps = int(total_steps)
        T = math.ceil(self.total_steps / self.k)
        self.veh = np.zeros((num_links, T))
        self.speed = np.zeros((num_links, T))
        self.out = np.zeros((num_links, T))

    def add(self, step: int, vehicles: np.ndarray, speed: np.ndarray, outflow: np.ndarray):
        """Add road step ``step``: end-of-step totals, step speed and outflow, all ``[L]``."""
        if step >= self.total_steps:
            raise ValueError(f"link recording holds {self.total_steps} steps; "
                             f"step {step} is beyond it")
        j = step // self.k
        self.veh[:, j] += vehicles
        self.speed[:, j] += speed
        self.out[:, j] += outflow
