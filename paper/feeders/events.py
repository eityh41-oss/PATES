"""Synthetic feeder construction and violation events (supplement, feeder construction).

Stations are grouped by location with k-means into one copy of the 33-bus feeder
per cluster and placed on buses 18, 22, 25 and 33 in turn. Feeder k is scaled by
alpha_k = coef * C_k / S0, with C_k its installed charging power; in per unit this
equals the unscaled feeder carrying charging power / alpha_k, which is how it is
solved. Events are bus voltages below ``v_min`` and head apparent power above
1.25 S0 alpha_k in each 15-min interval.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from paper.feeders.loads import stations
from paper.feeders.network import Feeder

SEED = 20261214
N_INTERVALS = 96
CHARGING_BUSES = (18, 22, 25, 33)  # one-based
HEAD_RATING = 1.25
LOW_VOLTAGE, HEAD_OVERLOAD = "low_voltage", "head_overload"
EVENT_TYPES = (HEAD_OVERLOAD, LOW_VOLTAGE)


@dataclass(frozen=True)
class Setting:
    stations_per_feeder: int = 3
    peak: float = 0.8        # peak multiplier of the background load
    v_min: float = 0.90      # p.u.
    scale_coef: float = 2.0  # alpha_k = coef * C_k / S0


SETTINGS = {
    "base": Setting(),
    "clusters n/2": Setting(stations_per_feeder=2),
    "clusters n/4": Setting(stations_per_feeder=4),
    "background peak 0.7": Setting(peak=0.7),
    "background peak 0.9": Setting(peak=0.9),
    "voltage limit 0.93": Setting(v_min=0.93),
    "capacity share 33%": Setting(scale_coef=3.0),
    "capacity share 100%": Setting(scale_coef=1.0),
}
BASE = SETTINGS["base"]


def kmeans(x: np.ndarray, k: int, seed: int = SEED, n_init: int = 10,
           max_iter: int = 300) -> np.ndarray:
    """Lloyd k-means; clusters are numbered by their smallest station index."""
    rng = np.random.default_rng(seed)
    best_inertia, best = np.inf, None
    for _ in range(n_init):
        centres = x[rng.choice(len(x), k, replace=False)].copy()
        for _ in range(max_iter):
            distance = ((x[:, None, :] - centres[None]) ** 2).sum(-1)
            label = distance.argmin(1)
            for c in range(k):
                if not np.any(label == c):  # empty cluster: take the farthest point
                    label[distance[np.arange(len(x)), label].argmax()] = c
            updated = np.array([x[label == c].mean(0) for c in range(k)])
            if np.allclose(updated, centres):
                break
            centres = updated
        inertia = float(((x - centres[label]) ** 2).sum())
        if inertia < best_inertia - 1e-9:
            best_inertia, best = inertia, label.copy()
    order = sorted(range(k), key=lambda c: np.flatnonzero(best == c).min())
    number = {c: i for i, c in enumerate(order)}
    return np.array([number[c] for c in best])


@dataclass
class Placement:
    """Station to (feeder, bus) assignment and the scale of every feeder."""

    feeder_of: np.ndarray
    bus_of: np.ndarray
    alpha: np.ndarray

    @property
    def n_feeders(self) -> int:
        return len(self.alpha)


def place_stations(feeder: Feeder, scenario_id: str, setting: Setting = BASE) -> Placement:
    xy, installed_kw = stations(scenario_id)
    n_feeders = math.ceil(len(xy) / setting.stations_per_feeder)
    feeder_of = kmeans(xy, n_feeders)
    bus_of = np.zeros(len(xy), dtype=int)
    for k in range(n_feeders):
        for j, station in enumerate(np.flatnonzero(feeder_of == k)):
            bus_of[station] = CHARGING_BUSES[j % len(CHARGING_BUSES)] - 1
    cluster_kw = np.array([installed_kw[feeder_of == k].sum() for k in range(n_feeders)])
    alpha = setting.scale_coef * (cluster_kw / 1000.0) / feeder.nominal_mva
    return Placement(feeder_of, bus_of, alpha)


def background(peak: float) -> np.ndarray:
    """Multiplier of the nominal load in each 15-min interval."""
    hour = (np.arange(N_INTERVALS) * 900 + 450) / 3600.0
    return (peak - 0.25) + 0.25 * np.cos(2 * np.pi * (hour - 19) / 24)


def violations(feeder: Feeder, placement: Placement, station_kw: np.ndarray | None,
               setting: Setting = BASE) -> tuple[dict[str, set], int]:
    """Events of one load source.

    ``station_kw`` is ``[station, 96]``, or ``None`` for background load only.
    Returns ``{event type: set of (feeder, bus, interval)}`` and the number of
    unconverged feeder intervals, each counted once in both event types.
    """
    k, factor = placement.n_feeders, background(setting.peak)
    p = np.repeat((feeder.p0_mw * factor[:, None])[None], k, 0)  # [feeder, interval, bus]
    q = np.repeat((feeder.q0_mvar * factor[:, None])[None], k, 0)
    if station_kw is not None:
        for s, power in enumerate(station_kw):
            f = placement.feeder_of[s]
            p[f, :, placement.bus_of[s]] += power / 1000.0 / placement.alpha[f]
    vm, head, converged = feeder.solve(p.reshape(-1, feeder.n_bus),
                                       q.reshape(-1, feeder.n_bus))
    vm = vm.reshape(k, N_INTERVALS, -1)
    head = head.reshape(k, N_INTERVALS)
    converged = converged.reshape(k, N_INTERVALS)

    over = np.where(converged, head, np.nan) > HEAD_RATING * feeder.nominal_mva
    low = np.where(converged[:, :, None], vm, np.nan)[:, :, 1:] < setting.v_min
    failed = [(f, t) for f, t in zip(*np.nonzero(~converged), strict=True)]
    events = {
        HEAD_OVERLOAD: {(f, 0, t) for f, t in zip(*np.nonzero(over), strict=True)}
        | {(f, 0, t) for f, t in failed},
        LOW_VOLTAGE: {(f, b + 1, t) for f, t, b in zip(*np.nonzero(low), strict=True)}
        | {(f, -1, t) for f, t in failed},
    }
    return events, len(failed)


def compare(reference: set, model: set) -> tuple[float, float]:
    """Miss rate and false-alarm share; NaN where the denominator is empty."""
    hits = len(reference & model)
    miss = (len(reference) - hits) / len(reference) if reference else float("nan")
    false_alarm = (len(model) - hits) / len(model) if model else float("nan")
    return miss, false_alarm
