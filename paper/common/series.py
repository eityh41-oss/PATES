"""Station power series and the error measures of the paper.

A series is a pair ``(load_kw [S, T], epoch_s)``: grid-side power of each station,
constant over each interval of ``epoch_s`` seconds from time zero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

DAY_S = 86400


def load_series(path: str | Path) -> tuple[np.ndarray, float]:
    """Read ``load_kw`` and ``epoch_s`` from a station-series file."""
    with np.load(path) as z:
        return np.asarray(z["load_kw"], float), float(z["epoch_s"][0])


def window_means(load_kw: np.ndarray, epoch_s: float, window_s: float) -> np.ndarray:
    """Mean power ``[S, W]`` over consecutive windows; the tail is padded with zeros."""
    n = round(window_s / epoch_s)
    if abs(n * epoch_s - window_s) > 1e-8:
        raise ValueError(f"window {window_s} s is not a multiple of {epoch_s} s")
    load_kw = np.atleast_2d(np.asarray(load_kw, float))
    pad = (-load_kw.shape[1]) % n
    return np.pad(load_kw, ((0, 0), (0, pad))).reshape(load_kw.shape[0], -1, n).mean(axis=2)


def first_day(load_kw: np.ndarray, epoch_s: float, window_s: float) -> np.ndarray:
    """Window means of the first 24 h, padded with zeros to the full day."""
    want = round(DAY_S / window_s)
    out = window_means(load_kw, epoch_s, window_s)[:, :want]
    return np.pad(out, ((0, 0), (0, want - out.shape[1])))


def wmape(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Sum of absolute errors divided by the sum of the reference, as a fraction."""
    estimate, reference = np.atleast_2d(estimate), np.atleast_2d(reference)
    n = max(estimate.shape[1], reference.shape[1])
    estimate = np.pad(estimate, ((0, 0), (0, n - estimate.shape[1])))
    reference = np.pad(reference, ((0, 0), (0, n - reference.shape[1])))
    return float(np.abs(estimate - reference).sum() / reference.sum())


def hourly_system_wmape(load_kw, epoch_s, ref_kw, ref_epoch_s) -> float:
    """Hourly wMAPE of total power over the first 24 h."""
    a = first_day(load_kw, epoch_s, 3600).sum(axis=0)
    b = first_day(ref_kw, ref_epoch_s, 3600).sum(axis=0)
    return wmape(a, b)


def energy_kwh(load_kw: np.ndarray, epoch_s: float) -> float:
    """Grid-side energy of the whole series."""
    return float(np.asarray(load_kw, float).sum() * epoch_s / 3600.0)


def energy_error(load_kw, epoch_s, ref_kw, ref_epoch_s) -> float:
    """Signed relative error of total energy over the complete runs, as a fraction."""
    ref = energy_kwh(ref_kw, ref_epoch_s)
    return (energy_kwh(load_kw, epoch_s) - ref) / ref
