"""Post-processing helpers for PATES station load curves.

All functions are pure NumPy and leave their inputs unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["nodal_load", "reactive_power", "window_average"]


def window_average(load_kw: np.ndarray, epoch_s: float, window_s: float) -> np.ndarray:
    """Average a load curve over consecutive windows of equal length.

    Parameters
    ----------
    load_kw:
        Array whose last axis is time in epochs, e.g. ``per_station.npz``
        ``load_kw`` with shape ``[S, H]``.
    epoch_s:
        Epoch length in seconds (``summary["epoch_s"]``).
    window_s:
        Window length in seconds; must be a positive integer multiple of
        ``epoch_s``.

    Returns
    -------
    numpy.ndarray
        Shape ``[..., H // n]`` with ``n = window_s / epoch_s``; window ``j``
        is the mean of epochs ``j*n .. j*n + n - 1``.

    Raises
    ------
    ValueError
        If ``epoch_s`` or ``window_s`` is not positive, the window is not an
        integer multiple of the epoch, or ``H`` is not a multiple of ``n``
        (a shorter final window would be averaged over fewer epochs).
    """
    load = np.asarray(load_kw, dtype=float)
    if load.ndim == 0:
        raise ValueError("load_kw must have a time axis")
    epoch_s = float(epoch_s)
    window_s = float(window_s)
    if not (epoch_s > 0 and window_s > 0):
        raise ValueError("epoch_s and window_s must be positive")
    ratio = window_s / epoch_s
    n = round(ratio)
    if n < 1 or abs(ratio - n) > 1e-9 * max(1.0, ratio):
        raise ValueError(
            f"window_s={window_s:g} is not a positive integer multiple of epoch_s={epoch_s:g}")
    horizon = load.shape[-1]
    if horizon % n:
        raise ValueError(
            f"the curve has {horizon} epochs, not a multiple of the {n} epochs per window; "
            f"trim it to {horizon - horizon % n} epochs first")
    return load.reshape(*load.shape[:-1], horizon // n, n).mean(axis=-1)


def nodal_load(
    station_power: np.ndarray,
    station_to_node: Sequence[int],
    base_load: np.ndarray | None = None,
) -> np.ndarray:
    """Aggregate station loads onto grid nodes.

    Parameters
    ----------
    station_power:
        ``[S, T]`` station power (any unit; the result has the same unit).
    station_to_node:
        Length-``S`` sequence of non-negative node indices; station ``s`` is
        connected to node ``station_to_node[s]``.
    base_load:
        Optional ``[N, T]`` non-charging load per node. Without it the number
        of nodes is ``max(station_to_node) + 1``.

    Returns
    -------
    numpy.ndarray
        ``[N, T]`` nodal load: ``base_load`` plus the sum of the stations at
        each node.

    Raises
    ------
    ValueError
        If the shapes do not match or a node index is negative or outside
        ``base_load``.
    """
    power = np.asarray(station_power, dtype=float)
    if power.ndim != 2:
        raise ValueError("station_power must have shape [S, T]")
    nodes = np.asarray(station_to_node)
    if nodes.shape != (power.shape[0],) or not np.issubdtype(nodes.dtype, np.integer):
        raise ValueError("station_to_node must hold one integer node index per station")
    if nodes.size and nodes.min() < 0:
        raise ValueError("node indices must be non-negative")
    if base_load is None:
        n_nodes = int(nodes.max()) + 1 if nodes.size else 0
        out = np.zeros((n_nodes, power.shape[1]))
    else:
        out = np.array(base_load, dtype=float, copy=True)
        if out.ndim != 2 or out.shape[1] != power.shape[1]:
            raise ValueError("base_load must have shape [N, T] with the same T as station_power")
        if nodes.size and nodes.max() >= out.shape[0]:
            raise ValueError("a node index is outside base_load")
    np.add.at(out, nodes, power)
    return out


def reactive_power(active_power: np.ndarray, power_factor: float | np.ndarray) -> np.ndarray:
    """Reactive power of a load with a given lagging power factor.

    ``Q = P * tan(arccos(pf))``.

    Parameters
    ----------
    active_power:
        Active power ``P`` (any unit; ``Q`` has the matching reactive unit).
    power_factor:
        Power factor in ``(0, 1]``, scalar or broadcastable to ``active_power``.

    Returns
    -------
    numpy.ndarray
        Reactive power with the broadcast shape of the inputs.

    Raises
    ------
    ValueError
        If any power factor is outside ``(0, 1]``.
    """
    pf = np.asarray(power_factor, dtype=float)
    if np.any(~((pf > 0.0) & (pf <= 1.0))):
        raise ValueError("power_factor must lie in (0, 1]")
    return np.asarray(active_power, dtype=float) * np.tan(np.arccos(pf))
