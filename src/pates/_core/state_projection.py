"""Optional projections of the on-road state, for diagnostic comparisons.

PATES keeps the joint (path, SOC) distribution of every on-road (link, path)
row ``r`` as ``x[r, b]`` (vehicles in SOC bin ``b``). The projections below
remove part of that joint information at the end of every road step, so a run
can show how much the joint state matters for the station load. They are
approximations for comparison, not alternative production settings. Selected
with ``numerics.state_projection``:

``"none"`` (default)
    No projection; the model is unchanged.

``"independent"``
    Keeps the mass of each row, ``R[r] = sum_b x[r, b]``, and the SOC
    distribution of each link, ``X[a, b] = sum_{r on a} x[r, b]``, and drops
    their association: every row on link ``a`` takes the link's SOC shape::

        x~[r, b] = R[r] * X[a, b] / X[a]        (0 where X[a] = 0)

    Conserved per step: every row's mass and every link's SOC distribution (so
    also the battery energy on each link).

``"mean"``
    Keeps the mass and the mean SOC of each row only. The row's mass is put on
    the two SOC bins whose centres enclose the mean, split by the lever rule::

        e = sum_b x[r, b] c_b / R[r]
        j = clamp(floor((e - c_0) / de), 0, B - 2),   w = (c_{j+1} - e) / de
        x~[r, j] = R[r] w,   x~[r, j + 1] = R[r] (1 - w)

    Conserved per step: every row's mass and mean SOC (so also its battery
    energy).

Both projections are idempotent. Only the on-road rows are projected; origin
queues and the station pool are not. The projection runs once per step, after
every other update of the step (station diversion and re-entry, origin
injection and the non-negativity clamp).

The torch versions act on an ``[S, M, B]`` batch and use only ``index_add_``,
``index_select``, elementwise arithmetic and comparisons, so they can be
recorded in a CUDA graph.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

#: Accepted values of ``numerics.state_projection``.
STATE_PROJECTIONS = ("none", "independent", "mean")


def check_state_projection(name: Any) -> str:
    """Return ``name`` as a string if it is a known projection, else raise ``ValueError``."""
    if not isinstance(name, str) or name not in STATE_PROJECTIONS:
        raise ValueError(
            f"numerics.state_projection must be one of {list(STATE_PROJECTIONS)}, "
            f"got {name!r}")
    return name


# -- NumPy ---------------------------------------------------------------------
def project_independent_np(xr: np.ndarray, row_link: np.ndarray, n_links: int) -> np.ndarray:
    """Independent projection of ``xr[M, B]``; ``row_link[M]`` is each row's link.

    Returns a new array.
    """
    xr = np.asarray(xr, dtype=float)
    Xab = np.zeros((int(n_links), xr.shape[1]), dtype=xr.dtype)
    np.add.at(Xab, row_link, xr)
    R = xr.sum(axis=1)
    Xa = Xab.sum(axis=1)
    pos = Xa > 0.0
    ratio = np.where(pos[:, None], Xab / np.where(pos, Xa, 1.0)[:, None], 0.0)
    return R[:, None] * ratio[row_link]


def project_mean_np(xr: np.ndarray, soc_centers: np.ndarray, de: float) -> np.ndarray:
    """Mean-SOC projection of ``xr[M, B]`` on bins with centres ``soc_centers``.

    Returns a new array.
    """
    xr = np.asarray(xr, dtype=float)
    c = np.asarray(soc_centers, dtype=float)
    B = c.size
    R = xr.sum(axis=1)
    m = (xr * c[None, :]).sum(axis=1)
    pos = R > 0.0
    e = np.where(pos, m / np.where(pos, R, 1.0), c[0])
    e = np.minimum(np.maximum(e, c[0]), c[B - 1])
    j = np.minimum(np.maximum(np.floor((e - c[0]) / de), 0.0), float(B - 2))
    cj1 = c[0] + (j + 1.0) * de
    w = np.minimum(np.maximum((cj1 - e) / de, 0.0), 1.0)
    bins = np.arange(B, dtype=float)[None, :]
    lo = (bins == j[:, None]).astype(float)
    hi = (bins == (j + 1.0)[:, None]).astype(float)
    return (R * w)[:, None] * lo + (R * (1.0 - w))[:, None] * hi


def make_numpy_projector(
    name: str,
    *,
    row_link: np.ndarray,
    n_links: int,
    soc_centers: np.ndarray,
    de: float,
) -> Callable[[np.ndarray], np.ndarray] | None:
    """Return the projection ``f(xr[M, B]) -> xr[M, B]``, or ``None`` for ``"none"``."""
    name = check_state_projection(name)
    if name == "none":
        return None
    if name == "independent":
        links = np.asarray(row_link, dtype=np.intp).copy()
        n = int(n_links)
        return lambda xr: project_independent_np(xr, links, n)
    c = np.asarray(soc_centers, dtype=float).copy()
    width = float(de)
    return lambda xr: project_mean_np(xr, c, width)


# -- torch ---------------------------------------------------------------------
def project_independent_torch(torch: Any, xr: Any, row_link: Any, n_links: int) -> Any:
    """Independent projection of ``xr[S, M, B]``; ``row_link`` is a ``[M]`` long tensor.

    Returns a new tensor.
    """
    S, _, B = xr.shape
    Xab = torch.zeros(S, int(n_links), B, dtype=xr.dtype, device=xr.device)
    Xab.index_add_(1, row_link, xr)
    R = xr.sum(-1)
    Xa = Xab.sum(-1)
    pos = Xa > 0.0
    denom = torch.where(pos, Xa, torch.ones_like(Xa))
    ratio = torch.where(pos.unsqueeze(-1), Xab / denom.unsqueeze(-1), torch.zeros_like(Xab))
    return R.unsqueeze(-1) * ratio.index_select(1, row_link)


def project_mean_torch(torch: Any, xr: Any, soc_centers: Any, de: float, bins: Any) -> Any:
    """Mean-SOC projection of ``xr[S, M, B]``.

    ``soc_centers`` is the ``[B]`` centre tensor and ``bins`` is ``arange(B)``,
    both in ``xr``'s dtype and on its device. Returns a new tensor.
    """
    B = xr.shape[-1]
    c0 = soc_centers[0]
    cl = soc_centers[B - 1]
    R = xr.sum(-1)
    m = (xr * soc_centers).sum(-1)
    pos = R > 0.0
    e = torch.where(pos, m / torch.where(pos, R, torch.ones_like(R)), c0.expand_as(R))
    e = torch.minimum(torch.maximum(e, c0), cl)
    j = torch.clamp(torch.floor((e - c0) / de), min=0.0, max=float(B - 2))
    cj1 = c0 + (j + 1.0) * de
    w = torch.clamp((cj1 - e) / de, min=0.0, max=1.0)
    lo = (bins == j.unsqueeze(-1)).to(xr.dtype)
    hi = (bins == (j + 1.0).unsqueeze(-1)).to(xr.dtype)
    return (R * w).unsqueeze(-1) * lo + (R * (1.0 - w)).unsqueeze(-1) * hi


def make_torch_projector(
    name: str,
    torch: Any,
    *,
    row_link: Any,
    n_links: int,
    soc_centers: Any,
    de: float,
) -> Callable[[Any], Any] | None:
    """Return the projection ``f(xr[S, M, B]) -> xr[S, M, B]``, or ``None`` for ``"none"``.

    ``row_link`` and ``soc_centers`` are device tensors (long and float).
    """
    name = check_state_projection(name)
    if name == "none":
        return None
    if name == "independent":
        n = int(n_links)
        return lambda xr: project_independent_torch(torch, xr, row_link, n)
    bins = torch.arange(soc_centers.numel(), dtype=soc_centers.dtype,
                        device=soc_centers.device)
    width = float(de)
    return lambda xr: project_mean_torch(torch, xr, soc_centers, width, bins)
