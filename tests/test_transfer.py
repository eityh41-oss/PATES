"""The vectorised junction transfer agrees with a plain loop over junctions."""

from __future__ import annotations

import numpy as np
from conftest_helpers import DATA, road

import pates


def transfer_loop(net, xr, demand, supply, X, rowmass):
    """Reference [M, B] junction transfer, one junction cell at a time."""
    out_r = np.zeros_like(xr)
    in_r = np.zeros_like(xr)
    for j in net.junction_sparse:
        for b in j["down"]:
            entries = j["per_b"].get(b)
            if not entries:
                continue
            contribs = []
            dem_b = 0.0
            for (a, rows_a, rows_b) in entries:
                x_ab = float(rowmass[rows_a].sum())
                p_ab = (x_ab / X[a]) if X[a] > 0.0 else 0.0
                ca = demand[a] * p_ab
                contribs.append((rows_a, rows_b, ca, x_ab))
                dem_b += ca
            if dem_b <= 0.0:
                continue
            f_into_b = min(supply[b], dem_b)
            for (rows_a, rows_b, ca, x_ab) in contribs:
                if ca <= 0.0 or x_ab <= 0.0:
                    continue
                shares = (f_into_b * (ca / dem_b) / x_ab) * xr[rows_a, :]
                out_r[rows_a, :] += shares
                in_r[rows_b, :] += shares
    return out_r, in_r


def _check(env, steps):
    rng = np.random.default_rng(0)
    net = env.net
    for _ in range(steps):
        env.step()
        xr = env.x[net.active_i, net.active_p, :] * rng.uniform(0.5, 1.5)
        rowmass = xr.sum(axis=1)
        X = net.seg_sum_L(rowmass)
        _k, demand, supply, _v = env._fd_from_X(X)
        got = env._transfer_flows_sparse_vec(xr, demand, supply, X, rowmass)
        ref = transfer_loop(net, xr, demand, supply, X, rowmass)
        for g, r in zip(got, ref, strict=True):
            np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-12)


def test_vectorised_transfer_matches_loop_example():
    cfg = road()
    cfg["scenarios"]["closed_loop_demo"]["network"]["arrivals"] = {"l1": 3000.0}
    cfg["scenarios"]["closed_loop_demo"]["incident"] = {
        "link": "l5", "start_min": 5, "end_min": 80, "capacity_factor": 0.05}
    env = pates.PATESEnv(cfg)
    env.reset()
    _check(env, 60)


def test_vectorised_transfer_matches_loop_merge_network():
    import yaml
    cfg = yaml.safe_load((DATA / "g4a_road.yaml").read_text())
    sc = cfg["scenarios"]["g4"]
    for key in ("time_varying_arrivals", "per_path_soc_distribution"):
        if key in sc and "file" in sc[key]:
            sc[key]["file"] = str(DATA / sc[key]["file"])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = pates.PATESEnv(cfg, "g4")
    env.reset()
    _check(env, 60)
