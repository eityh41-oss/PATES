"""Column-generation user equilibrium of one hour.

Base solver author: Tao Qian.
"""
from __future__ import annotations

from .master import solve_master
from .pricing import price_path

MAX_ITERATIONS = 20
#: A new column is added if it beats the class's equilibrium cost by this much.
COLUMN_TOL = 1e-4


def solve_equilibrium(demand, config, network, price):
    """Equilibrium of ``demand = {class: veh/h}`` at charging price ``price`` per kWh.

    Returns ``columns`` (per class, ``(path, charges, cost)``), ``flows``
    (``{(class index, column): veh/h}``), ``link_flow``, ``iterations`` and
    ``ue_gap``.
    """
    prices = {n: price for n in config["chargers"]}
    vn = {n: 0 for n in network["nodes"]}
    va = {e: 0 for e in network["links"]}
    columns = {w: [price_path(w, prices, vn, va, config, network)] for w in demand}
    for iteration in range(1, MAX_ITERATIONS + 1):
        duals, flows, va, vn = solve_master(columns, prices, config, network, demand)
        costs, added = [], False
        for i, w in enumerate(demand):
            column = price_path(w, prices, vn, va, config, network)
            costs.append(column[2])
            if duals[i] > column[2] + COLUMN_TOL:
                columns[w].append(column)
                added = True
        if not added:
            gap = max(d - c for d, c in zip(duals, costs))  # noqa: B905
            return {"columns": columns, "flows": flows, "link_flow": va,
                    "iterations": iteration, "ue_gap": gap}
    raise RuntimeError(f"no equilibrium after {MAX_ITERATIONS} column-generation iterations")
