"""Restricted master problem of the user equilibrium (Gurobi).

Part of the column-generation TAP-UE solver; base solver author: Tao Qian.

Beckmann objective with BPR link and station delays as piecewise-linear terms,
plus the charging cost of each path, at fixed demand.
"""
from __future__ import annotations

import math

from gurobipy import GRB, Model

#: Step of the piecewise-linear objective, veh/h.
PWL_STEP = 10


def solve_master(columns, prices, config, network, demand):
    """Path flows of the current columns.

    ``columns[w]`` lists ``(path, charges, cost)``. Returns the demand duals (in
    class order), the flows ``{(class index, column): veh/h}``, link flows and
    station flows.
    """
    omega, capacity_node = config["omega"], config["evcs_capacity"] * 2
    chargers, links = config["chargers"], network["links"]
    t0, cap = network["t0"], network["capacity"]
    classes = list(demand)

    m = Model("master")
    keys = [(w, i) for w in range(len(classes)) for i in range(len(columns[classes[w]]))]
    charge_cost = {(w, i): sum(columns[classes[w]][i][1][n] * prices[n] for n in chargers)
                   for w, i in keys}
    flow = m.addVars(keys, obj=charge_cost, name="f_pw")
    va = m.addVars(links, name="va")
    vn = m.addVars(chargers, name="vn")
    served = m.addVars(classes, lb=demand, ub=demand, name="demand")

    for e in links:
        xs = [x for x in range(0, int(5 * cap[e]) + PWL_STEP, PWL_STEP)]
        ys = [omega * t0[e] * (t + (0.03 / math.pow(cap[e], 4)) * (t ** 5)) for t in xs]
        m.setPWLObj(va[e], xs, ys)
    xs = [x for x in range(0, 5 * 5000 + PWL_STEP, PWL_STEP)]
    ys = [omega * 5 * (t + (0.03 / math.pow(capacity_node, 4)) * (t ** 5)) for t in xs]
    for n in chargers:
        m.setPWLObj(vn[n], xs, ys)

    on_link = {e: dict.fromkeys(keys, 0) for e in links}
    at_node = {n: dict.fromkeys(keys, 0) for n in network["nodes"]}
    charger_set = set(chargers)
    for w, i in keys:
        path, charges, _ = columns[classes[w]][i]
        for p, q in path:
            on_link[p, q][w, i] = 1
            # A station's flow counts the vehicles that charge there.
            for n in (p, q):
                if n in charger_set and charges[n] > 0:
                    at_node[n][w, i] = 1

    m.addConstrs((va[p, q] == flow.prod(on_link[p, q]) for p, q in links), "va_definition")
    m.addConstrs((vn[n] == flow.prod(at_node[n]) for n in chargers), "vn_definition")
    m.addConstrs((flow.sum(w, "*") == served[classes[w]] for w in range(len(classes))),
                 "supply_demand_balance")
    m.Params.OutputFlag = 0
    m.Params.TimeLimit = 600
    m.optimize()
    if m.status != GRB.Status.OPTIMAL:
        raise RuntimeError(f"master problem: Gurobi status {m.status}")
    duals = [m.getConstrByName(f"supply_demand_balance[{w}]").Pi for w in range(len(classes))]
    return (duals, dict(m.getAttr("x", flow)), dict(m.getAttr("x", va)),
            dict(m.getAttr("x", vn)))
