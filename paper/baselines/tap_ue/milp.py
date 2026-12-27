"""Path pricing as a mixed-integer program (Gurobi), used when no walk is certified.

Part of the column-generation TAP-UE solver; base solver author: Tao Qian.
"""
from __future__ import annotations

from gurobipy import GRB, Model, quicksum

from .policy import initial_energy, replay, station_edges


def price_milp(w, prices, vn, va, config, network):
    """Cheapest simple path of ``w`` with charging: ``(path, charges, cost)``."""
    links, nodes = network["links"], network["nodes"]
    t0, cap = network["t0"], network["capacity"]
    battery, trigger, target = config["battery"], config["trigger"], config["target"]
    efficiency, omega = config["efficiency"], config["omega"]
    energy = config["link_energy"]
    initial = initial_energy(w, config)
    events = station_edges(w, config)
    eligible = {e[1] for e in events}
    chargers = config["chargers"]
    incoming = {n: [e for e in links if e[1] == n] for n in nodes}
    outgoing = {n: [e for e in links if e[0] == n] for n in nodes}
    travel = {e: t0[e] * (1 + .15 * (va[e] / cap[e]) ** 4) for e in links}
    delays = {n: 5 * (1 + .15 * (vn[n] / (2 * config["evcs_capacity"])) ** 4) for n in chargers}
    with Model("pricing") as m:
        m.Params.OutputFlag = 0
        m.Params.Threads = 1
        m.Params.FeasibilityTol = 1e-9
        m.Params.IntFeasTol = 1e-9
        m.Params.MIPGap = 0
        m.Params.TimeLimit = 120
        x = m.addVars(links, vtype=GRB.BINARY, name="edge")
        visit = m.addVars(nodes, vtype=GRB.BINARY, name="visit")
        order = m.addVars(nodes, lb=0, ub=len(nodes), name="order")
        after = m.addVars(nodes, lb=0, ub=battery, name="battery_after")
        arrival = m.addVars(nodes, lb=0, ub=battery, name="battery_arrival")
        q = m.addVars(nodes, lb=0, ub=battery, name="battery_charge")
        first = m.addVars(nodes, vtype=GRB.BINARY, name="first_station")
        seen = m.addVars(nodes, vtype=GRB.BINARY, name="seen_station")
        charge = m.addVars(nodes, vtype=GRB.BINARY, name="charge")
        m.addConstr(order[w[0]] == 0)
        m.addConstr(arrival[w[0]] == initial)
        m.addConstr(seen[w[0]] == 0)
        for n in nodes:
            ins = quicksum(x[e] for e in incoming[n])
            outs = quicksum(x[e] for e in outgoing[n])
            if n == w[0]:
                m.addConstr(ins == 0)
                m.addConstr(outs == 1)
                m.addConstr(visit[n] == 1)
            elif n == w[1]:
                m.addConstr(ins == 1)
                m.addConstr(outs == 0)
                m.addConstr(visit[n] == 1)
            else:
                m.addConstr(ins == visit[n])
                m.addConstr(outs == visit[n])
            m.addConstr(after[n] == arrival[n] + q[n])
            m.addConstr(charge[n] <= first[n])
            m.addConstr(q[n] <= battery * charge[n])
            m.addConstr(first[n] <= visit[n])
            m.addConstr(seen[n] <= visit[n])
            if n not in eligible:
                m.addConstr(first[n] == 0)
            m.addConstr((charge[n] == 1) >> (after[n] == target * battery))
            m.addConstr((charge[n] == 1) >> (arrival[n] <= trigger * battery))
            m.addConstr(arrival[n] >= trigger * battery - battery * (1 - first[n] + charge[n]))
        if events:
            m.addConstr(quicksum(x[e] for e in events) >= 1)
        for i, j in links:
            m.addConstr((x[i, j] == 1) >> (order[j] >= order[i] + 1))
            m.addConstr((x[i, j] == 1) >> (arrival[j] == after[i] - energy[i, j]))
            if (i, j) in events:
                m.addConstr((x[i, j] == 1) >> (seen[j] == 1))
                m.addConstr((x[i, j] == 1) >> (first[j] == 1 - seen[i]))
            else:
                m.addConstr((x[i, j] == 1) >> (first[j] == 0))
                m.addConstr((x[i, j] == 1) >> (seen[j] == seen[i]))
        m.setObjective(
            quicksum(omega * x[e] * travel[e] for e in links)
            + quicksum(q[n] / efficiency * prices[n] for n in chargers)
            + quicksum(omega * charge[n] * delays[n] for n in chargers), GRB.MINIMIZE)
        # The charge/no-charge constraints overlap exactly at the trigger. A path
        # whose replay disagrees is cut off for that station and solved again.
        for _ in range(32):
            m.optimize()
            if m.Status != GRB.OPTIMAL:
                raise RuntimeError(f"pricing of {w}: Gurobi status {m.Status}")
            successor = dict(e for e in links if x[e].X > .5)
            path, current = [], w[0]
            while current != w[1]:
                path.append((current, successor[current]))
                current = successor[current]
                if len(path) > len(nodes):
                    raise RuntimeError("pricing returned a cycle")
            charges = replay(path, w, config)
            expected = {n: int(charges[n] > 0) for n in chargers}
            wrong = [n for n in expected if expected[n] != int(charge[n].X > .5)]
            if not wrong:
                cost = sum(omega * travel[e] for e in path) \
                    + sum(charges[n] * prices[n] for n in charges) \
                    + sum(omega * expected[n] * delays[n] for n in expected)
                return path, charges, cost
            deviation = quicksum(1 - x[e] for e in path)
            for n in wrong:
                if expected[n]:
                    m.addConstr(charge[n] >= 1 - deviation)
                else:
                    m.addConstr(charge[n] <= deviation)
    raise RuntimeError("pricing did not settle at the trigger boundary")
