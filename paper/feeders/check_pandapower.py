"""Optional check of the 33-bus data and the sweep solver against pandapower.

Needs ``pip install pandapower``; nothing else in the package does.
Run as ``python -m paper.feeders.check_pandapower``.
"""
from __future__ import annotations

import numpy as np

from paper.feeders.events import CHARGING_BUSES
from paper.feeders.network import ZBASE_OHM, Feeder


def main() -> None:
    import pandapower as pp
    import pandapower.networks as pn

    feeder = Feeder()
    net = pn.case33bw()
    lines = net.line[net.line.in_service]
    z = ((lines.r_ohm_per_km + 1j * lines.x_ohm_per_km) * lines.length_km).to_numpy()
    assert np.array_equal(lines.from_bus.to_numpy(), feeder.from_bus)
    assert np.array_equal(lines.to_bus.to_numpy(), feeder.to_bus)
    own_z = (feeder.z_path[feeder.to_bus, feeder.to_bus]
             - feeder.z_path[feeder.from_bus, feeder.from_bus])
    assert np.allclose(z / ZBASE_OHM, own_z)

    max_dv, max_ds = 0.0, 0.0
    cases = [(1.0, 0.0), (0.3, 0.0), (0.8, 0.5), (0.55, 1.0), (0.8, 2.0)]
    for factor, charging_mw in cases:
        p, q = feeder.p0_mw * factor, feeder.q0_mvar * factor
        p[[b - 1 for b in CHARGING_BUSES]] += charging_mw
        vm, head, converged = feeder.solve(p[None], q[None])
        net = pn.case33bw()
        net.load.drop(net.load.index, inplace=True)
        for bus in np.flatnonzero((p != 0) | (q != 0)):
            pp.create_load(net, int(bus), p_mw=p[bus], q_mvar=q[bus])
        pp.runpp(net, tolerance_mva=1e-10, max_iteration=100)
        s_head = np.hypot(net.res_ext_grid.p_mw.iloc[0], net.res_ext_grid.q_mvar.iloc[0])
        max_dv = max(max_dv, float(np.abs(net.res_bus.vm_pu.to_numpy() - vm[0]).max()))
        max_ds = max(max_ds, float(abs(s_head - head[0]) / head[0]))
        assert converged[0]
    print(f"sweep vs pandapower, {len(cases)} snapshots: max |dV| = {max_dv:.2e} p.u., "
          f"max relative head power difference = {max_ds:.2e}")


if __name__ == "__main__":
    main()
