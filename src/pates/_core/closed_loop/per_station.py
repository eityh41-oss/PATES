"""Per-station series and summary, computed the same way for every backend.

Output timing (one epoch = one road step of ``epoch_s`` seconds): column ``n``
of ``load_kw``, ``arrivals_veh`` and ``queue_veh`` belongs to road step ``n``,
i.e. the interval ``[n * epoch_s, (n + 1) * epoch_s)``.

* ``arrivals_veh[:, n]`` is the vehicle mass that left the charging link during
  step ``n`` that the diversion rule selected (by default: below the trigger
  SOC) and entered the station.
* Those vehicles are admitted in the same step when plugs are free, so
  ``load_kw[:, n]`` already includes their charging power. A vehicle that
  needs ``d`` epochs of service draws power in columns ``n .. n + d - 1`` and is
  released to its successor link in step ``n + d`` (subject to receiving room).
* ``queue_veh[:, n]`` is the waiting mass after admission in step ``n``.

The station object must provide ``load_curve_by_station``,
``arrivals_by_station``, ``queue_by_station_curve``,
``last_service_epoch_by_station``, ``plugs`` and ``plug_power_kw``.
"""

from __future__ import annotations

import numpy as np


def series(station, horizon, epoch_s):
    """Return the ``[S, H]`` curves and the per-station arrays derived from them.

    ``grid_energy_kwh`` is grid-side energy (load integrated over time); the
    battery-side energy is ``station.energy_delivered_kwh`` in the run summary
    and equals grid energy times the charging efficiency.
    """
    H = int(horizon)
    load = station.load_curve_by_station(H)                # [S, H] kW
    arrivals = station.arrivals_by_station(H)              # [S, H] vehicles
    queue = station.queue_by_station_curve(H)              # [S, H] vehicles
    last_srv = np.asarray(station.last_service_epoch_by_station())
    S = load.shape[0]
    dt_h = float(epoch_s) / 3600.0

    plugs = np.asarray(getattr(station, "plugs_int", station.plugs))
    plugs_i = np.maximum(plugs.astype(np.int64), 1)
    power = float(station.plug_power_kw)

    grid_energy = load.sum(axis=1) * dt_h
    peak = load.max(axis=1) if H else np.zeros(S)
    peak_ep = load.argmax(axis=1) if H else np.zeros(S, dtype=np.int64)
    busy = (load > 0.0).sum(axis=1)

    # Utilisation over each station's own active window (first to last epoch
    # with power > 0); `utilisation_horizon` divides by the whole horizon.
    util = np.zeros(S)
    for si in range(S):
        nz = np.nonzero(load[si] > 0.0)[0]
        if nz.size:
            win = int(nz[-1] - nz[0] + 1)
            util[si] = load[si].sum() / (plugs_i[si] * win * power)
    util_h = np.divide(load.sum(axis=1), plugs_i * max(H, 1) * power,
                       out=np.zeros(S), where=(H > 0))

    return {
        "load_kw": load,
        "arrivals_veh": arrivals,
        "queue_veh": queue,
        "peak_queue_veh": queue.max(axis=1) if H else np.zeros(S),
        "peak_queue_epoch": queue.argmax(axis=1) if H else np.zeros(S, dtype=np.int64),
        "plugs": plugs,
        "grid_energy_kwh": grid_energy,
        "peak_kw": peak,
        "peak_epoch": peak_ep,
        "last_service_epoch": last_srv,
        "busy_epochs": busy,
        "utilisation": util,
        "utilisation_horizon": util_h,
        "epoch_s": np.array([float(epoch_s)]),
    }


def summary(arr):
    """Return scalar summaries of the arrays produced by :func:`series`."""
    energy = arr["grid_energy_kwh"]
    util = arr["utilisation"]
    last_srv = arr["last_service_epoch"]
    order = np.argsort(-energy)
    active = util[util > 0]
    return {
        "n_stations": int(energy.size),
        "n_stations_never_used": int((energy <= 0).sum()),
        "utilisation_basis": "per-station active window (first..last drawing epoch)",
        "last_service_basis": (
            "epoch in which service last STARTED, per station; the station "
            "report's last_service_epoch is the last COMPLETION and is later "
            "by the service duration"),
        "utilisation_mean_active": float(active.mean()) if active.size else 0.0,
        "utilisation_median_active": float(np.median(active)) if active.size else 0.0,
        "utilisation_mean_over_horizon": float(arr["utilisation_horizon"].mean()),
        "bottleneck_station": int(np.argmax(last_srv)),
        "bottleneck_utilisation": float(util[int(np.argmax(last_srv))]),
        "second_last_service_epoch": (int(np.sort(last_srv)[-2])
                                      if last_srv.size > 1 else -1),
        "utilisation_mean": float(util.mean()),
        "utilisation_max": float(util.max()) if util.size else 0.0,
        "utilisation_p90": float(np.percentile(util, 90)) if util.size else 0.0,
        "energy_top10_share": float(energy[order[:10]].sum()
                                    / max(1e-9, energy.sum())),
        "last_service_epoch_max": int(last_srv.max()) if last_srv.size else -1,
        "arrivals_total": float(arr["arrivals_veh"].sum()),
        "peak_queue_veh_max": float(arr["peak_queue_veh"].max())
        if arr["peak_queue_veh"].size else 0.0,
        "n_stations_that_ever_queued": int((arr["peak_queue_veh"] > 0).sum()),
    }


def summarise(station, horizon, epoch_s):
    """Return ``(series(...), summary(series(...)))``."""
    arr = series(station, horizon, epoch_s)
    return arr, summary(arr)
