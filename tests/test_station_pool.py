"""Unit tests of the station service schedule and the proportional pool."""

from __future__ import annotations

import numpy as np
import pytest

from pates._core.closed_loop.station_pool import FluidStationPool
from pates._core.closed_loop.station_service import ServiceSchedule


def make_pool(**kw):
    args = dict(station_of_path=[0, 0], plugs=[5.0], soc_bins=10, trigger_soc=0.3,
                target_soc=0.8, battery_kwh=60.0, plug_power_kw=60.0, efficiency=1.0,
                dt_s=60.0)
    args.update(kw)
    return FluidStationPool(**args)


def test_proportional_admission_numeric_example():
    pool = make_pool()
    pool.q[0, 1] = 6.0
    pool.q[1, 2] = 4.0
    admit = pool._allocate()
    np.testing.assert_allclose(admit[0, 1], 3.0)
    np.testing.assert_allclose(admit[1, 2], 2.0)
    np.testing.assert_allclose(pool.q[0, 1], 3.0)
    np.testing.assert_allclose(pool.q[1, 2], 2.0)


def test_admission_when_plugs_exceed_queue_clears_exactly():
    pool = make_pool(plugs=[50.0])
    arrivals = np.zeros((2, 10))
    arrivals[0, 1] = 6.0
    arrivals[1, 2] = 4.0
    pool.admit(0, arrivals)
    assert pool.q.sum() == 0.0
    assert pool.waiting_mass == 0.0
    # The pool is empty but plugs are busy, so the station is not clear yet.
    assert pool.queue_cleared_epoch is None
    for t in range(1, 60):
        pool.admit(t, np.zeros((2, 10)))
        pool.release(None)
    assert pool.queue_cleared_epoch == 42      # bin 1 needs 42 kWh at 1 kWh/epoch
    assert pool.report(60)["censored"] is False


def test_trigger_is_strict_less_than():
    # B=10 centres are 0.05, 0.15, ...; trigger 0.35 equals the centre of bin 3.
    sched = ServiceSchedule(soc_bins=10, trigger_soc=0.35, target_soc=0.8, battery_kwh=60.0,
                            plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    assert sched.diverts_bin.tolist() == [True, True, True, False] + [False] * 6
    sched = ServiceSchedule(soc_bins=10, trigger_soc=0.3500001, target_soc=0.8,
                            battery_kwh=60.0, plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    assert bool(sched.diverts_bin[3])


def test_service_pulse_last_epoch_partial_power():
    # need for bin 0 (centre 0.05) to release bin 8 (centre 0.85): 0.8 * 60 = 48 kWh.
    # batt_step = 60 kW * 0.9 * 1/60 h = 0.9 kWh -> 53 full epochs + 0.3 kWh remainder.
    pool = make_pool(plugs=[100.0], efficiency=0.9)
    sched = pool.sched
    assert sched.release_bin == 8
    np.testing.assert_allclose(sched.need_by_bin[0], 48.0)
    assert sched.nfull_by_bin[0] == 53
    np.testing.assert_allclose(sched.rem_by_bin[0], 0.3, rtol=1e-12)
    assert sched.duration_by_bin[0] == 54
    arrivals = np.zeros((2, 10))
    arrivals[0, 0] = 2.0
    pool.admit(0, arrivals)
    load = pool.load_curve_by_station(60)[0]
    np.testing.assert_allclose(load[:53], 2 * 60.0)
    np.testing.assert_allclose(load[53], 2 * 0.3 / (0.9 / 60.0))
    np.testing.assert_allclose(load[54:], 0.0)
    grid_kwh = load.sum() / 60.0
    np.testing.assert_allclose(grid_kwh, 2 * 48.0 / 0.9, rtol=1e-12)
    np.testing.assert_allclose(pool.energy_delivered_kwh, 96.0)


def test_service_duration_min_one_epoch():
    sched = ServiceSchedule(soc_bins=10, trigger_soc=0.3, target_soc=0.8, battery_kwh=60.0,
                            plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    above = np.arange(10) >= sched.release_bin
    assert np.all(sched.need_by_bin[above] == 0.0)
    assert np.all(sched.duration_by_bin[above] == 1)
    assert not np.any(sched.diverts_bin[above])


def test_release_bin_not_below_trigger():
    # B=40: target 0.525 lies in bin 21 (centre 0.5375), but 0.52 / 0.5125 would
    # release below the trigger; the bin of target 0.5249 is bin 20 (centre 0.5125).
    with pytest.raises(ValueError, match="below trigger_soc"):
        ServiceSchedule(soc_bins=40, trigger_soc=0.52, target_soc=0.5249, battery_kwh=60.0,
                        plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    ok = ServiceSchedule(soc_bins=40, trigger_soc=0.52, target_soc=0.525, battery_kwh=60.0,
                         plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    assert ok.release_bin == 21


@pytest.mark.parametrize(("bins", "target", "expected"), [
    (60, 0.8, 48),            # 0.8 lies in [0.8, 0.8167): centre 0.80833
    (60, 0.8083333333333333, 48),
    (300, 0.8083333333333333, 242),
    (40, 0.8, 32),
    (20, 0.55, 11), (20, 0.65, 13), (20, 0.75, 15), (20, 0.85, 17),
    (20, 0.6, 12), (20, 0.7, 14),
    (10, 0.7, 7),
    (10, 1.0, 9),
])
def test_target_soc_on_bin_edge_rounding(bins, target, expected):
    sched = ServiceSchedule(soc_bins=bins, trigger_soc=0.1, target_soc=target, battery_kwh=60.0,
                            plug_power_kw=60.0, efficiency=1.0, dt_s=60.0)
    assert sched.release_bin == expected
