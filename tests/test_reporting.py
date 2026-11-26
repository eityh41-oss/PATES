"""Tests for pates.reporting."""

from __future__ import annotations

import numpy as np
import pytest

from pates import nodal_load, reactive_power, window_average


def test_window_average_means_consecutive_windows():
    load = np.array([[1.0, 3.0, 5.0, 7.0, 9.0, 11.0], [0.0, 0.0, 6.0, 6.0, 2.0, 4.0]])
    out = window_average(load, epoch_s=60, window_s=120)
    np.testing.assert_allclose(out, [[2.0, 6.0, 10.0], [0.0, 6.0, 3.0]])
    np.testing.assert_allclose(window_average(load, 60, 60), load)
    np.testing.assert_allclose(window_average(load[0], 0.5, 1.5), [3.0, 9.0])


def test_window_average_rejects_bad_windows():
    load = np.ones((2, 6))
    with pytest.raises(ValueError, match="integer multiple"):
        window_average(load, 60, 90)
    with pytest.raises(ValueError, match="positive"):
        window_average(load, 60, 0)
    with pytest.raises(ValueError, match="not a multiple"):
        window_average(load, 60, 240)


def test_nodal_load_sums_stations_and_base():
    power = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    np.testing.assert_allclose(nodal_load(power, [1, 0, 1]), [[3.0, 4.0], [6.0, 8.0]])
    base = np.full((3, 2), 10.0)
    out = nodal_load(power, [2, 2, 0], base_load=base)
    np.testing.assert_allclose(out, [[15.0, 16.0], [10.0, 10.0], [14.0, 16.0]])
    np.testing.assert_allclose(base, 10.0)
    with pytest.raises(ValueError):
        nodal_load(power, [0, 1])
    with pytest.raises(ValueError):
        nodal_load(power, [0, 1, 3], base_load=base)
    with pytest.raises(ValueError):
        nodal_load(power, [0, -1, 1])


def test_reactive_power_follows_power_factor():
    np.testing.assert_allclose(reactive_power([100.0, 0.0], 1.0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(reactive_power(100.0, 0.8), 75.0)
    np.testing.assert_allclose(reactive_power([30.0, 40.0], [0.6, 0.8]), [40.0, 30.0])
    for bad in (0.0, -0.1, 1.2, np.nan):
        with pytest.raises(ValueError):
            reactive_power(1.0, bad)
