"""Shared per-SOC-bin charging duration and power-pulse definitions."""

from __future__ import annotations

import numpy as np

#: Accepted values of the station config's ``service.diversion_rule``.
DIVERSION_RULES = ("below_trigger", "all_below_target")


class ServiceSchedule:
    """Per-SOC-bin service: how long a charge takes and what power it draws.

    * Which arriving bins divert to the station is set by ``diversion_rule``:
      ``"below_trigger"`` (default) diverts the bins whose centre is below
      ``trigger_soc``; ``"all_below_target"`` diverts every bin that needs
      energy, i.e. every bin whose centre is below the release-bin centre,
      whatever ``trigger_soc`` is. Bins at or above the release bin are not
      diverted under either rule: they would occupy a plug for the one-epoch
      minimum and leave at a lower SOC than they arrived with.
    * It is charged to the centre of the release bin (the bin containing
      ``target_soc``), so the energy ledger stays exact on the SOC grid.
    * Service is ``nfull`` epochs at full plug power plus, if needed, one epoch
      drawing the remainder; the plug is occupied for the same duration, with a
      minimum of one epoch.

    Raises ``ValueError`` if ``trigger_soc`` is not in ``(0, target_soc]``, if
    the release-bin centre is below ``trigger_soc`` or if ``diversion_rule`` is
    unknown.
    """

    def __init__(self, *, soc_bins, trigger_soc, target_soc, battery_kwh,
                 plug_power_kw, efficiency, dt_s, soc_centers=None,
                 diversion_rule="below_trigger"):
        if diversion_rule not in DIVERSION_RULES:
            raise ValueError(f"diversion_rule must be one of {list(DIVERSION_RULES)}, "
                             f"got {diversion_rule!r}")
        if not 0.0 < trigger_soc <= target_soc:
            raise ValueError(
                f"require 0 < trigger_soc <= target_soc, got {trigger_soc} "
                f"and {target_soc}; otherwise diverted mass can have need <= 0")
        self.B = int(soc_bins)
        self.battery_kwh = float(battery_kwh)
        self.plug_power_kw = float(plug_power_kw)
        self.efficiency = float(efficiency)
        self.dt_s = float(dt_s)
        self.dt_h = self.dt_s / 3600.0

        self.centers = (np.asarray(soc_centers, dtype=float)
                        if soc_centers is not None
                        else (np.arange(self.B) + 0.5) * (1.0 / self.B))
        # The bin that contains target_soc (bins are [b/B, (b+1)/B)); the 1e-9
        # keeps a value on a bin edge in the upper bin despite rounding error.
        self.release_bin = int(np.clip(np.floor(target_soc * self.B + 1e-9),
                                       0, self.B - 1))
        if self.centers[self.release_bin] < trigger_soc:
            raise ValueError(
                f"target_soc={target_soc} maps to SOC bin {self.release_bin} with centre "
                f"{self.centers[self.release_bin]:.6g}, below trigger_soc={trigger_soc}; "
                "charged vehicles would leave below the trigger. Raise target_soc or use "
                "more SOC bins")
        self.need_by_bin = np.maximum(
            0.0, (self.centers[self.release_bin] - self.centers) * battery_kwh)
        self.batt_step = plug_power_kw * efficiency * dt_s / 3600.0
        self.nfull_by_bin = np.floor(self.need_by_bin / self.batt_step
                                     + 1e-9).astype(np.int64)
        self.rem_by_bin = np.maximum(
            0.0, self.need_by_bin - self.nfull_by_bin * self.batt_step)
        self.rem_by_bin[self.rem_by_bin <= 1e-9 * self.batt_step] = 0.0
        self.duration_by_bin = np.maximum(
            1, self.nfull_by_bin + (self.rem_by_bin > 0.0)).astype(np.int64)
        if diversion_rule == "below_trigger":
            self.diverts_bin = self.centers < trigger_soc
        else:
            self.diverts_bin = self.need_by_bin > 0.0
        self.diversion_rule = diversion_rule

    def out_bin(self, deliver_energy):
        """Bin each SOC bin is released into: the release bin when energy is
        delivered, otherwise the arrival bin (plug occupied, no energy)."""
        if deliver_energy:
            return np.full(self.B, self.release_bin, dtype=np.int64)
        return np.arange(self.B, dtype=np.int64)
