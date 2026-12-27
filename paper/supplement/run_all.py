"""Recompute every table and figure of this folder and list what differs.

    python -m paper.supplement.run_all

No GPU and no simulator. The step benchmark (:mod:`benchmark_steps`) is not
run; its stored results are read.
"""
from __future__ import annotations

from paper.supplement import (
    closed_loop_speed,
    computational_cost,
    counterexamples,
    driving_charging_rules,
    junction_delay,
    reference_sets,
    sampled_scenarios,
    series_shift,
    service_discipline,
    settings,
    soc_discretization,
    soc_resolution,
    soc_variation,
    soc_variation_micro,
    station_accuracy,
    station_timing,
)
from paper.supplement.report import show

SCRIPTS = (counterexamples, soc_variation, sampled_scenarios, soc_variation_micro,
           station_accuracy, station_timing, reference_sets, soc_resolution, settings,
           series_shift, driving_charging_rules, junction_delay, soc_discretization,
           service_discipline, computational_cost, closed_loop_speed)


def main() -> None:
    checks = []
    for script in SCRIPTS:
        checks += script.main()
    print("\n" + "=" * 60)
    show("all supplement checks, paper vs recomputed", checks, only_differences=True)


if __name__ == "__main__":
    main()
