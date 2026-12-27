"""Table I: wMAPE, energy error and undervoltage detection of PATES, PATES-I and PATES-M.

Accuracy columns use the two representative scenarios: ``results/pates``,
``main_text/variants`` (5-min station means of PATES-I and PATES-M) and
``reference/sumo_micro``. Miss and FA come from the synthetic feeders of System II
(``paper.feeders.detection``). Run as ``python -m paper.main_text.table1``.
"""
from __future__ import annotations

import csv

from paper.common.paths import REPRESENTATIVE, data_file, output_file
from paper.common.report import Report
from paper.common.series import energy_error, hourly_system_wmape, load_series
from paper.feeders import detection
from paper.main_text import runs

COLUMNS = ("wmape_I", "wmape_II", "energy_error_I", "energy_error_II", "miss", "false_alarm")
PAPER = {
    "PATES": ("1.33", "0.99", "-0.07", "-0.14", "0.227", "0.192"),
    "PATES-I": ("22.09", "30.10", "-22.17", "-30.10", "0.441", "0.126"),
    "PATES-M": ("1.31", "0.99", "+0.05", "-0.14", "0.227", "0.192"),
}


def model_series(model: str, scenario: str):
    if model == "PATES":
        return runs.pates(scenario)
    return load_series(data_file("main_text", "variants", f"{scenario}_{model}.npz"))


def rows() -> dict[str, tuple]:
    feeders = detection.select("II")
    table = {}
    for model in PAPER:
        wmape, error = [], []
        for scenario in REPRESENTATIVE.values():
            ref_kw, ref_epoch = runs.sumo(scenario)
            load, epoch = model_series(model, scenario)
            wmape.append(f"{100 * hourly_system_wmape(load, epoch, ref_kw, ref_epoch):.2f}")
            error.append(f"{100 * energy_error(load, epoch, ref_kw, ref_epoch):+.2f}")
        table[model] = (*wmape, *error, f"{feeders[model]['miss_rate']:.3f}",
                        f"{feeders[model]['false_alarm_share']:.3f}")
    return table


def main() -> list[Report]:
    table = rows()
    with open(output_file("main_text", "table1.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *COLUMNS])
        writer.writerows([model, *values] for model, values in table.items())
    report = Report("Table I")
    for model, paper in PAPER.items():
        for column, a, b in zip(COLUMNS, paper, table[model], strict=True):
            report.add(f"{model} {column}", a, b)
    base = detection.select("II")
    report.add("TAP-UE miss", "0.498", f"{base['TAP-UE']['miss_rate']:.3f}")
    report.add("TAP-UE false_alarm", "0.345", f"{base['TAP-UE']['false_alarm_share']:.3f}")
    report.add("PATES-I energy underestimate, representative (%)", "22-30",
               f"{-float(table['PATES-I'][2]):.0f}-{-float(table['PATES-I'][3]):.0f}")
    return [report.finish("table1")]


if __name__ == "__main__":
    main()
