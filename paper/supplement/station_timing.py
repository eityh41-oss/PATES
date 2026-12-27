"""Table tab:timing and "Station Energy Timing and Reference Variability".

All quantities use the first 24 h. S15 is the 15-min station wMAPE, Q the
station total error, and W the Wasserstein-1 distance between the normalised
cumulative energy curves of each station, weighted by reference energy.
Inputs: ``supplement/timing/`` (1-min station power and arrivals),
``supplement/station_arrival_times.csv``, ``supplement/seed_runs_status.csv`` and
``reference/tap_ue/``.
W is integrated on 1-min means; the original calculation used the 12-s series.
"""
from __future__ import annotations

from collections import Counter
from functools import cache

import numpy as np

from paper.common.paths import data_file, system_of
from paper.common.series import window_means, wmape
from paper.supplement import inputs
from paper.supplement.report import Check, check_row, show

SEEDS = (23424, 23425)


def load_scenario(sid: str) -> dict[str, np.ndarray]:
    with np.load(data_file("supplement", "timing", f"{sid}.npz")) as z:
        out = {k: np.asarray(z[k], float) for k in z.files}
    hourly, _ = inputs.tap_ue(sid)
    out["tap_ue_load_kw"] = np.repeat(hourly, 60, axis=1)
    return out


def station_wmape(model: np.ndarray, ref: np.ndarray, window_min: int = 15) -> float:
    return 100 * wmape(window_means(model, 60, 60 * window_min),
                       window_means(ref, 60, 60 * window_min))


def amount_and_timing(model: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """S15 (%), Q (%), W (min) and the reference energy share left out of W."""
    e_model, e_ref = model.sum(axis=1), ref.sum(axis=1)
    both = (e_model > 0) & (e_ref > 0)
    curve_model = np.cumsum(model[both], axis=1) / e_model[both, None]
    curve_ref = np.cumsum(ref[both], axis=1) / e_ref[both, None]
    distance = np.abs(curve_model - curve_ref).sum(axis=1)  # minutes
    weight = e_ref[both] / e_ref[both].sum()
    return {"S15": station_wmape(model, ref),
            "Q": float(100 * np.abs(e_model - e_ref).sum() / e_ref.sum()),
            "W": float((weight * distance).sum()),
            "excluded": float(e_ref[~both].sum() / e_ref.sum())}


def arrival_lags(sid: str, arrivals: np.ndarray) -> tuple[float, float]:
    """Mean arrival time of PATES minus reference: signed and absolute (min).

    Station means come from the 12-s series and are averaged with the number of
    reference arrivals as weight.
    """
    rows = arrival_times()[sid]
    model, truth = rows[:, 0], rows[:, 1]
    used = ~np.isnan(model) & ~np.isnan(truth)
    lag = model[used] - truth[used]
    weight = arrivals[used]
    return (float((lag * weight).sum() / weight.sum()),
            float((np.abs(lag) * weight).sum() / weight.sum()))


@cache
def arrival_times() -> dict[str, np.ndarray]:
    """``scenario -> [S, 2]`` mean arrival minute of PATES and microscopic SUMO."""
    rows: dict[str, list] = {}
    for r in inputs.read_csv("supplement", "station_arrival_times.csv"):
        rows.setdefault(r["scenario_id"], []).append(
            (float(r["pates_mean_arrival_min"]), float(r["sumo_micro_mean_arrival_min"])))
    return {sid: np.array(v) for sid, v in rows.items()}


def shift(row: np.ndarray, minutes: int) -> np.ndarray:
    """Delay a series by whole minutes, padding with zeros."""
    out = np.zeros_like(row)
    if minutes >= 0:
        out[minutes:] = row[:row.size - minutes]
    else:
        out[:minutes] = row[-minutes:]
    return out


def best_offset_wmape(model: np.ndarray, ref: np.ndarray) -> float:
    """S15 after shifting each station by its best offset within 15 min."""
    truth = window_means(ref, 60, 900)
    shifted = model.copy()
    for i in np.flatnonzero(ref.sum(axis=1) > 0):
        candidates = [shift(model[i], k) for k in range(-15, 16)]
        shifted[i] = min(candidates,
                         key=lambda c: np.abs(window_means(c, 60, 900)[0] - truth[i]).sum())
    return station_wmape(shifted, ref)


def diagnostics(sid: str, data: dict) -> dict:
    """Per-scenario quantities of the text, and per-station error against count."""
    model, ref = data["pates_load_kw"], data["sumo_micro_load_kw"]
    energy_model, energy_ref = model.sum(axis=1), ref.sum(axis=1)
    scale = np.where(energy_model > 0, energy_ref / np.maximum(energy_model, 1e-12), 0)
    signed, absolute = arrival_lags(sid, data["sumo_micro_arrivals_veh"].sum(axis=1))
    served = energy_ref > 0
    a, b = window_means(model, 60, 900), window_means(ref, 60, 900)
    error = np.abs(a - b).sum(axis=1)[served] / b.sum(axis=1)[served]
    return {"rescaled": station_wmape(model * scale[:, None], ref),
            "signed_lag": signed, "absolute_lag": absolute,
            "best_offset": best_offset_wmape(model, ref),
            "station_error": error,
            "arrivals_per_15min": data["sumo_micro_arrivals_veh"].sum(axis=1)[served] / 96}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation with mean ranks for ties."""
    def ranks(x):
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def all_runs() -> tuple[dict, dict]:
    metrics, extra = {}, {}
    for sid in inputs.scenarios_with_output():
        data = load_scenario(sid)
        ref = data["sumo_micro_load_kw"]
        for model in ("pates", "sumo_meso", "tap_ue"):
            metrics[sid, model] = amount_and_timing(data[f"{model}_load_kw"], ref)
        extra[sid] = diagnostics(sid, data)
    return metrics, extra


def seed_pairs() -> list[dict]:
    """One entry per valid rerun: the rerun, PATES and mesoscopic SUMO against seed 1."""
    pairs = []
    for row in inputs.read_csv("supplement", "seed_runs_status.csv"):
        if row["valid"] != "1":
            continue
        sid = row["scenario_id"]
        data = load_scenario(sid)
        with np.load(data_file("supplement", "timing", f"{sid}_seed{row['seed']}.npz")) as z:
            rerun = np.asarray(z["load_kw"], float)
        ref = data["sumo_micro_load_kw"]
        pairs.append({"scenario": sid, "system": system_of(sid),
                      "New seed": amount_and_timing(rerun, ref),
                      "PATES": amount_and_timing(data["pates_load_kw"], ref),
                      "Meso": amount_and_timing(data["sumo_meso_load_kw"], ref)})
    return pairs


def median_of(metrics: dict, model: str, system: str, key: str) -> float:
    return float(np.median([m[key] for (s, name), m in metrics.items()
                            if name == model and system_of(s) == system]))


def table_checks(metrics: dict, pairs: list[dict]) -> list[Check]:
    checks = []
    for label, model, paper in (("PATES", "pates", (14.87, 1.61, 4.55, 17.68, 1.37, 5.18)),
                                ("Meso", "sumo_meso", (1.44, 0.94, 1.97, 5.31, 2.25, 4.48)),
                                ("TAP-UE", "tap_ue", (34.30, 1.24, 14.82, 47.53, 5.96, 21.82))):
        row = [median_of(metrics, model, s, k) for s in ("I", "II") for k in ("S15", "Q", "W")]
        checks += check_row(f"all runs, {label}", paper, row)
    for label, paper in (("New seed", (4.15, 0.89, 4.45, 6.06, 1.37, 6.87)),
                         ("PATES", (20.90, 2.09, 6.48, 18.08, 2.79, 7.32)),
                         ("Meso", (2.08, 1.28, 2.78, 7.18, 4.66, 7.28))):
        row = [np.median([p[label][k] for p in pairs if p["system"] == s])
               for s in ("I", "II") for k in ("S15", "Q", "W")]
        checks += check_row(f"seed test, {label}", paper, row)
    return checks


def seed_checks(pairs: list[dict]) -> list[Check]:
    outcomes = Counter(r["outcome"] for r in
                       inputs.read_csv("supplement", "seed_runs_status.csv"))
    checks = [Check("new runs", 40, sum(outcomes.values()), 0),
              Check("valid new runs", 32, len(pairs), 0),
              Check("stopped by teleports", 6, outcomes["aborted_teleport_guard"], 0)]
    for system, n_pairs, ratio in (("I", 18, 4.3), ("II", 14, 3.7)):
        mine = [p for p in pairs if p["system"] == system]
        checks.append(Check(f"valid pairs, System {system}", n_pairs, len(mine), 0))
        ratios = []
        for sid in sorted({p["scenario"] for p in mine}):
            runs = [p for p in mine if p["scenario"] == sid]
            ratios.append(np.mean([p["PATES"]["S15"] for p in runs])
                          / np.mean([p["New seed"]["S15"] for p in runs]))
        checks.append(Check(f"S15 ratio PATES/seed, System {system}", ratio,
                            float(np.median(ratios)), 1))
    return checks


def diagnostic_checks(metrics: dict, extra: dict) -> list[Check]:
    checks = []
    for system, rescaled, signed, absolute in (("I", 14.82, 0.03, 3.35), ("II", 17.70, 0.68, 3.99)):
        rows = [v for s, v in extra.items() if system_of(s) == system]

        def median(key, rows=rows):
            return float(np.median([r[key] for r in rows]))

        checks += [Check(f"rescaled S15, System {system}", rescaled, median("rescaled")),
                   Check(f"signed arrival lag, System {system}", signed, median("signed_lag")),
                   Check(f"absolute arrival lag, System {system}", absolute,
                         median("absolute_lag")),
                   Check(f"gain of best offset (points), System {system}", 0.6,
                         median_of(metrics, "pates", system, "S15") - median("best_offset"),
                         1, "<=")]
    rho = spearman(np.concatenate([v["arrivals_per_15min"] for v in extra.values()]),
                   np.concatenate([v["station_error"] for v in extra.values()]))
    excluded = max(np.mean([m["excluded"] for (s, name), m in metrics.items()
                            if name == model and system_of(s) == system])
                   for model in ("pates", "sumo_meso", "tap_ue") for system in ("I", "II"))
    return [*checks,
            Check("Spearman rho, error vs arrivals", -0.79, rho),
            Check("energy share left out of W (%)", 0.3, 100 * excluded, 1, "<=")]


def main() -> list[Check]:
    metrics, extra = all_runs()
    pairs = seed_pairs()
    checks = table_checks(metrics, pairs) + seed_checks(pairs) + diagnostic_checks(metrics, extra)
    show("tab:timing and text", checks, only_differences=True)
    return checks


if __name__ == "__main__":
    main()
