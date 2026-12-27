# PATES reproducibility

## Installation and closed-loop smoke test

```bash
pip install -e ".[dev]"

pates-run \
  --config config/examples/pates_closed_loop.yaml \
  --stations config/examples/pates_closed_loop_stations.json \
  --scenario closed_loop_demo \
  --backend cpu \
  --steps 180 \
  --drain-steps 180 \
  --out outputs/examples/pates_closed_loop
```

Run the command in the repository root. Expected invariants:

- output schema `pates/closed_loop_run/v2`, `pates_version` 1.0.0;
- station rule `proportional_service_fluid_pool`;
- peak queue 106.57 vehicle equivalents (`station.peak_queue_veh`);
- `vehicle_on_road` and `vehicle_in_station` below `1e-6` after the clearance
  period, and `station.censored` is `false`;
- `|conservation.vehicle_residual| < 1e-8` and
  `|conservation.energy_rel_residual| < 1e-10`.

For the device-resident GPU implementation, install a CUDA build of PyTorch and
replace `--backend cpu` with `--backend cuda-graph --device cuda:0`. The station
load then agrees with the CPU run to floating-point rounding (about 1e-11 kW on
this example); the energy ledger is reported as `null` on GPU backends.

## Tests and release artifacts

```bash
pytest -q
python -m build
python -m twine check dist/*
```

The test suite includes stored regression cases (`tests/data/expected/`) that
must be reproduced bit for bit on the CPU backend. CUDA tests are skipped when
PyTorch or a CUDA device is missing. The CPU implementation and the packaged
example need neither a GPU nor any traffic simulator.

## Multi-scenario execution

Create a CSV manifest with unique `scenario_id`, `config`, `stations`, and
optional `scenario`, `steps` and `drain_steps` columns (relative paths are
resolved against the manifest's directory). Independent scenarios can then be
assigned to separate GPUs:

```bash
python scripts/run_pates_campaign.py \
  --manifest campaign.csv \
  --backend cuda-graph \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 \
  --out outputs/campaign
```

Each scenario produces its own self-contained result bundle, and the campaign
root receives `campaign_summary.json`.

The scenarios, reference methods and figure scripts of the paper are in
[`paper/`](paper); see [`paper/README.md`](paper/README.md).

## Consistency with the manuscript

All 200 scenarios of the paper (100 on each road network) were rerun with this
package at the paper's settings: 60 SOC bins, a 12 s step and junction turn
delays. The runs were compared with the archived results behind the manuscript.
Station power agreed to within 1e-9 kW and vehicle arrivals to within 1e-11
vehicles at every station and step.

## Hardware interpretation

CPU and GPU wall times are hardware-specific engineering measurements. The
manuscript therefore uses cross-hardware curves to compare demand sensitivity,
not to claim an architecture-neutral algorithmic speedup. Multi-GPU results
measure independent-scenario throughput rather than single-scenario latency.

The closed-loop times in the manuscript (76.9 s for 9,000 steps on an idle
A100-SXM4-80GB, median of three runs per fleet size) cover graph capture,
warm-up and execution, with the per-station series recorded. Model construction
and output writing are not included. This is what `wall_time_s` in `summary.json`
reports. Recording the station series adds about 21 % on that case; the earlier
multi-GPU throughput test was run without it. To switch the series off:

```bash
pates-run \
  --config <road config> \
  --stations <station config> \
  --scenario <scenario> \
  --backend cuda-graph \
  --device cuda:0 \
  --steps <steps> \
  --drain-steps <drain steps> \
  --no-station-series \
  --out <output directory>
```

(`record_stations=False` in Python; `--no-station-series` is also accepted by
`scripts/run_pates_campaign.py`.) The `station` and `conservation` totals in
`summary.json` are the same with and without the series; `per_station.npz`
then keeps only `station_ids`, `plugs` and `epoch_s`, and `per_station` in the
summary is `null`.
