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
root receives `campaign_summary.json`. The scripts that run the two reference
methods, the Nanjing networks and the scenario inputs are not part of this
repository.

## Consistency with the manuscript

Before release, one scenario from each of the paper's two road networks was
rerun with the public model implementation and compared with the results used
in the manuscript; the per-station load and arrival curves agreed to within 1e-9 kW
and 1e-9 vehicles.

## Hardware interpretation

CPU and GPU wall times are hardware-specific engineering measurements. The
manuscript therefore uses cross-hardware curves to compare demand sensitivity,
not to claim an architecture-neutral algorithmic speedup. Multi-GPU results
measure independent-scenario throughput rather than single-scenario latency.

The manuscript's GPU wall times were measured without per-station time
series. By default `run_pates` records `load_kw`, `arrivals_veh` and
`queue_veh` for every station and epoch, which on large station sets adds
roughly 20 % to a GPU run. To time a run as in the manuscript, switch the
series off:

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
summary is `null`. `wall_time_s` in `summary.json` covers the simulation only.
