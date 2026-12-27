# Changelog

## 1.0.0 — 2026-12-27

Reissue of 1.0.0 with the model used for the revised paper.

- Junction turn delays (`network.turn_delays`) on every backend, and
  `turn_delays_from_sumo_net`, which computes them from a SUMO network and
  refuses a link-to-edge mapping whose lengths do not match.
- Optional model switches, all off by default and supported on every
  backend: on-road state projections for diagnostic comparisons
  (`numerics.state_projection`: `independent`, `mean`), a fixed reference
  speed for the energy model (`energy_speed_mode: fixed`), a station diversion
  rule that charges every vehicle below the target SOC
  (`service.diversion_rule: all_below_target`), and per-path arrival SOC
  distributions built from per-vehicle SOC files. The first three have
  `pates-run` options (`--state-projection`, `--energy-speed-mode`,
  `--energy-speed-ref-kmh`, `--diversion-rule`, `--charge-to-full`).
- Scenario input files may be gzip-compressed and are looked up next to the road
  file first.
- CUDA graphs are captured on a stream of the run's own device, which fixes runs
  on a device other than the default one.
- `paper/`: the code behind the figures and tables of the paper and its
  supplementary material, with the SUMO and TAP-UE reference methods.
- Updated supplementary material.
- The README describes the microscopic SUMO reference of the revised paper.

Without the new settings, results are bit-for-bit those of the first issue.

## 1.0.0, first issue — 2026-11-26

Initial public release.

- PATES closed-loop model: path-link-energy cohorts on a link-queue road
  network with a fundamental diagram (triangular by default), a
  speed-dependent energy polynomial, proportional-service fluid charging
  stations and downstream-constrained road re-entry.
- Three backends: `cpu` (NumPy), `cuda` (PyTorch, eager) and `cuda-graph`
  (captured CUDA graph), with the same output bundle on each.
- Versioned, strictly validated road and station configuration
  (`pates/station_config/v2`), with clear errors for malformed inputs.
- Self-contained result bundle: `summary.json` with the vehicle and energy
  ledgers and station totals, and `per_station.npz` with per-station load,
  arrival and queue curves; `record_stations=False` skips the curves.
- Optional per-link time series (`per_link.npz`: vehicles, speed, outflow)
  via `record_links=True`.
- `pates.reporting`: window averages, nodal load and reactive power.
- `pates-run` command line (also `python -m pates`) and the `PATESEnv` and
  `run_pates` Python API, with packaged example inputs.
- `pates-app`, a local browser app for running the model and inspecting and
  downloading the results.
- `scripts/run_pates_campaign.py` for running independent scenarios across
  devices.
- Tests for the station service, the closed loop, input validation, GPU
  backends and stored regression cases.
