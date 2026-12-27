# PATES

PATES is the open-source implementation of the **path-aware traffic-energy
state model** with closed-loop charging stations. It advances, in one time step:

- vehicle cohorts indexed by path, road link and state-of-charge (SOC) bin;
- road sending/receiving constraints along each path, with optional junction
  turn delays;
- driving-energy consumption, which moves cohorts to lower SOC bins;
- diversion of low-SOC cohorts into stations and a station-level
  proportional-service fluid waiting pool;
- charging service with completion calendars; and
- re-entry of charged vehicles into the road, limited by downstream supply.

The solver stores only the path-link cells that a path actually traverses.
The GPU backends keep the whole recurrence on one CUDA device; `cuda-graph`
captures the complete fixed-shape road-station-re-entry step and replays it.

> Distribution: **`pates`** · import name: **`pates`** · version: **1.0.0** ·
> Python ≥ 3.10

## Installation

CPU implementation (NumPy only):

```bash
pip install pates            # or, from a clone: pip install -e .
```

GPU implementation:

```bash
pip install "pates[gpu]"     # or, from a clone: pip install -e ".[gpu]"
```

PyTorch CUDA wheels are platform-specific. If necessary, install the PyTorch
build for the local CUDA runtime first.

## Quick start

A compact two-route example ships with the package. It exercises station
diversion, proportional service, charging and road re-entry, then runs a
zero-demand clearance period so the road and the station empty.

From a clone of the repository (run in the repository root):

```bash
pates-run \
  --config config/examples/pates_closed_loop.yaml \
  --stations config/examples/pates_closed_loop_stations.json \
  --scenario closed_loop_demo \
  --backend cpu \
  --steps 180 \
  --drain-steps 180 \
  --out outputs/examples/pates_closed_loop
```

From an installed wheel, the same files are available as package data:

```python
from importlib import resources
import pates

ex = resources.files("pates") / "examples"
summary = pates.run_pates(
    ex / "pates_closed_loop.yaml",
    ex / "pates_closed_loop_stations.json",
    "outputs/examples/pates_closed_loop",
    scenario="closed_loop_demo",
    steps=180,
    drain_steps=180,
)
```

On a CUDA GPU, replace `--backend cpu` with `--backend cuda-graph --device cuda:0`
(or `--backend cuda` for eager execution). `python -m pates` is equivalent to
`pates-run`.

## Python API

```python
from pates import run_pates

summary = run_pates(
    "config/examples/pates_closed_loop.yaml",
    "config/examples/pates_closed_loop_stations.json",
    "outputs/examples/pates_closed_loop",
    scenario="closed_loop_demo",
    backend="cpu",
    steps=180,
    drain_steps=180,
)

print(summary["station_rule"])
print(summary["station"]["peak_queue_veh"])
print(summary["conservation"]["vehicle_residual"])
```

Add `record_links=True` to also write per-link time series (`per_link.npz`):

```python
summary = run_pates("config/examples/pates_closed_loop.yaml",
                    "config/examples/pates_closed_loop_stations.json",
                    "outputs/examples/pates_links", record_links=True, link_interval_s=300)
```

For stepwise control, build the environment directly. `PATESEnv` accepts a file
path or a mapping for both configurations:

```python
from pates import PATESEnv

env = PATESEnv("config/examples/pates_closed_loop.yaml", "closed_loop_demo")
env.arm_stations("config/examples/pates_closed_loop_stations.json", backend="cpu")
env.reset()

for _ in range(180):
    env.step()

report = env.pates_report()
```

`arm_stations` must be followed by `reset()`; `step()` raises `RuntimeError`
otherwise. The public package exposes only the closed-loop PATES model and the
helpers in `pates.reporting`.

## Backends

| | `cpu` | `cuda` | `cuda-graph` |
|---|---|---|---|
| Road and stations | NumPy | PyTorch, eager, one device | PyTorch, captured CUDA graph |
| Vehicle ledger (`conservation.vehicle_*`) | yes | yes | yes |
| Energy ledger (`conservation.energy_*`) | yes | `null` | `null` |
| `incident` in the scenario | yes | yes | not supported (error) |
| Output bundle | same files and keys | same | same |

All backends implement the same model, state layout and station rule. On the
example, the GPU station load agrees with the CPU to about 1e-11 kW; `cuda`
and `cuda-graph` give identical results. GPU runs use float64.

`run_pates` with a GPU backend keeps the road and the stations on the device.
`PATESEnv.arm_stations(backend="cuda" | "cuda-graph")` is a mixed mode: the road
still advances in NumPy inside `PATESEnv`, only the station pool runs on the
GPU, and the state is copied between host and device every step.

## Road configuration

The road file (YAML or JSON) has `energy`, `numerics`, `fd_default`,
`observables` and `scenarios` blocks; see the example. Each scenario defines
`links`, `paths` (contiguous link sequences with route proportions) and
`arrivals` (veh/h on each path's first link). At the public entry:

- the sparse state layout is always used (`numerics.state_layout: dense` is an
  error);
- only `numerics.boundary_mode: deplete` is accepted: vehicles that reach an
  empty battery leave the network and are counted in `vehicle_depleted`;
- scenario blocks named `charging`, `charging_links`, `rescue` or
  `charging_stations` are rejected; stations are configured only through the
  station file;
- paths must be contiguous and use known links, every path's first link needs
  an `arrivals` entry, and an origin link must not also be entered from
  upstream;
- each link uses the fundamental diagram of `fd_default` (or its own `vf`,
  `capacity`, `kj` and optional `kc`). Without `kc` the critical density is
  `capacity / vf`, a triangular diagram. A `kc` with `vf * kc != capacity` gives
  a trapezoid: flow stays at capacity between `capacity / vf` and `kc`, and the
  congestion wave speed is `capacity / (kj - kc)`;
- `network.nodes` may give plotting coordinates `{node_id: [x, y]}`. The
  model does not use them; if present, every node used by a link needs two
  finite numbers. They are kept in `config_resolved.json`;
- `network.turn_delays` may give junction turn delays, see
  [Turn delays](#turn-delays);
- input files named in a scenario (`file`, `vehicle_soc_file`,
  `vehicle_path_file`) may be gzip-compressed (`.gz`). A relative name is looked
  up next to the road file first, then in the working directory;
- link speeds above `energy.v_valid_max_kmh` give a warning, because the
  energy polynomial is extrapolated above its fitted range;
- unknown top-level keys are ignored.

### Turn delays

A vehicle that turns at a junction brakes and accelerates again. The optional
list `network.turn_delays` adds this lost time per movement:

```yaml
network:
  turn_delays:
    - {from: l1, to: l2, delay_s: 5.4}   # seconds; movements not listed have none
```

With the free-flow travel time `tau = length / vf` of link `a` and a delay `d`
for the movement `a -> b`, the free-flow part of the sending demand of that
movement is multiplied by `tau / (tau + d)` before the capacity limit. The mean
free-flow residence time on `a` becomes `tau + d`; capacity and receiving supply
do not change. The delay adds time but no distance: the consumption rate is
reduced so that energy per vehicle-km stays the same, and `speed_kmh` in
`per_link.npz` includes the delay. Vehicles that leave the network or enter a
station have no delay. Without `turn_delays`, or with all delays zero, results
are bit-for-bit those of the model without delays. All backends support it.

`turn_delays_from_sumo_net` computes the delays from the geometry of a SUMO
network, `max(0, v_a - v_e) / 2 * (1 / decel + 1 / accel)`, where `v_a` is the
speed limit of the approach edge and `v_e` the speed of the internal junction
lane; acceleration and deceleration default to SUMO's passenger-car values (2.6
and 4.5 m/s^2). It refuses a link-to-edge mapping whose lengths do not match:

```python
from pates import turn_delays_from_sumo_net

cfg["scenarios"]["s"]["network"]["turn_delays"] = turn_delays_from_sumo_net(
    "net.net.xml", cfg["scenarios"]["s"]["network"]["links"],
    edge_of_link={"l1": "sumo_edge_7", "l2": "sumo_edge_9"})
```

The paper uses these delays in all its main results. Its System I network has no
internal junction lanes, so only System II is affected.

## Interactive app

`pates-app` runs PATES from a local web page: choose or upload inputs, edit the
main parameters, run the model and inspect or download the charging-load results.
It uses only the standard library and the package's own dependencies and works
offline.

```bash
pip install -e .
pates-app                       # opens http://127.0.0.1:8765/ in the browser
pates-app --port 0 --no-browser # pick a free port and only print the address
```

Options: `--host` (default `127.0.0.1`), `--port` (default `8765`; `0` picks a
free port), `--workdir` (where run bundles are written; default a new temporary
directory) and `--no-browser`. `python -m pates.app` is equivalent.

Inputs:

- the packaged closed-loop example (`pates/examples`), or your own road/demand
  configuration (`.yaml`, `.yml` or `.json`) and station file (any schema
  `run_pates` reads, see [Station configuration](#station-configuration));
- scenario, simulation and drain steps, time step, energy bins and backend
  (`cuda` and `cuda-graph` are offered only when PyTorch sees a CUDA device);
- a demand multiplier, a plug multiplier and the station service parameters
  (power per plug, battery capacity, trigger and target SOC, efficiency).

Outputs:

- headline figures: charging energy drawn, peak network load and its time, peak
  queue, arrivals to charge, the vehicle-conservation residual, demand still
  waiting at origins, clipped vehicle mass (if any) and run time;
- charging-load, queue and arrival curves for the network total and each station;
- a network map with a time slider: stations show plug occupancy and queue, and
  links are coloured by occupancy, speed or flow from `per_link.npz` (the app
  runs with `record_links=True`). Node positions come from the optional
  `network.nodes: {id: [x, y]}` key (planar or longitude/latitude); without it,
  networks of up to 300 nodes get a schematic layout;
- a sortable per-station table;
- downloads of `summary.json`, `per_station.npz`, `per_link.npz`,
  `station_load.csv`, `station_summary.csv` and the whole result bundle as
  `bundle.zip`.

The server listens on the local machine only by default and has no
authentication; the model runs on your computer and the data does not leave it.
Do not expose it to a network with `--host`.

## Station configuration

The station file has a strict, versioned schema:

```json
{
  "schema": "pates/station_config/v2",
  "stations": [
    {"station_index": 0, "station_id": "central_fcs", "plugs": 10}
  ],
  "paths": [
    {"path_id": "routeA", "charge_link_id": "l3", "station_index": 0}
  ],
  "service": {
    "trigger_soc": 0.5,
    "target_soc": 0.8,
    "battery_kwh": 60.0,
    "plug_power_kw": 150.0,
    "efficiency": 0.95
  }
}
```

- Unknown keys are rejected at every level; `service.diversion_rule` is the
  only optional service key. `station_index` values must be
  `0..S-1`. `station_id` is optional (default: the index as a string) and is
  written to `summary.json` and `per_station.npz` as `station_ids`.
- Plug counts may be fractional (for example after `plug_scale`); they are
  rounded to integers by the largest-remainder rule, so the rounded total equals
  the rounded scaled total. Every station must keep at least one plug.
- `charge_link_id` is the link at which a cohort leaves the road. It must be on
  the path and must not be the path's last link. After service the charged
  mass enters the path's successor link. Through traffic is placed first;
  charged mass receives only the remaining downstream supply.
- A cohort diverts when its SOC bin centre is strictly below `trigger_soc`
  (the default `diversion_rule`; see [Model switches](#model-switches)).
  Arrival and target SOC map to the bin that contains them,
  `clip(floor(soc * B + 1e-9), 0, B - 1)`, and charged vehicles are released at
  that bin's centre. For example, `target_soc: 0.8` is released at 0.8125 with
  `B = 40` and at 0.8083 with `B = 60`. The release bin centre must not be
  below `trigger_soc`.

The waiting state is a fixed `[station path, SOC bin]` fluid pool. When plugs
are scarce, service is allocated in proportion to waiting mass. No
vehicle-level queue is stored.

## Model switches

The model has a few optional settings beyond the default configuration. The
defaults reproduce the model described above exactly, so existing inputs give
the same results bit for bit. Each setting is a key in the road or station file,
and `pates-run` has an option for each one. These options write the key into
the resolved configs of the output bundle (`config_resolved.json`,
`station_config_resolved.json`), so a run's settings stay with its results.
`pates-run` options take precedence over values in the files.

| Setting | Where | Values (default first) | `pates-run` option |
|---|---|---|---|
| State projection | road: `numerics.state_projection` (global or per scenario) | `none`, `independent`, `mean` | `--state-projection` |
| Energy speed | road: scenario `energy_speed_mode`, `energy_speed_ref_kmh` | `dynamic`, `fixed`; reference speed default 40 km/h | `--energy-speed-mode`, `--energy-speed-ref-kmh` |
| Diversion rule | station: `service.diversion_rule` | `below_trigger`, `all_below_target` | `--diversion-rule` |
| Charge to full | station: `service.target_soc: 1.0` | any target in `(trigger_soc, 1]` | `--charge-to-full` |
| Turn delays | road: `network.turn_delays` | none, or a list of movements | none (road file) |
| Per-vehicle SOC | road: scenario `per_path_soc_distribution` | `vehicle_soc_file` and `vehicle_path_file` | none (input files) |

All backends (`cpu`, `cuda`, `cuda-graph`) support every setting.

**State projection.** At the end of every step, after diversion, re-entry,
origin injection and the non-negativity clamp, the on-road
`[(link, path), SOC bin]` state is replaced by a coarser one:

- `independent` keeps every row's vehicle count and every link's SOC
  distribution, and gives each path on a link that link's SOC distribution.
  The link SOC distributions, and so the battery energy on each link, are
  conserved. What is lost is which path carries which SOC.
- `mean` keeps every row's vehicle count and mean SOC only. Each row's vehicles
  go to the two SOC bins whose centres enclose its mean, split so that the
  mean is kept. Row mass and battery energy are conserved. What is lost is the
  spread of SOC within a path.

Both projections are idempotent. Origin queues and station pools are not
projected. They are approximations for diagnostic comparisons: they show how
much the joint path-SOC state matters for the station load in a given case.
They are not recommended for production use.

**Energy speed.** `dynamic` evaluates the energy-consumption rate at each
link's current fundamental-diagram speed. `fixed` evaluates it at
`energy_speed_ref_kmh` on every link and at every step, as in models that do
not couple consumption to congestion. Traffic flow is identical in both modes;
only the SOC drift changes. Use `fixed` for comparisons with such models.

**Diversion rule.** With `below_trigger`, a cohort on a station path diverts
when its SOC bin centre is below `trigger_soc`. With `all_below_target`, every
cohort on a station path that needs energy diverts, that is, every cohort whose
bin centre is below the release-bin centre, whatever `trigger_soc` is. Cohorts at
or above the release bin are not diverted under either rule, because diverting
them would occupy a plug for the one-epoch minimum and return them at a lower
SOC. `all_below_target` represents a policy in which every vehicle
routed past a station charges there. It is for comparison with models that make
this assumption.

**Charge to full.** `target_soc: 1.0` releases charged vehicles at the centre
of the highest SOC bin, `1 - 1/(2B)`; `--charge-to-full` sets this value in the
station config used for the run. It is an ordinary target SOC, not a separate
mode.

**Per-vehicle SOC.** Instead of the per-path distribution parameters in
`file`, `per_path_soc_distribution` can derive each path's arrival SOC
distribution from individual vehicles:

```yaml
per_path_soc_distribution:
  enabled: true
  vehicle_soc_file: vehicle_soc.csv.gz   # vehicle_id, initial_soc
  vehicle_path_file: vehicle_paths.csv   # vehicle_id, path_id
  path_id_prefix: ""                     # path id = prefix + path_id column
```

Each vehicle counts once, in the SOC bin whose centre is nearest its SOC; each
path's counts are normalised. Paths without vehicles keep their arrival SOC bin
(from `arrival_soc` or `per_path_arrival_soc`), and vehicles on paths outside the
scenario are skipped. Column names can
be changed with `vehicle_id_column`, `soc_column` and `path_id_column`, and
files ending in `.gz` are decompressed. Give either `file` or both vehicle
files. When every vehicle on a path has the same SOC, the result equals the
`per_path_arrival_soc` input for that SOC. The vehicle counts set only the SOC
shape of each path; the flow on each path still comes from the scenario's
arrivals.

Example:

```bash
pates-run --config road.yaml --stations stations.json --out outputs/compare \
  --energy-speed-mode fixed --diversion-rule all_below_target --charge-to-full
```

Invalid values and contradictory combinations are rejected before a run starts.
Examples are an unknown projection or rule, `--energy-speed-ref-kmh` without the
fixed mode, both `file` and vehicle files in one block, and a `discrete_pmf` with
vehicle files.

## Output bundle

Each output directory is self-contained:

```text
summary.json                    model, backend, runtime, conservation and station metrics
config_resolved.json            exact road/demand configuration
station_config_resolved.json    exact station/service configuration
per_station.npz                 per-station curves and summaries
per_link.npz                    per-link time series (only with record_links=True)
```

`summary.json` uses schema `pates/closed_loop_run/v2` and records
`pates_version`. Important fields:

- `backend`, `station_rule` (`proportional_service_fluid_pool`), `epoch_s`;
- `conservation`: `vehicle_demand`, `vehicle_injected`, `vehicle_origin_queue`,
  `vehicle_on_road`, `vehicle_in_station`, `vehicle_exited`,
  `vehicle_depleted`, `vehicle_clipped` and
  `vehicle_residual = injected - on_road - in_station - exited - depleted`;
  demand that could not enter a full origin link waits in `vehicle_origin_queue`.
  The energy ledger (`energy_*`) is computed on the CPU backend only;
- `station`: `waiting_mass`, `charging_mass`, `exit_mass`, `total_in`,
  `total_out`, `energy_delivered_kwh` (battery side), `peak_power_kw`,
  `peak_queue_veh`;
- `station_ids`, `per_station` summaries and `stations`: one entry per station
  with `index`, `id`, `plugs` (after rounding) and `charge_link_ids`, the
  links whose vehicles divert to it.

`per_station.npz` holds `[S, H]` arrays `load_kw` (grid-side power),
`arrivals_veh` and `queue_veh`, and per-station `grid_energy_kwh`, `peak_kw`,
`peak_epoch`, `peak_queue_veh`, `peak_queue_epoch`, `busy_epochs`,
`utilisation`, `utilisation_horizon`, `last_service_epoch`, `plugs`,
`station_ids` and `epoch_s`. With `record_stations=False` (CLI
`--no-station-series`) no per-station history is kept: `per_station.npz` holds
only `station_ids`, `plugs` and `epoch_s`, `per_station` in the summary is
`null`, and the `station` and `conservation` totals are unchanged.

**Timing.** Column `n` belongs to road step `n`, the interval
`[n * epoch_s, (n + 1) * epoch_s)`. `arrivals_veh[:, n]` is the mass that entered
the station during step `n`; it is admitted in the same step when plugs are
free, so `load_kw[:, n]` already includes its power. A service of `d` epochs
draws power in columns `n .. n + d - 1` (the last one possibly at partial
power) and the vehicles rejoin the road in step `n + d`. `queue_veh[:, n]` is
the waiting mass after admission.

This is one road step earlier than the convention of the accompanying paper
and of its SUMO reference, where a vehicle that arrives in
`((t - 1) * epoch_s, t * epoch_s]` is admitted at epoch `t` and draws power from
the next interval on. Arrival, admission, completion and return times are the
same under both conventions; only the station series are labelled one step
earlier. Shifting every column of the PATES series by one 12 s epoch changes the
paper's hourly load wMAPE by a median of 0.016 (System I) and 0.022 (System II)
percentage points, and by at most 0.127 over its 154 valid scenarios.

**Link series.** With `record_links=True` (CLI `--record-links`),
`per_link.npz` holds link descriptors `link_ids`, `from_node`, `to_node`,
`length_km`, `lanes`, `free_speed_kmh`, `jam_vehicles` (jam density x length x
lanes) and `capacity_vehph` (whole link), the interval length `interval_s`,
and three float32 `[L, T]` arrays:

- `vehicles`: mean over the interval's steps of the vehicles on the link at the
  end of each step;
- `speed_kmh`: mean over the interval's steps of the fundamental-diagram speed
  used to advance the link, reduced by the turn delays if there are any;
- `outflow_veh`: vehicles that left the link during the interval, including
  those that entered a station or left the network.

An interval is `k = max(1, round(link_interval_s / epoch_s))` steps; by default
(`link_interval_s=None`) `k` is the smallest value giving at most 720
intervals. Interval `j` covers steps `j*k .. (j+1)*k - 1` with the same step
indexing as `per_station.npz`; the last interval may be shorter and is averaged
over the steps it holds. Recording does not change any other output, and both
backends write the same arrays (to float32 rounding).

## Post-processing

`pates.reporting` has small NumPy helpers for grid studies:

```python
import numpy as np
from pates import nodal_load, reactive_power, window_average

z = np.load("outputs/examples/pates_closed_loop/per_station.npz")
p15 = window_average(z["load_kw"], z["epoch_s"][0], 900)   # 15-min averages
p_node = nodal_load(p15, station_to_node=[0])               # [N, T]
q_node = reactive_power(p_node, power_factor=0.95)
```

`window_average` requires the window to be a whole number of epochs and the
curve length to be a whole number of windows. `reactive_power` uses
`Q = P * tan(arccos(pf))` with `pf` in `(0, 1]`.

## Scenario campaigns

Independent scenarios can be sharded with
[`scripts/run_pates_campaign.py`](scripts/run_pates_campaign.py). Its CSV manifest
contains `scenario_id` (unique), `config`, `stations`, and optional `scenario`,
`steps` and `drain_steps` columns; relative paths are resolved against the
manifest's directory.

```bash
python scripts/run_pates_campaign.py \
  --manifest campaign.csv \
  --backend cuda-graph \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 \
  --out outputs/campaign
```

Each device runs one scenario at a time; scenarios do not exchange state.

## Model scope

- Routes and station choices are scenario inputs; PATES does not reassign
  routes online.
- Station service is a cohort-level proportional fluid approximation. The model
  targets station load and aggregate road feedback, not individual waiting-time
  distributions or vehicle trajectories.
- An `incident` scales the exit capacity of terminal links only; on other
  links it has no effect.
- With stations, the closed loop advances one scenario at a time.

## Reference methods used in the paper

The case studies compare PATES with two reference methods: a SUMO simulation coupled to an external charging-station controller, and a static traffic assignment user equilibrium with a threshold charging policy (TAP-UE).
In each of the 200 scenarios (100 per road network), the three methods share the same network, the same UE paths, the same designated charging station on each path, the same vehicle departure times and the same initial SOC classes.
The UE paths come from the TAP-UE solution. Its hourly path flows are converted into individual vehicle routes that keep each source vehicle's identifier, departure time and initial SOC, and both PATES and SUMO are run on these routes.

### SUMO reference

SUMO provides the vehicle-level reference. An external controller attached to SUMO handles the charging decision, station service and re-entry.

- The primary reference is microscopic SUMO 1.27.1 with a 1 s step and time-based teleporting disabled. Of the 200 microscopic runs, 154 drained without any teleport and are the accuracy references (94 in System I, 60 in System II). Collision teleports stopped 39 System II runs, five runs deadlocked and two failed numerically. The supplementary material reports results with these runs included.
- The same scenarios were also run in mesoscopic mode (`mesosim`). These runs serve as a cross-check. A few supplementary studies (20 sampled scenarios, hosting capacity) use the mesoscopic reference only; the supplementary material states which one is used.
- Each vehicle carries a continuous SOC that is reduced at every step by the same speed-dependent energy-consumption function used by PATES, evaluated at the vehicle's own SUMO speed.
- The charging decision is made when a vehicle leaves its designated station link. The SOC at that boundary is computed from the odometer, and the vehicle charges only if this SOC is strictly below 0.3; each vehicle charges at most once.
- A charging vehicle is removed from the road network. Its energy need is the difference between the target SOC and its boundary SOC, both evaluated on a fixed reference SOC grid whose bin edge lies on the trigger and whose release-bin centre is the target SOC (0.8083).
- Stations serve vehicles first come, first served, with the plug count from the station plan, an 84.7 kWh battery, the grid-side plug power from the scenario specification and a charging efficiency of 0.95. Service advances in 12 s epochs: full epochs at rated power, then the remaining energy within one further epoch.
- After charging, the vehicle re-enters at the start of the next link on its route, with its original vehicle type, and only when that link has room under the same downstream-supply rule as in PATES.
- Departures lie in the first 24 h. The simulation then runs until no vehicle remains on the road or at a station, and station power is recorded in 12 s epochs.

### Threshold-policy TAP-UE

TAP-UE provides the static reference. It also produces the routes shared by all three methods.

- A separate static UE is solved for each departure hour. Demand is fixed (inelastic): the number of vehicles in each class of origin-destination pair, departure hour, initial SOC and designated station.
- The UE is solved by column generation. The restricted master problem uses BPR link costs (alpha = 0.15, beta = 4) as a piecewise-linear convex objective and is solved with Gurobi. Total link capacity is the per-lane capacity multiplied by the number of lanes. The generalised cost also contains a station congestion term and a uniform charging-price term.
- Routes are decision variables, but every route must follow the legal turns of the SUMO network and pass the designated station link of its class.
- Link energy consumption is fixed at the free-flow speed, using the same energy-consumption function as PATES and SUMO, so column energies do not change across iterations.
- Charging rule: at the end of the designated station link a vehicle charges to the target SOC if its SOC is strictly below 0.3. Grid energy equals battery energy divided by the efficiency, and only the first designated station is considered.
- New columns come from an exact resource-constrained shortest-path search where it can certify optimality. Otherwise an exact mixed-integer program over link and energy states (Gurobi, zero MIP gap) is solved.
- Hourly station power is the sum over paths of the hourly path flow times the per-vehicle grid energy at that station. The model has no travel time to the station, no queueing and no charging duration, and it produces no load after 24 h.

### What differs between the methods

The three methods share demand and routes. They differ in how they represent when and how charging load forms:

- Time: TAP-UE assigns each vehicle's charging energy to its departure hour. PATES and SUMO resolve when vehicles arrive, wait and charge, at a 12 s station epoch.
- Energy: TAP-UE uses free-flow link energy. SUMO uses each vehicle's simulated speed, and PATES uses the link speed of each cohort.
- Station service: TAP-UE has no service process. SUMO uses a discrete first-come-first-served queue, and PATES uses a proportional-service fluid pool.
- Traffic: SUMO moves individual vehicles. PATES propagates path-link-energy cohorts, and TAP-UE is a static equilibrium.
- Horizon: TAP-UE covers 24 h, while PATES and SUMO run until all demand has been served. Errors against SUMO use hourly mean power over the first 24 h.

### Availability

Both reference methods are in [`paper/baselines`](paper/baselines). The PATES
package itself needs neither SUMO nor an optimisation solver.

## Reproducing the paper

[`paper/`](paper) holds the code behind the figures and tables of the paper and
its supplementary material, the runner for all PATES cases, and the reference
methods. Scenario inputs, networks and archived results are a separate download
on the release page. Start with [`paper/README.md`](paper/README.md).

## Supplementary material

[`docs/PATES_supplementary.pdf`](docs/PATES_supplementary.pdf) is the
supplementary material of the paper.

## Development

From the repository root:

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
python -m build
python -m twine check dist/*
```

CUDA tests are skipped when PyTorch or a CUDA device is missing.

## Citation and license

When using the software, cite the accompanying PATES paper and archive the exact
release identifier used for the analysis.

PATES is released under the MIT License. See [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE).
