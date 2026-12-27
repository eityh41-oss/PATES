# Reference methods

The two methods PATES is compared with: SUMO simulation and TAP-UE assignment.
Run everything from the repository root. The data are read from `paper/data`
(or `PATES_PAPER_DATA`).

## SUMO (`sumo/`)

SUMO moves the vehicles. A vehicle that needs charge is removed from the
network, queued and charged by an external station model (first come, first
served, whole vehicles, 12-s steps) and inserted again on the next edge, so
charging queues never block the road. SUMO runs with 1-s steps, without
internal links and with `--time-to-teleport -1`.

Scenario runs (the 200 scenarios):

    python -m paper.baselines.sumo.run --scenario fine528-v2-05-03 --mode micro --out OUT
    python -m paper.baselines.sumo.run --scenario fine528-v2-05-03 --mode meso --out OUT

SOC falls with `xi(v)` at each vehicle's own speed. When a vehicle passes the
downstream end of its charging edge, its SOC on a 300-bin grid decides whether
it charges. SUMO can still teleport a vehicle after a collision; the run then
stops with an error. The 39 microscopic runs in `reference/sumo_micro_teleport`
were made with `--allow-teleports`. `reference/sumo_micro_status.csv` lists the
outcome of every microscopic run.

Fleet-size study (System II, 10k to 100k vehicles):

    python -m paper.baselines.sumo.fleet --fleet 10000 --mode micro --out OUT

This study uses a different rule: the charging need follows from the distance
driven up to the charging edge, the vehicle leaves the road when it reaches that
edge, and SUMO is driven through TraCI (the measured wall time includes this).
Microscopic runs of 20k and more need `--allow-teleports`. The paper stopped
mesoscopic runs after 3,600 s of wall time and microscopic runs after 14,400 s
(`--wall-cap-s`), and read the time to 30 h of simulated time from the progress
lines. `--link-data` also writes SUMO edge data every 300 s, from which link
flows are counted (about 100 MB or more per run). Wall times depend on the
machine and its load.

Requirements: SUMO 1.27.1 with `libsumo` (scenario runs) and `traci` (fleet
study), for example `pip install eclipse-sumo==1.27.1 libsumo==1.27.1
traci==1.27.1`. SUMO is distributed under the Eclipse Public License 2.0.
Other SUMO versions may give different trajectories.

A scenario takes about 1 to 4 minutes on one core; the 10k fleet run about 5 to
10 minutes.

## TAP-UE (`tap_ue/`)

For each departure hour, a static user equilibrium (BPR link delays) with the
threshold charging rule: every demand class is a group of vehicles with the same
origin, destination, initial SOC and designated station. A vehicle must pass its
station, may detour to it, and charges there if it arrives below the trigger
SOC. Link energy is fixed at `xi` of the free-flow speed. Station power is path
flow times charging energy per vehicle; vehicle arrival times within the hour
are not modelled.

    python -m paper.baselines.tap_ue.run --scenario fine528-v2-05-03 --workers 8 --out OUT

It is solved by column generation: a Gurobi master problem, and path pricing by
exact shortest walks with a mixed-integer program as fallback. The base solver
was written by Tao Qian.

Requirements: `gurobipy` with a licence (the size of these problems exceeds the
free restricted licence). Gurobi is commercial
software; academic licences are available from its vendor.

The demand of each scenario is in `baselines/demand/<id>.csv.gz` (`hour, origin,
destination, initial_soc, station_link_id, vehicles`; origin and destination are
node ids of `road.json`), and the station nodes (System I) or station links
(System II) in `baselines/demand/stations_system<1|2>.csv`. It is the demand
before assignment: unlike `scenarios/<id>/vehicles.csv.gz`, which holds the
assigned paths that PATES and SUMO share, it includes the trips whose assigned
path is empty. One hour solves in a few seconds; a whole day of one scenario takes
about one minute with 8 workers.

## Data sources and licences

* **Road networks** (`networks/system1.net.xml.gz`, `system2.net.xml.gz`, with
  link-to-edge tables). Both are derived from the Nanjing case of
  [V2Sim](https://github.com/hesl-seu/v2sim) (BSD 3-Clause), whose SUMO network
  was built from OpenStreetMap. **Map data (c) OpenStreetMap contributors**,
  available under the Open Database License (ODbL); the derived networks are
  offered under the same licence.
  * System I is an aggregated corridor network: 180 nodes and 435 directed
    links, with lengths, speeds and lane counts taken from the underlying roads.
    It is not a subset of the original edges.
  * System II is an arterial subnetwork of the original: 1,099 nodes and 1,618
    links, each link a chain of original edges.
* **Charging stations.** Both systems group fast-charging stations of the same
  V2Sim case (312 stations) into the clusters used here: 30 in System I and 71
  in System II. Plug numbers, plug power, outages and all demand, initial SOC
  and vehicle data are synthetic scenario settings, not measurements.
