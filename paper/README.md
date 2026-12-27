# Reproducing the paper

This directory holds the code behind the figures and tables of the PATES paper
and its supplementary material: the PATES runs, the two reference methods
(SUMO and TAP-UE), the synthetic-feeder study and the scripts that compute the
error measures and draw the figures.

You can work at three levels:

1. **Figures and tables from archived results.** No GPU, SUMO or Gurobi needed;
   takes a few minutes.
2. **PATES runs.** Needs PyTorch and one CUDA device. A scenario takes from about
   half a minute to a few minutes, depending on the network and the GPU.
3. **Reference runs.** Microscopic or mesoscopic SUMO, and TAP-UE, which needs a
   Gurobi licence. See [`baselines/README.md`](baselines/README.md).

## Data

The scenario inputs, road networks and archived results are one download,
`PATES-paper-data.tar.xz`, attached to the
[release](https://github.com/eityh41-oss/PATES/releases). Unpack it so that
`paper/data/steps.json` exists:

```bash
tar xf PATES-paper-data.tar.xz -C paper
```

Set `PATES_PAPER_DATA` to keep the data elsewhere. Results go to `paper/output`
(or `PATES_PAPER_OUTPUT`).

| Folder in `paper/data` | Content |
|---|---|
| `scenarios/<id>/` | Inputs of the 200 scenarios: road and station files, path flows, vehicle list and routes |
| `fleet/`, `hosting/`, `soc_variation/` | Inputs of the fleet-size, hosting-capacity and SOC-variation runs |
| `networks/` | The two SUMO networks and their link-to-edge tables |
| `baselines/` | Demand before route assignment, for TAP-UE |
| `reference/sumo_micro/` | Microscopic SUMO station series, the paper's main reference |
| `reference/sumo_micro_teleport/` | The 39 runs repeated with SUMO's teleport check off |
| `reference/sumo_micro_status.csv` | Outcome of all 200 microscopic runs |
| `reference/sumo_meso/`, `reference/tap_ue/` | Mesoscopic SUMO and TAP-UE results |
| `results/pates/` | PATES station series, 5 min means |
| `steps.json` | Number of 12 s steps of every run |
| `main_text/`, `feeders/`, `supplement/` | Smaller inputs of the figure and table scripts |

Scenario ids start with `fine528` (System I, 435 links) or `nanjing1099`
(System II, 1,618 links).

## Figures and tables

Run everything from the repository root, after `pip install -e ".[paper]"`:

```bash
python -m paper.main_text.run_all
python -m paper.feeders.run_all
python -m paper.supplement.run_all
```

Each command writes its figures and tables to `paper/output` and prints the
paper's numbers next to the recomputed ones.

| Paper item | Module |
|---|---|
| Fig. 3, road networks and stations | `paper.main_text.fig3_topology` |
| Fig. 4, accuracy over 154 scenarios | `paper.main_text.fig4_accuracy` |
| Fig. 5, two scenarios in detail | `paper.main_text.fig5_representative` |
| Fig. 6, run time, energy and queues by fleet size | `paper.main_text.fig6_closed_loop` |
| Fig. 7, link flows and speeds | `paper.main_text.fig7_traffic` |
| Table I | `paper.main_text.table1`, `paper.feeders.detection` |
| Feeder tables and figures of the supplement | `paper.feeders.detection`, `paper.feeders.soc_variation` |
| Hosting capacity | `paper.feeders.hosting` |
| SOC variation within paths | `paper.supplement.soc_variation`, `paper.supplement.soc_variation_micro` |
| Twenty sampled scenarios | `paper.supplement.sampled_scenarios` |
| Station accuracy, energy timing, series shift | `paper.supplement.station_accuracy`, `station_timing`, `series_shift` |
| Reference choice, resolution and settings | `paper.supplement.reference_sets`, `soc_resolution`, `settings` |
| Alternative driving and charging rules | `paper.supplement.driving_charging_rules` |
| Junction turn delay | `paper.supplement.junction_delay` |
| SOC discretization, service discipline | `paper.supplement.soc_discretization`, `service_discipline` |
| Step cost and closed-loop speed | `paper.supplement.computational_cost`, `closed_loop_speed` |

Some values are recorded measurements and are only read back: run times, and the
link flows of Fig. 7, which come from SUMO edge output reduced to per-link sums.

The scripts flag every value that differs from the text of the paper. None does.

## PATES runs

```bash
# the two scenarios shown in detail
python -m paper.simulate.run --representative
# all 200 scenarios on two GPUs
python -m paper.simulate.run --devices cuda:0,cuda:1
# 10,000 to 100,000 vehicles
python -m paper.simulate.run --set fleet
```

`--variant` selects PATES-I, PATES-M or the alternative driving and charging
rules. `python -m paper.simulate.run --help` lists all sets and variants.
Finished cases are skipped, so an interrupted batch can be restarted.

## What was checked

All 200 scenarios were rerun with the public package on CUDA devices. Station
power agreed with the archived results to within 1e-9 kW at every station and step. A further 19 runs covering the fleet-size, hosting-capacity and
SOC-variation sets and all variants on both networks agreed with the archived
station power to within 1e-9 kW.

## Licences

The code is under the MIT License of this repository. The road networks derive
from OpenStreetMap through the Nanjing case of V2Sim and are offered under the
Open Database License (ODbL); see [`NOTICE`](../NOTICE) and
[`baselines/README.md`](baselines/README.md). SUMO and Gurobi are separate
programs with their own licences.
