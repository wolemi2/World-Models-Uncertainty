# When Does a World Model's Uncertainty Change the Plan?

Code, results and online supplement for the ISNN 2027 paper. Repository: https://github.com/wolemi2/World-Models-Uncertainty

> O. K. Oyebamiji. When Does a World Model's Uncertainty Change the Plan? A Compact Neural Ensemble for Peatland Restoration. In *Advances in Neural Networks, ISNN 2027*, Lecture Notes in Computer Science. Springer, 2027.

The repository holds the heteroscedastic residual ensemble (HRE), the wrappers that put it inside the exhaustive model-predictive planner, every result file behind the paper's tables and figures, and the online supplement (`supplement/isnn2027_supplement.pdf`).

## Contents

| Folder | What it holds |
|---|---|
| `src/` | The HRE (`hre_model.py`, `hre_experiment.py`), data preparation, the 18-month evaluation, the CPU and Apple-GPU benchmark, the three planner tests and the run scripts |
| `analysis/` | The cell bootstrap, the matched SVGP timing, the prediction dumps and the script that builds every supplement table |
| `results/` | Fitted HRE weights (`hre_bundle.pt`, 28,680 parameters) and all outputs used in the paper and the supplement |
| `supplement/` | The supplement PDF, its LaTeX source and the generated tables |
| `simulator/` | The intervention simulator, planner and fitted SVGP checkpoints that the planner tests call |

## Result files

The saved results are distributed as `results.zip` (127 files). Unzip it at the repository root to create the `results/` folder that the commands below expect.

```bash
unzip results.zip
```

## Installation

The code needs Python 3.11 or later and runs unchanged on CPU, CUDA or Apple GPU (MPS).

```bash
python3 -m venv ~/.venvs/hre-peat
~/.venvs/hre-peat/bin/pip install -r requirements.txt
```

## Quick checks that need no external data

Rebuild every supplement table from the saved results and compare with the shipped copy.

```bash
python -I analysis/make_supplement_tables.py --results results --out /tmp/tables
diff -r /tmp/tables supplement/tables && echo "tables reproduce"
```

Time one planning step of the HRE (343 sequences at 512 and 2,048 particles) on CPU and, where available, on the GPU.

```bash
python -I src/hre_bench.py results/hre_bundle.pt /tmp/bench.json
```

On four CPU threads this takes about 0.4 s and 1.2 s per step.

## Full reproduction

The forecasting experiments need the processed monthly panel (2,422 one-kilometer peat cells, January 2018 to December 2025), and the planner tests also need the wider project's intervention simulator and planner, which the wrappers import from the folder given by `--project-root` or `PROJECT_ROOT`. Both are included (see *Data and simulator* below).

| Paper item | Command | Output |
|---|---|---|
| Transition table (69 inputs) | `python -I src/data_prep.py <master_panel.parquet> <transitions.parquet>` | transition table |
| Table 1, one-step accuracy, calibration and size | `python -I src/hre_experiment.py <transitions.parquet> <gp_metrics.csv> results/ cpu` | `results/hre_metrics.csv`, `results/hre_report.json`, `results/hre_bundle.pt` |
| Table 1 intervals, supplement Tables S4 to S7 | `analysis/hre_exp_dump.py` and `analysis/svgp_dump.py` write per-row predictions, then `analysis/boot2.py` and `analysis/boot3.py` | `results/bootstrap/` |
| Table 1, 18-month row, supplement Table S8 | `python -I src/hre_h18_eval.py <master_panel.parquet> results/hre_bundle.pt <gp_h18_metrics.csv> <out>` | `results/mac_runs/h18/` |
| Log-normal radar check (Section 5.1) | `python -I src/hre_h18_logradar.py <master_panel.parquet> results/hre_bundle.pt <out>` | `results/h18_logradar/` |
| Matched planning-step cost | `python -I src/hre_bench.py ...` and `python analysis/gp_bench.py <project folder> <out.json> 4` | `results/bench_matched/` |
| World-model test, 24 decisions | `python -I src/hre_planner_q1.py --project-root <project folder> --bundle results/hre_bundle.pt --out <dir>` | `results/mac_runs/q1/` |
| Efficacy test | `python -I src/hre_planner_efficacy.py --project-root <project folder> --bundle results/hre_bundle.pt --out <dir>` | `results/mac_runs/efficacy/` |
| Table 2 and supplement Tables S10 to S14, Figs S3 and S4 | `PROJECT_ROOT=<project folder> bash src/run_mac_sens.sh`, then `python -I src/hre_sens_aggregate.py <sens folder>` and `analysis/make_supplement_tables.py` | `results/mac_runs/sens_summary/` |

`src/run_mac.sh` runs the benchmark, the 18-month evaluation and the world-model test in one go. `src/run_mac_sens.sh` runs the nine robustness settings (main, two further particle panels, 512 particles, efficacy spreads 0.15 and 0.45, state-dependent effects with k = 0.5 and 1, and the 12 further cells) on two parallel lanes, and each setting resumes per cell if interrupted. In the result files, columns named `certificate_*` refer to the decision-stability bound of Lemma 1.

## Seeds, hardware and run times

The HRE and the MLP ensemble use seeds 0, 1 and 2. The planner uses base seed 20260817 with stable per-cell and per-decision seeds derived from it, and the cell bootstrap uses 2,000 resamples with seed 0. No experiment uses more than three seeds.

Model training, the bootstrap and the matched timing ran on four threads of a Linux x86_64 machine (Python 3.13, PyTorch 2.15). The planner tests ran on an Apple M3 Pro laptop (PyTorch 2.15, MPS available). The world-model and efficacy tests took 39 and 52 minutes, and the nine robustness settings (912 planner calls) took about 5 hours on two lanes.

## Data and simulator

The `simulator/` folder holds the wider project's intervention simulator, exhaustive planner, frozen cohort files and the 21 fitted SVGP checkpoints that the planner tests call (see `simulator/README.md`). Running a reduced planner test from this folder reproduces the original scores exactly.

The processed monthly panel (2,422 cells, January 2018 to December 2025) and the transition tables are in the release asset `peat_panel_data_v1.zip` (187 MB). Unzip it inside `simulator/` and set `PROJECT_ROOT` to that folder. The panel is derived from Copernicus Sentinel-1 and Sentinel-2 data, HadUK-Grid monthly rainfall and temperature, and static peat-depth, bare-peat, drainage and terrain layers; each source keeps its own license.

The intervention effects in the simulator are engineering priors, not estimates from monitored sites, and every planning result is conditional on them. The priors are listed in `simulator/peat_sim_action_contract_v1.json` and in supplement Table S2.

## Citation

Please cite the paper above. Related work by the author on emulation and deep Gaussian processes for environmental models:

- O. K. Oyebamiji, D. J. Wilkinson, P. G. Jayathilake, T. P. Curtis, S. P. Rushton, B. Li and P. Gupta. Gaussian process emulation of an individual-based model simulation of microbial communities. *Journal of Computational Science* 22, 69–84 (2017). https://doi.org/10.1016/j.jocs.2017.08.006
- O. Oyebamiji, D. Dissanayake and M. Cavus. Enhancing uncertainty estimation with deep Gaussian processes. In *Proceedings of the UK AI Conference 2024*, Proceedings of Machine Learning Research 295, 26–42 (2025).

## License

Released under the MIT license (see `LICENSE`).

## Acknowledgments

This work was supported by a DeepMind Fellowship (awarded in 2023). The computations described here were performed using the University of Birmingham's BlueBEAR HPC service (http://www.birmingham.ac.uk/bear).
