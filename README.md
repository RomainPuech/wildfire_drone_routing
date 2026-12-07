# Drone networks offer a cost-effective approach to rapid wildfire detection

[![DOI](https://zenodo.org/badge/904881844.svg)](https://doi.org/10.5281/zenodo.21301824)

Code for the paper:

> Puech, R., de Moor, D., Trišović, A., & Bertsimas, D. (2026). *Drone networks offer a cost-effective approach to rapid wildfire detection.* Manuscript under review. DOI: [10.5281/zenodo.21301824](https://doi.org/10.5281/zenodo.21301824)

This repository contains the infrastructure placement and drone routing optimization models implemented in Julia, and the Python scripts used for data preprocessing, simulation, and figure generation.

## Repository structure

```
run_benchmark_california2021_yearly.py — canonical benchmark runner (placement cache + routing + simulation; produced the paper data)
run_benchmark_california_yearly.py     — cleaned multi-year convenience wrapper
test_budget_placement_station_max_greedy_uniform_2021.py  — placement entry point (greedy-uniform StationMax; 20/50/100M)
test_budget_placement_station_max_uniform_fixed_drones_2021.py — placement entry point (uniform fixed drones; 500M)
test_budget_placement_station_max_2021.py, test_budget_placement_station_max_uniform_2021.py — placement variants
preprocess_benchmark_2021.py        — preprocessing for 2021 dataset
visualize_sensor_placement_2021.py  — single-panel placement maps

code/
  benchmark.py                      — simulation engine and metrics
  Strategy.py                       — all placement and routing strategies
  dataset.py                        — dataset loading and preprocessing
  displays.py                       — publication-quality figure generation
  benchmark_alertcalifornia.py      — ALERTCalifornia camera baseline
  wrappers.py                       — logging and caching wrappers
  new_clustering.py                 — spatial clustering for large grids
  Drone.py, my_julia_caller.py, … — supporting modules
  dataset_creation/
    nature_dataset_creation/        — scripts to build California 2021–2024 datasets

julia/
  TOP.jl                            — Team Orienteering Problem routing (multi-depot)
  TOP_PSO_multi_depot.jl            — PSO heuristic for multi-drone routing
  ground_charging_opt.jl            — ILP placement optimizer (stations + sensors)
  drone_routing_opt.jl              — nonlinear routing optimizer
  drone_routing_opt_linear.jl       — linear-time routing variant
  helper_functions.jl               — shared utilities
  test_*.jl                         — unit and benchmark tests

julia_env/                          — Julia environment (Project.toml + Manifest.toml)

paper/
  Nature_Wildfires/                 — figure/table-building scripts + committed figure PNGs
    make_figure3_frontier.py        — Fig 2: detection frontier plot
    scripts/                        — table builders (build_table1/2, collect_runtimes, …)
  figure4/                          — Fig 3: deployment composite map
  figure5bis/                       — Fig 4: cost-sensitivity line plot
  figure6/                          — Fig 5: ALERTCalifornia coverage maps
  breakeven_figure/                 — shared cost-sensitivity drawing module (used by Fig 3 & 4)
  final_report/
    generate_final_report.py        — Fig 2: detection frontier data processing
    csv/                            — pre-computed benchmark results (137 CSV files)
    placement_data/logs/            — pre-computed panel placement JSONs for Fig 3 (20/50/100/500M)
  breakeven_report/
    breakeven_sensor_cost_export/
      placement_logs/               — pre-computed placement logs for Fig 4 (48 JSON files)

report/
  benchmark_2021_greedy_kernel/     — SLURM submission scripts + pipeline docs (HPC reproduction)

CODEBASE.md                         — full codebase reference for developers and agents
cameras.json                        — ALERTCalifornia camera metadata
environment.yml                     — Python environment of the Linux / HPC benchmark runs
environment_macos.yml               — Python environment for the figures (macOS Intel/Apple silicon, Linux; also used by the Dockerfile)
Dockerfile                          — linux/amd64 image that runs ./reproduce_figures.sh (see "Intel macOS / Docker")
```

## Installation

### Python

We use Python 3.10. Create and activate the conda environment:

```bash
# Figure pipeline and geospatial scripts (macOS or Linux; recommended):
conda env create -f environment_macos.yml   # -> env name: wf
conda activate wf
# Julia/HPC benchmark environment used on the cluster (Linux):
conda env create -f environment.yml         # -> env name: juliaenv
conda activate juliaenv
```

Despite its name, `environment_macos.yml` (env `wf`) is the recommended environment
for `./reproduce_figures.sh` on any OS: it pins the geospatial stack from conda-forge
(see "Intel macOS / Docker" below) and is also the environment of the `Dockerfile`.
`environment.yml` (env `juliaenv`) records the Linux/HPC environment used to run the
benchmark; it does not include `geopandas` or `pyproj`, which the geo-dependent
figures (Fig 3, Fig 5, Fig 6) need.

### Intel macOS / Docker

`environment_macos.yml` installs the whole geospatial stack from **conda-forge only**,
with GDAL, rasterio, geopandas, pyogrio, pyproj and shapely pinned to versions that
conda-forge builds against each other (GDAL 3.10, rasterio 1.4.3, geopandas 1.1.2,
pyogrio 0.11.0, pyproj 3.7.1, shapely 2.1.2; Python 3.10.13, NumPy 2.2, matplotlib
3.10.7). The same file solves for Intel macOS (`osx-64`), Apple silicon (`osx-arm64`)
and Linux (`linux-64`). We installed it for `osx-64` under Rosetta 2 on an
Apple-silicon Mac (see below), natively on `osx-arm64`, and on `linux-64` inside the
Docker image; we have not tested it on a physical Intel Mac. At solver level, for
macOS 11 or later conda selects exactly the tested `osx-64` package set; macOS
10.13–10.15 also solve, with older builds of some low-level libraries (not tested).
OpenCV is not part of the
environment (no figure script needs it); the optional video-export helpers in
`code/displays.py` need `conda install -n wf -c conda-forge "py-opencv=4.12.0=headless*"`
(macOS 11 or later on Intel; checked at solver level only, not installed in our tests).

**Intel macOS.** Use a conda-forge based installer (Miniforge is
recommended); if an earlier attempt left a broken `wf` env, remove it first:

```bash
conda env remove -n wf          # only if a previous attempt failed
conda env create -f environment_macos.yml
conda activate wf
./reproduce_figures.sh
```

`./reproduce_figures.sh` starts with Fig 6, which needs the large inputs described
under "Large inputs" below; without them, run the individual generators for
Figs 2–5 (Step 2). On Apple silicon, the Intel build can be tested under Rosetta 2 with
`CONDA_SUBDIR=osx-64 conda env create -f environment_macos.yml -p ./wf-osx64`.
Figures 3, 5 and 6 use the Latin Modern Roman font when it is installed (e.g. with
MacTeX); otherwise matplotlib falls back to DejaVu Serif.

**Docker (any OS).** If a native install of GDAL is not possible, the `Dockerfile`
builds the same pinned environment in a `linux/amd64` image (it also runs on
Apple-silicon Macs through Docker Desktop's emulation) and runs
`./reproduce_figures.sh`:

```bash
docker build --platform linux/amd64 -t wildfire-drone-routing .
mkdir -p figures_out
docker run --rm --platform linux/amd64 \
  -v "$PWD/figures_out:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" \
  -v "$PWD/fig6_inputs/data:/opt/wildfire_drone_routing/code/dataset_creation/nature_dataset_creation/data:ro" \
  -v "$PWD/fig6_inputs/California2020Dataset_Day1:/opt/wildfire_drone_routing/California2020Dataset_Day1:ro" \
  wildfire-drone-routing
```

PNGs are written to `figures_out/` and PDFs to `figures_out/pdf/`. The last two
mounts provide the large Fig-6 inputs (see "Large inputs" below): place the
`raw_creation_inputs/` items in `fig6_inputs/data/` and `day1_wfpi_2020/` in
`fig6_inputs/California2020Dataset_Day1/`. `./reproduce_figures.sh` starts with
Fig 6 and stops if these inputs are missing; to regenerate only Figs 2–5 without
them, run the individual generators listed in Step 2, e.g.
`docker run --rm --platform linux/amd64 -v "$PWD/figures_out:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" wildfire-drone-routing python paper/Nature_Wildfires/make_figure3_frontier.py`.
The image does not include Julia or Gurobi (benchmark Step 1); the figures are
regenerated from the committed benchmark outputs.

### Julia

Install Julia 1.11 or later, then instantiate the environment:

```julia
using Pkg
Pkg.activate("julia_env")
Pkg.instantiate()
```

This installs all exact package versions listed in `julia_env/Manifest.toml`, including JuMP, Gurobi, NPZ, and Plots.

**Note:** The optimization strategies (`ground_charging_opt.jl`, `drone_routing_opt.jl`) require a valid [Gurobi](https://www.gurobi.com/) license. Academic licenses are available for free.

## Data

**Everything needed to reproduce the benchmark and Figures 2–5 is committed in this
repository** (~47 MB). No external download is required for the main results. Each
`California<year>Dataset/` (2021–2024) ships the benchmark-critical files:

```
California2021Dataset/
  config_california_2021.json    # per-scenario ignition times / metadata
  mask.npy                       # California burnable-cell mask (1, 1309, 805)
  static_risk_pyrologix.npy      # Pyrologix static risk map — sensor placement + drone routing
  scenarii/                      # per-fire ignition points (*.npy)
California2022Dataset/  …  California2023Dataset/  …  California2024Dataset/
```

The Fig-6 mask `California2020Dataset/mask_union_burnable_no_snow_excluded_day1.npy`
is also committed, along with the cached WFPI geo-referencing
(`code/dataset_creation/nature_dataset_creation/wfpi_georef.json`), so the geospatial
figures need no raster archives.

**Restored 2021 fires.** `California2021Dataset/` holds 1,036 fires: the 981 of the
original build plus 55 fires that the dataset script had dropped because their
discovery date is one of the 27 days in 2021 without a WFPI forecast-2 archive. The
benchmark does not use those forecasts (routing and simulation use the static risk map
and each fire's ignition cell, date and time), so these fires are added back: the 55 are
appended by `code/dataset_creation/nature_dataset_creation/add_restored_2021_fires.py`
without changing any existing scenario file or config entry. Their offsets (ignition
lead before discovery) are the values the original seeded draw gives them without the
filter, and one duplicate record (`Frisco_2021-CAENF-001854`, same fire ID and cell as
the kept `FRISCO_2021-CAENF-001854`) is skipped. To rebuild from the raw inputs below,
run `create_california_2021_dataset.py` and then `add_restored_2021_fires.py`.
Their per-fire results sit next to each original 2021 CSV in `paper/final_report/csv/`
as `<original>_plus55.csv` (`_complete_plus55.csv` for \$100M TOP; the original
file's bytes followed by the 55 new rows; the camera CSVs are
`alertcalifornia_2021_<R>km_plus55.csv`); the original files are unchanged. The table
and figure scripts pick these variants (`resolve_routing_csv` in
`paper/final_report/generate_final_report.py`) and stop with an error if a 2021 CSV
does not list exactly the fires of `California2021Dataset/scenarii/`.

### Large inputs (only for dataset creation / Fig 6)

The following are **not** needed to reproduce the benchmark or Figures 2–5 — they are
only used to rebuild the datasets from scratch or to regenerate the Fig-6 case-study
explainer. Because of their size they are hosted on HuggingFace rather than in Git:

```
https://huggingface.co/datasets/romainpuech/wildfire-drone-routing-data
```

Contents and where to place each item (paths relative to the repo root):

| HuggingFace path | Place at | Used by |
|---|---|---|
| `raw_creation_inputs/*` | `code/dataset_creation/nature_dataset_creation/data/` | dataset creation, Fig 6 (USFS CSVs, Pyrologix GPKG, TIGER shapefiles, WFPI forecast-1 **and** forecast-2 daily zips, `cameras.json`) |
| `day1_wfpi_2020/` | `California2020Dataset_Day1/` | rebuilding the Fig-6 union-burnable mask |
| `day2_wfpi_2021/` | `California2021Dataset/` | rebuilding the 2021 dataset (daily `wfpi_*.npy`, `static_risk_wfpi_yearly.npy`) |

The WFPI **forecast-2** daily archives (which drive the day-2 risk *values* and the
Fig-6 missing-date fire exclusion) are included under
`raw_creation_inputs/2021_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA/`, so the
per-year datasets can be rebuilt from scratch end-to-end. Each script header in
`code/dataset_creation/nature_dataset_creation/` documents the expected format. None of
this is needed for the benchmark or Figures 2–5, which use the committed Tier-1 data.

## Reproducing paper results

> **Fastest path:** all heavy outputs are pre-computed and committed — benchmark
> CSVs in `paper/final_report/csv/` and placement JSONs in
> `paper/final_report/placement_data/logs/` and
> `paper/breakeven_report/breakeven_sensor_cost_export/placement_logs/`. You can
> jump straight to **Step 2** to regenerate the figures. The full pipeline (Step 1)
> only needs to be re-run to reproduce those artifacts from scratch, and requires
> a Gurobi license and ideally an HPC cluster (the datasets are committed).
>
> **Gurobi licence.** Every figure and table in the paper regenerates from the
> committed outputs without Gurobi (Steps 2–3). Re-running the placement and
> routing optimization itself (Step 1) requires a [Gurobi](https://www.gurobi.com/)
> licence; Gurobi offers free licences for academic use
> ([academic program](https://www.gurobi.com/academia/academic-program-and-licenses/)).

### Step 1 — Run the benchmark (optional; needs Gurobi)

The benchmark runs in two phases. The canonical entry point that produced the
paper data is `run_benchmark_california2021_yearly.py` (run via `python-jl` so a
single Julia session is reused; the placement scripts also use `python-jl`).

**1a. Infrastructure placement** (once per budget; ILP solved by Gurobi, result
cached to `California2021Dataset/logs/sensor_alloc_GaussianBudget<B>M_*_261x161_mean.json`).
The \$20M/\$50M/\$100M placements use the *greedy-uniform StationMax* optimizer
(7 drones per station); the \$500M placement uses the *uniform-fixed-drones* variant:

```bash
# 20M / 50M / 100M (greedy-uniform StationMax)
python-jl test_budget_placement_station_max_greedy_uniform_2021.py --budget 20  --time-limit 600
python-jl test_budget_placement_station_max_greedy_uniform_2021.py --budget 100 --time-limit 43200

# 500M (uniform fixed drones per station)
python-jl test_budget_placement_station_max_uniform_fixed_drones_2021.py --budget 500 --time-limit 43200

# (equivalently: run_benchmark_california2021_yearly.py --budget <B> --sensor-only --time-limit <S>)
```

The \$500M solve (ε = 1, 6 h limit) stops at the time limit. It keeps 20 charging stations
whose removal does not reduce the covered risk. The paper's \$500M deployment (339 stations,
31 ground sensors, 2,373 drones, \$172.6M) is that solve with these 20 stations and their
drones removed after solving (359 → 339 stations, \$182.6M → \$172.6M, covered risk
unchanged):

```bash
python3 scripts/prune_redundant_stations.py \
    results/revision/T12/placements/sensor_alloc_GaussianBudget500M_StationMaxUniformFixedDrones_261x161_mean_fullpool_eps1_6h.json
# -> ..._fullpool_eps1_6h_pruned.json next to the input; same station, sensor and drone layout as
#    paper/final_report/placement_data/logs/..._fullpool_eps1_6h_pruned.json
```

**1b. Drone routing + simulation** (per budget × routing strategy; writes one CSV).
The placement cache from 1a is loaded automatically:

```bash
python-jl run_benchmark_california2021_yearly.py --budget 100 --strategy TOPGrowing
python-jl run_benchmark_california2021_yearly.py --budget 100 --strategy MaxCov
python-jl run_benchmark_california2021_yearly.py --budget 100 --strategy LinearMinTime
```

`--budget` ∈ {20, 50, 100, 500}; `--strategy` is a case-insensitive substring
(`TOPGrowing`, `MaxCov`, `LinearMinTime`). See `--help` for the full option list.
On a cluster, use the SLURM scripts in Step 4 rather than running these by hand.

> **Determinism of re-runs.** Placement and routing are solved by Gurobi under a
> time limit (120 s per routing solve by default), so a fresh re-run can return a
> different near-optimal solution and per-fire results can differ slightly from
> the deposited CSVs in `paper/final_report/csv/`. Routes are cached per charging
> station. In the original batch runs at \$75M and \$500M, the yearly jobs ran
> concurrently and some cached station routes were rewritten between years.
> Replaying the 981 originally deposited 2021 fires from the final route cache
> reproduces the deposited results exactly at \$20M, \$50M and \$100M (all
> strategies), but differs in 8 of the 2,943 fire-strategy rows at \$75M and 52 of
> 2,943 at \$500M (mostly detection-delay shifts of 1–2 h; 12 rows at \$500M change
> detection outcome). The rows of the 55 restored 2021 fires (the `_plus55` CSVs)
> come from a replay against that final route cache; some of these fires are within
> reach of a station whose cached route was flagged as rewritten (4 at \$75M TOP;
> 6 / 4 / 11 at \$500M TOP / MaxCov / LinearMinTime; none at other budgets), so their
> rows use the final cached version of that route.
> Every table and figure in the paper is
> computed from the deposited CSVs and regenerates exactly (Steps 2–3).

### Step 2 — Reproduce figures

**One command:** `./reproduce_figures.sh` regenerates every code-generated figure
(Figs 2–6) as both high-resolution PDF (`paper/Nature_Wildfires/Figures/pdf/`) and
PNG (`paper/Nature_Wildfires/Figures/`). Run it inside the env that has the
geospatial stack (`wf` on macOS), or override the interpreter with
`PYTHON=/path/to/python ./reproduce_figures.sh`. To regenerate a single figure, use
its individual generator from the table below.

The script-internal names predate the manuscript's final figure numbering, so the
table below maps each manuscript figure to its generator and output. Figures that
need the geospatial stack (California outline via geopandas/rasterio/pyproj) are
marked **geo**; install them in your environment (named `wf` on macOS) or the
outline is simply omitted. Figures 3–5 use the committed Tier-1 datasets; only Fig 6
additionally needs the large raw creation inputs.

| Manuscript figure | Script | Output / data |
|---|---|---|
| **Fig 2** — Detection rate & speed vs. budget | `paper/Nature_Wildfires/make_figure3_frontier.py` | `Figures/frontier.png` — from committed CSVs (no datasets needed) |
| **Fig 3** — Optimized deployment maps | `paper/figure4/generate_placement_composite_figure.py` *(geo)* | `Figures/placement_composite.png` — committed panel JSONs + committed datasets |
| **Fig 4** — Cost sensitivity to sensor cost | `paper/figure5bis/make_figure5bis_breakeven_lines.py` | `Figures/breakeven_costsensitivity_lines.png` — committed JSONs + committed datasets |
| **Fig 5** — ALERTCalifornia coverage | `paper/figure6/generate_alertcalifornia_composite_figure.py` *(geo)* | `Figures/alertcalifornia_coverage_composite.png` — `cameras.json` + committed datasets (georef cached; no raster needed) |
| **Fig 6** — California case-study region | `code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py` *(geo)* | `Figures/fig0{1..4}_*.png` — committed datasets + large raw WFPI/Pyrologix/USFS inputs |

```bash
# Example (Fig 2 works with no datasets):
python paper/Nature_Wildfires/make_figure3_frontier.py
# Geo figures (run inside the env that has geopandas/rasterio/pyproj):
python paper/figure4/generate_placement_composite_figure.py
```

### Step 3 — Build result tables

```bash
python paper/Nature_Wildfires/scripts/build_table1_detection.py          # Table 1 -> table1_detection.tex
python paper/Nature_Wildfires/scripts/build_table2_alertcalifornia.py    # Table 2 -> table2_alertcalifornia.tex
python paper/Nature_Wildfires/scripts/build_table3_existing_network.py   # numbers in the Results paragraph 'Cost of maintaining
                                    # or extending the existing network' (no table in the paper) -> table3_existing_network.tex
python paper/Nature_Wildfires/scripts/compute_pyrologix_quality.py --force
                                    # Suppl. Table 1 -> appendix_pyrologix_quality.tex (+ JSON audit log appendix_pyrologix_quality.md)
python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py # Suppl. Table 2 -> si_table2_existing_drones.tex
python paper/Nature_Wildfires/scripts/collect_runtimes.py                # -> methods_runtime_table.tex
```

The four table generators (Tables 1-2, Suppl. Tables 1-2) print exactly the manuscript layout of their table (columns,
labels, number formatting and caption; the Overleaf draft adds only comments and revision-highlight
markup). They write into `paper/Nature_Wildfires/` by default; `--out <file>` (Table 1) or
`--out-dir <folder>` (the others) writes elsewhere. The existing-network script and the Suppl. Table 2 generator also take
`--stdout` and `--list-inputs`. The existing-network script prints a LaTeX table that is not in the paper;
its break-even and $21-126M figures are the ones quoted in the Results text. The other tables (notation, parameter values) contain no
computed data and have no generator.

These emit standalone LaTeX table fragments. The manuscript LaTeX source is **not**
part of this code release, so there is no full-PDF build step (`build_pdf.py`
remains for users who supply their own `sn-article.tex`).

### Step 4 — Running on an HPC cluster (MIT SuperCloud / SLURM)

The SLURM submission scripts used for the paper are in
`report/benchmark_2021_greedy_kernel/`:

- `supercloud_2_greedy_uniform_placement_array.sh` — placement array job (budgets 20/100/500).
- `supercloud_3_greedy_uniform_routing_array.sh`, `supercloud_3_greedy_uniform_routing_linear_array.sh` — routing array jobs.
- `supercloud_500M_placement_uniform_fixed_*.sh`, `supercloud_500M_fnature_routing_*.sh` — \$500M placement/routing.
- `supercloud_*_greedy_uniform_placement_breakeven_cs*.sh` — sensor-cost breakeven sweep (Fig 4 inputs).
- `reproduce_benchmark_2021_greedy_kernel.sh` — single-node driver that re-runs placement + placement figures end to end.

Each script loads the cluster toolchain (`module load anaconda/Python-ML-2025a julia gurobi`)
and calls the same `python-jl` entry points as Step 1. Submit with
`sbatch report/benchmark_2021_greedy_kernel/<script>.sh` from the repo root, or
adapt the array-job pattern to your scheduler. See
`report/benchmark_2021_greedy_kernel/benchmark_2021_greedy_kernel.md` for the
pipeline overview.

## Julia optimization tests

```julia
cd julia/
include("run_extreme_tests_simple.jl")
```

Individual test files (e.g., `test_top_masked.jl`, `test_pso_august_complex_fire.jl`) can be run independently.

## Citation

```bibtex
@misc{puech2026rapidwildfire,
  author  = {Puech, Romain and de Moor, Danique and Tri\v{s}ovi\'{c}, Ana and Bertsimas, Dimitris},
  title   = {Drone networks offer a cost-effective approach to rapid wildfire detection},
  year    = {2026},
  note    = {Manuscript under review},
  doi     = {10.5281/zenodo.21301824}
}
```

This work builds on the **WFDroneBench** benchmarking environment for sensor
placement and drone routing for wildfire detection; please also cite:

```bibtex
@misc{puech2026wfdronebench,
  title  = {{WFDroneBench}: A Benchmark for Sensor Placement and Drone Routing for Wildfire Detection},
  author = {Romain Puech and Joseph Ye and Danique de Moor and Ana Trisovic and Dimitris Bertsimas},
  year   = {2026},
  url    = {https://openreview.net/forum?id=A8UKo53z3R}
}
```

## License

MIT License. See `LICENSE`.
