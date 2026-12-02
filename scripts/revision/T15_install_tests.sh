#!/usr/bin/env bash
# T15 (R3-CODE / POL-5): reproduce and fix the Intel-macOS install of the geospatial stack.
#
# Every number reported in results/revision/T15.md comes from a step of this script, except
# the hand-run checks that T15.md labels as such; each step writes its log to
# results/revision/T15/ (timings as "exit=<rc> seconds=<s> start=.. end=.." lines appended
# by timed()). step_fetch is not timed and writes fetch.log to $SCRATCH, not to $OUT.
#
# Runs on an Apple-silicon Mac with Rosetta 2 and Docker Desktop. Intel macOS is emulated
# with CONDA_SUBDIR=osx-64 (x86_64 binaries run under Rosetta 2); this is NOT a test on a
# physical Intel Mac.
#
# Usage:
#   SCRATCH=/path/with/~10GB/free  bash scripts/revision/T15_install_tests.sh <step> [<step> ...]
# Steps (independent steps can be started in parallel, in separate shells):
#   fetch     Fig-6 raw inputs from the Zenodo data record (HTTP range requests, ~0.6 GB),
#             via scripts/revision/T14_fetch_fig6_inputs.py, into $SCRATCH/fig6root
#   orig      T15.1: osx-64 env from the ORIGINAL environment_macos.yml (commit a15bf6b),
#             timed full create, then ./reproduce_figures.sh in it          (needs fetch)
#   classic   T15.1: classic-solver dry run of the original file, capped at 1200 s
#   variants  one-factor dry runs (osx-64): original file with conda-forge only (unpinned),
#             and the fixed file with `defaults` added back (same pins)
#   fixed     T15.2: dry runs of the fixed file (osx-64, osx-arm64, linux-64), then full
#             creates for osx-64 and osx-arm64, import check, explicit locks
#   repro     ./reproduce_figures.sh on clean `git archive HEAD` copies, in the fixed
#             osx-64 env (Rosetta), the fixed osx-arm64 env, and the author's local `wf`
#             env ($WF_LOCAL); plus a run on a snapshot of the current working tree
#             (tracked files) in the fixed osx-64 env                 (needs fetch, fixed)
#   docker    docker build (linux/amd64) + docker run, with and without the Fig-6 inputs
#   floor     osx-64 dry runs with CONDA_OVERRIDE_OSX=10.12/10.13/10.15/11.0/12.0 (also run by `fixed`)
#   opencv_option  dry runs of the alternative with conda-forge py-opencv, PyPI wheel tags
#   compare   pixel comparisons (scripts/revision/T15_compare_figures.py)
#   cleanup   remove this script's Docker image and scratch envs
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${SCRATCH:?set SCRATCH}"
CONDA="${CONDA:-conda}"
# T15_OUT: log folder (default results/revision/T15/; a re-test writes to a subfolder so the
# first-run logs cited in T15.md are not overwritten)
OUT="${T15_OUT:-$REPO/results/revision/T15}"
FIG6ROOT="${FIG6ROOT:-$SCRATCH/fig6root}"
F6DATA="$FIG6ROOT/code/dataset_creation/nature_dataset_creation/data"
F6D1="$FIG6ROOT/California2020Dataset_Day1"
WF_LOCAL="${WF_LOCAL:-/opt/anaconda3/envs/wf}"
IMG="wildfire-drone-routing:t15v2"
ORIG_COMMIT=a15bf6b
mkdir -p "$OUT" "$SCRATCH"

timed() {  # run "$@", append exit code, wall time and timestamps
  local s rc t0; s=$(date +%s); t0=$(date '+%Y-%m-%dT%H:%M:%S%z')
  "$@" && rc=0 || rc=$?
  echo "exit=$rc seconds=$(( $(date +%s) - s )) start=$t0 end=$(date '+%Y-%m-%dT%H:%M:%S%z')"
  return 0
}
pk() { mkdir -p "$SCRATCH/pkgs_$1"; echo "$SCRATCH/pkgs_$1"; }   # one package cache per step
head_copy() {  # clean copy of the committed tree, with generated figures removed, Fig-6 inputs linked
  rm -rf "$1"; mkdir -p "$1"
  git -C "$REPO" archive HEAD | tar -x -C "$1"
  rm -f "$1"/paper/Nature_Wildfires/Figures/*.png "$1"/paper/Nature_Wildfires/Figures/pdf/*.pdf
  ln -s "$F6DATA" "$1/code/dataset_creation/nature_dataset_creation/data"
  ln -s "$F6D1" "$1/California2020Dataset_Day1"
}
envinfo() {  # import check + explicit lock + pip freeze of env $1 (label $2, arch prefix $3)
  $3 "$1/bin/python" -c "import platform, sys, numpy, matplotlib, geopandas, pyogrio, rasterio, pyproj, shapely; \
from osgeo import gdal; print(platform.machine(), sys.version.split()[0], 'numpy', numpy.__version__, \
'matplotlib', matplotlib.__version__, 'GDAL', gdal.__version__, 'rasterio', rasterio.__version__, \
'geopandas', geopandas.__version__, 'pyogrio', pyogrio.__version__, 'pyproj', pyproj.__version__, \
'shapely', shapely.__version__)" > "$OUT/env_wf_$2_imports.txt" 2>&1
  $3 "$1/bin/python" -m pip check >> "$OUT/env_wf_$2_imports.txt" 2>&1 || true
  "$CONDA" list -p "$1" --explicit > "$OUT/env_wf_$2_explicit.txt"
  $3 "$1/bin/python" -m pip freeze > "$OUT/env_wf_$2_pip_freeze.txt"
}

step_fetch() {
  /opt/anaconda3/bin/python3 -I "$REPO/scripts/revision/T14_fetch_fig6_inputs.py" --code-root "$FIG6ROOT" \
    > "$SCRATCH/fetch.log" 2>&1
  ls "$F6DATA/2021_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA" | sort > "$OUT/fig6_forecast2_placeholder_names.txt"
}

step_orig() {
  git -C "$REPO" show "$ORIG_COMMIT:environment_macos.yml" > "$OUT/environment_macos_original_a15bf6b.yml"
  { timed env CONDA_PKGS_DIRS="$(pk orig)" CONDA_SUBDIR=osx-64 "$CONDA" env create \
      -f "$OUT/environment_macos_original_a15bf6b.yml" -p "$SCRATCH/env_orig"; } \
    > "$OUT/T15_1_create_original_yml_osx-64.log" 2>&1
  envinfo "$SCRATCH/env_orig" osx-64_original "arch -x86_64"
  head_copy "$SCRATCH/repo_orig"
  ( cd "$SCRATCH/repo_orig" && timed arch -x86_64 env PATH="$SCRATCH/env_orig/bin:$PATH" \
      PYTHON="$SCRATCH/env_orig/bin/python" MPLBACKEND=Agg bash ./reproduce_figures.sh ) \
    > "$OUT/reproduce_figures_original_env_osx-64.log" 2>&1
}

step_classic() {
  git -C "$REPO" show "$ORIG_COMMIT:environment_macos.yml" > "$SCRATCH/orig_classic.yml"
  # perl alarm = 1200 s cap (macOS has no `timeout`); exit=142 means killed by the cap
  { timed env CONDA_PKGS_DIRS="$(pk classic)" CONDA_SUBDIR=osx-64 perl -e 'alarm shift; exec @ARGV' 1200 \
      "$CONDA" env create --dry-run --solver=classic -f "$SCRATCH/orig_classic.yml" -p "$SCRATCH/dry_classic"; } \
    > "$OUT/T15_1_classic_solver_original_yml_dryrun_osx-64.log" 2>&1
}

step_variants() {
  git -C "$REPO" show "$ORIG_COMMIT:environment_macos.yml" | sed 's/^  - defaults$/  - nodefaults/' \
    > "$OUT/variant_cf_only_unpinned.yml"
  sed 's/^  - nodefaults$/  - defaults/' "$REPO/environment_macos.yml" > "$OUT/variant_defaults_pinned.yml"
  for v in cf_only_unpinned defaults_pinned; do
    { timed env CONDA_PKGS_DIRS="$(pk "var_$v")" CONDA_SUBDIR=osx-64 "$CONDA" env create --dry-run \
        -f "$OUT/variant_$v.yml" -p "$SCRATCH/dry_var_$v"; } > "$OUT/variant_${v}_dryrun_osx-64.log" 2>&1 &
  done
  wait
}

step_fixed() {
  for sd in osx-64 osx-arm64 linux-64; do   # sequential, so the solve times do not compete
    { timed env CONDA_PKGS_DIRS="$(pk "dry_$sd")" CONDA_OVERRIDE_GLIBC=2.28 CONDA_SUBDIR=$sd "$CONDA" env create \
        --dry-run -f "$REPO/environment_macos.yml" -p "$SCRATCH/dry_$sd"; } > "$OUT/dry_final_$sd.log" 2>&1
  done
  # minimum macOS version at solver level (osx-64): virtual package __osx overridden
  step_floor
  { timed env CONDA_PKGS_DIRS="$(pk osx-64)" CONDA_SUBDIR=osx-64 "$CONDA" env create \
      -f "$REPO/environment_macos.yml" -p "$SCRATCH/env_fixed_osx64"; } > "$OUT/create_fixed_yml_osx-64.log" 2>&1 &
  { timed env CONDA_PKGS_DIRS="$(pk osx-arm64)" CONDA_SUBDIR=osx-arm64 "$CONDA" env create \
      -f "$REPO/environment_macos.yml" -p "$SCRATCH/env_fixed_arm64"; } > "$OUT/create_fixed_yml_osx-arm64.log" 2>&1 &
  wait
  envinfo "$SCRATCH/env_fixed_osx64" osx-64 "arch -x86_64"
  envinfo "$SCRATCH/env_fixed_arm64" osx-arm64 "arch -arm64"
}

step_floor() {  # osx-64 solves with __osx overridden (solver-level check only; nothing installed)
  for v in 10.12 10.13 10.15 11.0 12.0; do
    { timed env CONDA_PKGS_DIRS="$(pk dry_osx-64)" CONDA_OVERRIDE_OSX=$v CONDA_SUBDIR=osx-64 "$CONDA" env create \
        --dry-run -f "$REPO/environment_macos.yml" -p "$SCRATCH/dry_osx_$v"; } > "$OUT/dry_final_osx-64_macos$v.log" 2>&1
  done
  /opt/anaconda3/bin/python3 "$REPO/scripts/revision/T15_dryrun_diff.py" "$OUT/dry_final_osx-64.log" \
    "$OUT"/dry_final_osx-64_macos1[0-2]*.log > "$OUT/dry_final_osx-64_macos_floor_diff.txt"
}

step_opencv_option() {  # alternative considered: OpenCV from conda-forge instead of the pip wheel
  local D="$OUT/opencv_option"; mkdir -p "$D"
  awk '!/^#/ {print} /^  - tqdm=4.67.1$/ {print "  - py-opencv=4.12.0=headless*"}' "$REPO/environment_macos.yml" \
    > "$D/candidate_with_conda_forge_py-opencv.yml"
  for sd in osx-64 osx-arm64 linux-64; do
    { timed env CONDA_PKGS_DIRS="$(pk "dry_$sd")" CONDA_OVERRIDE_GLIBC=2.28 CONDA_SUBDIR=$sd "$CONDA" env create \
        --dry-run -f "$D/candidate_with_conda_forge_py-opencv.yml" -p "$SCRATCH/dry_ocv_$sd"; } > "$D/dryrun_candidate_$sd.log" 2>&1
    /opt/anaconda3/bin/python3 "$REPO/scripts/revision/T15_dryrun_diff.py" "$OUT/dry_final_$sd.log" "$D/dryrun_candidate_$sd.log" \
      > "$D/package_diff_vs_final_$sd.txt"
  done
  for v in 10.13 10.15 11.0 12.0; do
    { timed env CONDA_PKGS_DIRS="$(pk dry_osx-64)" CONDA_OVERRIDE_OSX=$v CONDA_SUBDIR=osx-64 "$CONDA" env create \
        --dry-run -f "$D/candidate_with_conda_forge_py-opencv.yml" -p "$SCRATCH/dry_ocv_osx_$v"; } > "$D/dryrun_candidate_osx-64_macos$v.log" 2>&1
  done
  for p in opencv-python opencv-python-headless; do for v in 4.10.0.84 4.11.0.86 4.12.0.88; do
    curl -s "https://pypi.org/pypi/$p/$v/json" | /opt/anaconda3/bin/python3 -c \
      "import json,sys; d=json.load(sys.stdin); print('$p $v', sorted(u['filename'] for u in d['urls'] if 'macosx' in u['filename']))"
  done; done > "$D/pypi_opencv_macos_wheels.txt"
}

repro_in() {  # $1 label, $2 env prefix, $3 arch prefix
  head_copy "$SCRATCH/repo_$1"
  ( cd "$SCRATCH/repo_$1" && timed $3 env PATH="$2/bin:$PATH" PYTHON="$2/bin/python" MPLBACKEND=Agg \
      bash ./reproduce_figures.sh ) > "$OUT/reproduce_figures_$1.log" 2>&1
}
step_repro() {
  repro_in osx-64 "$SCRATCH/env_fixed_osx64" "arch -x86_64" &
  repro_in osx-arm64 "$SCRATCH/env_fixed_arm64" "arch -arm64" &
  repro_in wf_local "$WF_LOCAL" "arch -arm64" &
  wait
  # 150-dpi run of the Fig. 6 explainer, for the comparison with HEAD. It matters only if
  # 150-dpi Fig. 6 panels are committed again: after T13 none of its outputs (fig6a/6b,
  # fig05-07) is committed at HEAD, so `compare` reports them as NOT_AT_HEAD.
  mkdir -p "$SCRATCH/fig150_osx64"
  ( cd "$SCRATCH/repo_osx-64" && arch -x86_64 env FIG_EXT=png FIG_DPI=150 FIG_OUT_DIR="$SCRATCH/fig150_osx64" \
      MPLBACKEND=Agg "$SCRATCH/env_fixed_osx64/bin/python" \
      code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py ) \
    > "$SCRATCH/fig150_osx64.log" 2>&1
  # snapshot of the current working tree (tracked files, with other tasks' uncommitted edits)
  local W="$SCRATCH/repo_worktree"; rm -rf "$W"; mkdir -p "$W"
  ( cd "$REPO" && git ls-files -z | rsync -a --from0 --files-from=- ./ "$W/" )
  rm -f "$W"/paper/Nature_Wildfires/Figures/*.png "$W"/paper/Nature_Wildfires/Figures/pdf/*.pdf
  ln -s "$F6DATA" "$W/code/dataset_creation/nature_dataset_creation/data"
  ln -s "$F6D1" "$W/California2020Dataset_Day1"
  ( cd "$REPO" && git status --short -- . ':!results' ':!scripts/revision' ) > "$OUT/worktree_snapshot_status.txt"
  ( cd "$W" && timed arch -x86_64 env PATH="$SCRATCH/env_fixed_osx64/bin:$PATH" \
      PYTHON="$SCRATCH/env_fixed_osx64/bin/python" MPLBACKEND=Agg bash ./reproduce_figures.sh ) \
    > "$OUT/reproduce_figures_worktree_snapshot_osx-64.log" 2>&1
}

step_docker() {
  local C="$SCRATCH/docker_ctx" O="$SCRATCH/docker_out" O150="$SCRATCH/fig150_docker"
  rm -rf "$C" "$O" "$O150" "$SCRATCH/docker_out_nodata"; mkdir -p "$C" "$O" "$O150" "$SCRATCH/docker_out_nodata"
  git -C "$REPO" archive HEAD | tar -x -C "$C"
  rm -f "$C"/paper/Nature_Wildfires/Figures/*.png "$C"/paper/Nature_Wildfires/Figures/pdf/*.pdf
  cp "$REPO/Dockerfile" "$REPO/.dockerignore" "$REPO/environment_macos.yml" "$C/"
  ( cd "$C" && timed docker build --no-cache --progress=plain --platform linux/amd64 -t "$IMG" . ) > "$OUT/docker_build.log" 2>&1
  {
    echo "image $IMG built from git archive HEAD ($(git -C "$REPO" rev-parse --short HEAD)) + Dockerfile, .dockerignore, environment_macos.yml"
    echo "image size as reported by docker images (Docker Desktop, containerd image store):"; docker images "$IMG" --format '{{.Size}}'
    echo "image size (bytes) as reported by docker image inspect (in this store it does not match docker images):"; docker image inspect -f '{{.Size}}' "$IMG"
    echo "layers (docker history):"; docker history --format '{{.Size}}\t{{.CreatedBy}}' --no-trunc "$IMG" | cut -c1-160
    docker run --rm --platform linux/amd64 "$IMG" bash -c 'grep PRETTY_NAME /etc/os-release; dpkg -s fonts-lmodern | grep ^Version; \
      du -sh /opt/conda/envs/wf; python -c "import platform; print(platform.machine())"'
  } > "$OUT/docker_image_info.txt" 2>&1
  docker run --rm --platform linux/amd64 "$IMG" bash -c 'conda list -p /opt/conda/envs/wf --explicit' \
    > "$OUT/env_wf_linux-64_docker_explicit.txt"
  # without the Fig-6 inputs: full script (expected to stop at Fig 6) and one generator on its own
  timed docker run --rm --platform linux/amd64 -v "$SCRATCH/docker_out_nodata:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" \
    "$IMG" > "$OUT/docker_run_without_fig6_inputs.log" 2>&1
  timed docker run --rm --platform linux/amd64 -v "$SCRATCH/docker_out_nodata:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" \
    "$IMG" python paper/Nature_Wildfires/make_figure3_frontier.py > "$OUT/docker_run_frontier_only_without_fig6_inputs.log" 2>&1
  # with the Fig-6 inputs mounted read-only
  timed docker run --rm --platform linux/amd64 \
    -v "$F6DATA:/opt/wildfire_drone_routing/code/dataset_creation/nature_dataset_creation/data:ro" \
    -v "$F6D1:/opt/wildfire_drone_routing/California2020Dataset_Day1:ro" \
    -v "$O:/opt/wildfire_drone_routing/paper/Nature_Wildfires/Figures" \
    "$IMG" > "$OUT/reproduce_figures_docker.log" 2>&1
  docker run --rm --platform linux/amd64 -e FIG_EXT=png -e FIG_DPI=150 -e FIG_OUT_DIR=/out \
    -v "$F6DATA:/opt/wildfire_drone_routing/code/dataset_creation/nature_dataset_creation/data:ro" \
    -v "$F6D1:/opt/wildfire_drone_routing/California2020Dataset_Day1:ro" \
    -v "$O150:/out" "$IMG" python code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py \
    > "$SCRATCH/fig150_docker.log" 2>&1
}

step_compare() {
  local CMP="$REPO/scripts/revision/T15_compare_figures.py" PY=/opt/anaconda3/envs/wf/bin/python
  local F=paper/Nature_Wildfires/Figures
  # pairwise, 600-dpi outputs of ./reproduce_figures.sh
  $PY "$CMP" --new "$SCRATCH/docker_out" --ref "$SCRATCH/repo_osx-64/$F" --label osx-64_vs_docker --out "$OUT/compare_osx64_vs_docker.csv"
  $PY "$CMP" --new "$SCRATCH/repo_osx-arm64/$F" --ref "$SCRATCH/repo_osx-64/$F" --label osx-64_vs_osx-arm64 --out "$OUT/compare_osx64_vs_arm64.csv"
  $PY "$CMP" --new "$SCRATCH/repo_wf_local/$F" --ref "$SCRATCH/repo_osx-64/$F" --label osx-64_vs_wf_local --out "$OUT/compare_osx64_vs_wf_local.csv"
  if [ -d "$SCRATCH/repo_orig/$F" ]; then   # only when step `orig` ran
    $PY "$CMP" --new "$SCRATCH/repo_orig/$F" --ref "$SCRATCH/repo_osx-64/$F" --label osx-64_fixed_vs_original_env --out "$OUT/compare_osx64_vs_original_env.csv"
  fi
  # Fig-6 fire counts written by the explainer (counts.md): identical across environments?
  cp "$SCRATCH/repo_osx-64/$F/counts.md" "$OUT/fig6_counts_regenerated_osx-64.md"
  { for d in "$SCRATCH/docker_out" "$SCRATCH/repo_osx-arm64/$F" "$SCRATCH/repo_wf_local/$F" "$SCRATCH/repo_worktree/$F" "$SCRATCH/repo_orig/$F"; do
      [ -d "$d" ] || continue
      if cmp -s "$OUT/fig6_counts_regenerated_osx-64.md" "$d/counts.md"; then echo "IDENTICAL $d/counts.md"; else echo "DIFFERENT_OR_MISSING $d/counts.md"; fi
    done; } > "$OUT/fig6_counts_comparison.txt"
  # against the PNGs committed at HEAD. The 150-dpi explainer outputs overwrite the 600-dpi
  # copies of the same names in cmp_*; after T13 none of them is committed at HEAD
  # (NOT_AT_HEAD), so this changes no result.
  for t in osx64 docker; do
    local D="$SCRATCH/cmp_$t"; rm -rf "$D"; mkdir -p "$D"
    if [ $t = osx64 ]; then cp "$SCRATCH/repo_osx-64/$F"/*.png "$D/"; else cp "$SCRATCH/docker_out"/*.png "$D/"; fi
    cp "$SCRATCH/fig150_$t"/*.png "$D/"   # 150-dpi explainer outputs (any file names)
    $PY "$CMP" --new "$D" --ref HEAD --label "${t}_vs_HEAD" --out "$OUT/compare_${t}_vs_HEAD.csv"
  done
}

step_cleanup() {
  docker image rm "$IMG" || true
  rm -rf "$SCRATCH"/env_* "$SCRATCH"/pkgs_* "$SCRATCH"/dry_* "$SCRATCH"/repo_* "$SCRATCH"/docker_* "$SCRATCH"/fig150_* "$SCRATCH"/cmp_*
}

for s in "$@"; do "step_$s"; done
