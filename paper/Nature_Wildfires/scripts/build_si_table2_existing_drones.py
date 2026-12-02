#!/usr/bin/env python3
"""Build Supplementary Table 2 (tab:si_existing_drones): detection of 2024 ignitions by the
existing camera network, by drone networks alone and by drone networks placed around the
existing cameras (T22, scenario S1).

Every number is computed from committed repository data:
  paper/final_report/csv/benchmark_results_yearly_<B>M_2024_<TOP_TAG>.csv  -> drones only (paper runs)
  paper/final_report/csv/alertcalifornia_2024_<r>km.csv                    -> cameras only (Table 2 rule)
  results/revision/T22/raw/variants/S1_r<r>_<B>M/uncovered_fires.txt       -> 2024 fires outside camera range
  results/revision/T22/raw/results/replay_S1_r<r>_<B>M.csv                 -> drone simulation of those fires
  results/revision/T22/raw/placements/S1_r<r>_<B>M.json                    -> budget used, ground sensors
The rules are those of scripts/revision/T22_aggregate.py (not imported: it needs the uncommitted
scratch inputs, --inputs <scratch>/T22_inputs, which this table does not use):
  * an ignition within radius r of an existing camera site counts as detected at Delta t = 0;
  * otherwise detected iff device != "undetected" and delta_t >= 0; within 1 h iff delta_t == 0;
  * percentages over all 2024 ignitions, 95% Wilson intervals.
Cameras-only coverage is read from the Table 2 CSVs and checked, fire by fire, against the
T22 uncovered-fire lists.

Output (default): paper/Nature_Wildfires/si_table2_existing_drones.tex, the manuscript layout of
Supplementary Table 2 (columns, labels, number formatting, caption), without the teal revision
markup used in the Overleaf draft. In sn-supplementary.tex the table sits inside the
"\\renewcommand{\\tablename}{Supplementary Table}" group after tab:pyrologix_quality.

Run from the project root (stdlib only):
    python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py
    python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py --out-dir /tmp/check
    python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py --stdout
    python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py --extended   # + devices, cost, MIP gap
    python paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py --list-inputs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CSV_DIR = REPO / "paper" / "final_report" / "csv"
T22_RAW = REPO / "results" / "revision" / "T22" / "raw"
OUT_DIR = REPO / "paper" / "Nature_Wildfires"
OUT_NAME = "si_table2_existing_drones.tex"

# Per-fire TOP CSV set for the drones-only rows. To switch to the re-run CSVs, change this one
# constant (or pass --top-tag); file names are benchmark_results_yearly_<B>M_<YEAR>_<TOP_TAG>.csv.
TOP_TAG = "TOPGrowing_20260520_062339"

YEAR = 2024
RADII = (10, 32)
BUDGETS = (20, 50, 100)
BUDGET_TOL_M = 1e-6   # budget counted as fully spent if budget_used >= budget - tol

CAPTION = (
    "\\caption{\\textbf{Detection of {year} ignitions by the existing camera network, by drone networks alone"
    " and by drone networks placed around the existing cameras.}"
    " Camera coverage uses the geometric rule of Table~2 of the main text (an ignition within radius $r$ of one"
    " of the {n_sites} ALERTCalifornia sites counts as detected within the first hour)."
    " Drone-only rows are the main-text networks."
    " In the cameras + drones rows, the placement and TOP routing models are re-run with the camera sites held"
    " fixed and the ignition risk within their range removed from the objective (Methods)."
    " $n = {n_fires}$ ignitions; brackets give 95\\% Wilson confidence intervals.{underspend}}"
)


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------
def drone_csv(budget: int, top_tag: str) -> Path:
    return CSV_DIR / f"benchmark_results_yearly_{budget}M_{YEAR}_{top_tag}.csv"


def camera_csv(radius: int) -> Path:
    return CSV_DIR / f"alertcalifornia_{YEAR}_{radius}km.csv"


def s1_name(radius: int, budget: int) -> str:
    return f"S1_r{radius}_{budget}M"


def s1_paths(radius: int, budget: int) -> dict[str, Path]:
    name = s1_name(radius, budget)
    return dict(uncovered=T22_RAW / "variants" / name / "uncovered_fires.txt",
                replay=T22_RAW / "results" / f"replay_{name}.csv",
                placement=T22_RAW / "placements" / f"{name}.json")


def input_paths(top_tag: str) -> list[Path]:
    paths = [drone_csv(b, top_tag) for b in BUDGETS] + [camera_csv(r) for r in RADII]
    for r in RADII:
        for b in BUDGETS:
            paths += list(s1_paths(r, b).values())
    return paths


def read_rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def det_rule(row: dict) -> tuple[bool, bool]:
    """(detected, within 1 h), identical to scripts/revision/T22_aggregate.py::det_rule."""
    dt = float(row["delta_t"])
    return row["device"] != "undetected" and dt >= 0, dt == 0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def n_unique_sites() -> int:
    """Unique camera sites in cameras.json (dedup by lon/lat, as code/benchmark_alertcalifornia.py)."""
    data = json.loads((REPO / "cameras.json").read_text())
    seen = set()
    for feat in data["features"]:
        lon, lat = feat["properties"].get("longitude"), feat["properties"].get("latitude")
        if lon is not None and lat is not None:
            seen.add((float(lon), float(lat)))
    return len(seen)


# ----------------------------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------------------------
def cell(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def musd(x: float) -> str:
    """44.900000000000006 -> '44.9', 49.95 -> '49.95', 50.0 -> '50'."""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def join_and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def underspend_sentence(radius: int, s1: dict) -> str:
    """Sentence on the S1 runs at this radius that leave budget unspent (from the placement JSONs)."""
    under = [b for b in BUDGETS if s1[(radius, b)]["budget_used"] < b - BUDGET_TOL_M]
    if not under:
        return ""
    spent = join_and([f"\\${musd(s1[(radius, b)]['budget_used'])} million of the \\${b} million budget" for b in under])
    ground = join_and([str(s1[(radius, b)]["n_ground"]) for b in under])
    return (f" At $r = {radius}$~km the optimizer spends only {spent}, and places {ground} ground sensors,"
            " because little residual risk remains.")


# ----------------------------------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------------------------------
def build(top_tag: str) -> tuple[str, list[dict]]:
    # Drones only (paper runs)
    s0 = {}
    for b in BUDGETS:
        rows = read_rows(drone_csv(b, top_tag))
        s0[b] = {r["scenario_name"]: det_rule(r) for r in rows}
    fire_sets = {frozenset(v) for v in s0.values()}
    if len(fire_sets) != 1:
        sys.exit("drone-only CSVs do not cover the same 2024 fires")
    fires = next(iter(fire_sets))
    n = len(fires)

    # Cameras only (Table 2 CSVs), checked against the T22 uncovered-fire lists
    cam_covered = {}
    for r in RADII:
        rows = read_rows(camera_csv(r))
        cov = {x["fire_name"] for x in rows if x["detected"].strip().lower() in ("1", "true", "t")}
        if {x["fire_name"] for x in rows} != fires:
            sys.exit(f"camera CSV r={r} km does not cover the same fires as the drone CSVs")
        cam_covered[r] = cov

    # Cameras + drones (T22 S1)
    s1 = {}
    for r in RADII:
        for b in BUDGETS:
            p = s1_paths(r, b)
            unc = set(p["uncovered"].read_text().split())
            if unc != fires - cam_covered[r]:
                sys.exit(f"{s1_name(r, b)}: uncovered-fire list differs from the Table 2 camera CSV (r={r} km)")
            rep = {x["scenario_name"]: det_rule(x) for x in read_rows(p["replay"])}
            if set(rep) != unc:
                sys.exit(f"{s1_name(r, b)}: replay fires ({len(rep)}) != uncovered fires ({len(unc)})")
            pl = json.loads(p["placement"].read_text())
            n_cam = n - len(unc)
            s1[(r, b)] = dict(det=n_cam + sum(d for d, _ in rep.values()),
                              dt0=n_cam + sum(h for _, h in rep.values()),
                              cam=n_cam, budget_used=pl["solver"]["budget_used"],
                              n_ground=len(pl["ground_sensor_locations"]),
                              n_stations=len(pl["charging_station_locations"]),
                              n_drones=sum(pl["drones_per_charging_station"]),
                              mip_status=pl["solver"].get("status"), mip_gap_pct=pl["solver"].get("gap_pct"))

    body: list[str] = []
    diag: list[dict] = []
    for b in BUDGETS:
        k = sum(d for d, _ in s0[b].values())
        k0 = sum(h for _, h in s0[b].values())
        body.append(f"-- & Drones only & \\${b}M & {cell(k, n)} & {cell(k0, n)} \\\\")
        diag.append(dict(row=f"drones only ${b}M", n=n, det=k, dt0=k0))
    for r in RADII:
        body.append("\\midrule")
        k = len(cam_covered[r])
        body.append(f"{r} km & Cameras only & -- & {cell(k, n)} & {cell(k, n)} \\\\")
        diag.append(dict(row=f"cameras only r={r} km", n=n, det=k, dt0=k))
        for b in BUDGETS:
            x = s1[(r, b)]
            body.append(f"{r} km & Cameras + drones & \\${b}M & {cell(x['det'], n)} & {cell(x['dt0'], n)} \\\\")
            diag.append(dict(row=f"cameras + drones r={r} km ${b}M", n=n, **x))

    underspend = "".join(underspend_sentence(r, s1) for r in RADII)
    caption = (CAPTION.replace("{year}", str(YEAR)).replace("{n_sites}", str(n_unique_sites()))
               .replace("{n_fires}", str(n)).replace("{underspend}", underspend))
    lines = [
        "\\begin{table}[!ht]",
        caption,
        "\\label{tab:si_existing_drones}",
        "{\\small",
        "\\begin{tabular}{@{}llccc@{}}",
        "\\toprule",
        "\\textbf{Camera radius} & \\textbf{Configuration} & \\textbf{Budget} & \\textbf{Detected (\\%)}"
        " & \\textbf{Within 1\\,h (\\%)} \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "}",
        "\\end{table}",
    ]
    return "\n".join(lines) + "\n", diag


# ----------------------------------------------------------------------------------------------
# Committed-input check
# ----------------------------------------------------------------------------------------------
NO_GIT = "unknown (no git repository)"


def in_git_work_tree() -> bool:
    """True if REPO is inside a git work tree (False for a release zip / archive, or without git)."""
    try:
        r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--is-inside-work-tree"],
                           capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return r.returncode == 0 and r.stdout.strip() == "true"


def git_status(paths: list[Path]) -> list[tuple[Path, str]]:
    """Return (path, status) for each input: 'committed', 'modified', 'untracked', 'missing'
    or NO_GIT when the project is not a git work tree (then --require-committed is not enforced)."""
    out = []
    in_git = in_git_work_tree()
    for p in paths:
        if not p.exists():
            out.append((p, "missing"))
            continue
        if not in_git:
            out.append((p, NO_GIT))
            continue
        rel = str(p.relative_to(REPO))
        try:
            tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch", rel],
                                     capture_output=True, text=True).returncode == 0
            dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", rel],
                                   capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            out.append((p, "unknown (git not found)"))
            continue
        out.append((p, "untracked" if not tracked else ("modified" if dirty else "committed")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help=f"directory for {OUT_NAME} (default: {OUT_DIR})")
    ap.add_argument("--stdout", action="store_true", help="print the LaTeX to stdout instead of writing a file")
    ap.add_argument("--top-tag", default=TOP_TAG,
                    help=f"suffix of the per-fire TOP CSVs, <B>M_{YEAR}_<tag>.csv (default: {TOP_TAG})")
    ap.add_argument("--extended", action="store_true",
                    help="also print counts, budget used, devices and MIP status behind every row")
    ap.add_argument("--list-inputs", action="store_true", help="list input files with their git status and exit")
    ap.add_argument("--require-committed", action="store_true",
                    help="exit with an error if any input is untracked or has uncommitted changes")
    a = ap.parse_args()

    status = git_status(input_paths(a.top_tag) + [REPO / "cameras.json"])
    if a.list_inputs:
        for p, s in status:
            print(f"{s:10s} {p.relative_to(REPO)}")
        return
    missing = [p for p, s in status if s == "missing"]
    if missing:
        sys.exit("missing input(s):\n  " + "\n  ".join(str(p.relative_to(REPO)) for p in missing))
    if any(s == NO_GIT for _, s in status):
        # Release archive without .git: provenance cannot be checked, so no per-file warnings.
        print(f"NOTE: {REPO} is not a git work tree; input commit status not checked", file=sys.stderr)
    bad = [(p, s) for p, s in status if s not in ("committed", NO_GIT)]
    for p, s in bad:
        print(f"WARNING: input {p.relative_to(REPO)} is {s}", file=sys.stderr)
    if bad and a.require_committed:
        sys.exit(1)

    tex, diag = build(a.top_tag)
    if a.stdout:
        sys.stdout.write(tex)
    else:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        out = a.out_dir / OUT_NAME
        out.write_text(tex)
        print(f"Wrote {out}")
    if a.extended:
        stream = sys.stderr if a.stdout else sys.stdout
        for d in diag:
            print(json.dumps(d), file=stream)


if __name__ == "__main__":
    main()
