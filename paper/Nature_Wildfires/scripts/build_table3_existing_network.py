#!/usr/bin/env python3
"""Compute the numbers of the Results paragraph 'Cost of maintaining or extending the
existing network': five-year cost and 2024 detection of the existing ALERTCalifornia
camera network and of drone-only networks (break-even annual cost per camera site,
the $21-126M five-year camera cost range, drone detection at $20/50/100M).

The script also prints these numbers as a LaTeX table. That table (former Table 3,
tab:existing) was removed from the paper on 2026-11-25; the numbers remain in the text.

Every number in the table is computed from committed repository data:
  cameras.json                                                    -> number of unique camera sites (699)
  paper/final_report/csv/alertcalifornia_2024_<r>km.csv           -> camera geometric bound, r = 10, 32 km
  paper/final_report/csv/benchmark_results_yearly_<B>M_2024_<TOP_TAG>.csv
                                                                  -> TOP drone detection, B = 20, 50, 100
plus the sourced literature parameters below (per-site-year camera costs, cited in the
table itself). The rules are identical to scripts/revision/T2b_existing_results.py
(which is not imported because it writes its outputs at import time):
  camera  : detected in {"1", "true", "t"}                      (as build_table2_alertcalifornia.py)
  drone   : device != "undetected" and delta_t >= 0             (as generate_final_report.py)
  within 1 h: delta_t == 0, denominator = all fires.

Output (default): paper/Nature_Wildfires/table3_existing_network.tex, the layout of the
former Table 3 (columns, labels, number formatting, caption). Not part of the paper.

Run from the project root (stdlib only):
    python paper/Nature_Wildfires/scripts/build_table3_existing_network.py
    python paper/Nature_Wildfires/scripts/build_table3_existing_network.py --out-dir /tmp/check
    python paper/Nature_Wildfires/scripts/build_table3_existing_network.py --stdout
    python paper/Nature_Wildfires/scripts/build_table3_existing_network.py --extended   # + diagnostics
    python paper/Nature_Wildfires/scripts/build_table3_existing_network.py --list-inputs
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
CAMERAS_JSON = REPO / "cameras.json"
OUT_DIR = REPO / "paper" / "Nature_Wildfires"
OUT_NAME = "table3_existing_network.tex"

# Per-fire TOP CSV set. To switch to the re-run CSVs, change this one constant
# (or pass --top-tag); file names are benchmark_results_yearly_<B>M_<YEAR>_<TOP_TAG>.csv.
TOP_TAG = "TOPGrowing_20260520_062339"

YEAR = 2024                 # out-of-sample year used in the table
RADII = (10, 32)            # camera radii shown in row (a), km
BUDGETS = (20, 50, 100)     # drone budgets, US$ million (five-year hardware TCO)
HORIZON_YEARS = 5

# Sourced per-site-year camera costs (US$), as cited in the table and in the Methods:
#   low : GovTech2025SantaFeAI (about $6,000/yr) and rev_tahoedonner2019 ($6K/yr maintenance)
#   high: MauiNews2024HawaiianElectric, $14M / 78 stations / 5 yr = $35,897, i.e. about $36,000
COST_LOW_USD = 6000
COST_HIGH_USD = int(round(14e6 / 78 / 5, -3))  # 36000

CAPTION_TITLE = (
    "Five-year cost and {year} detection of the existing camera network and of drone-only networks."
)
# One string per source line of the manuscript caption.
CAPTION_SENTENCES = [
    "Costs are in million US\\$ over five years. Detection is the share of the {n_fires} California ignitions of {year} (out-of-sample).",
    "Camera detection is the geometric upper bound of Table~\\ref{{tab:alertcalifornia}} (perfect detection within radius $r$), shown for {radii_math}; the camera model has no time dimension.",
    "Drone detection is simulated under our modeling assumptions (TOP routing; same runs as Table~\\ref{{tab:detection}}) and does not account for weather-related flight restrictions.",
    "Drone costs are hardware total cost of ownership (capital plus operation and maintenance) and exclude staffing and airspace authorization (Methods); including them would raise the break-even costs in row (a).",
    "The camera and drone detection measures are therefore not directly comparable with each other or with operational detection records.",
]


# ----------------------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------------------
def camera_csv(radius: int) -> Path:
    return CSV_DIR / f"alertcalifornia_{YEAR}_{radius}km.csv"


def drone_csv(budget: int, top_tag: str) -> Path:
    return CSV_DIR / f"benchmark_results_yearly_{budget}M_{YEAR}_{top_tag}.csv"


def input_paths(top_tag: str) -> list[Path]:
    return [CAMERAS_JSON] + [camera_csv(r) for r in RADII] + [drone_csv(b, top_tag) for b in BUDGETS]


def read_rows(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def n_unique_sites() -> int:
    """Unique camera sites, deduplicated by (longitude, latitude) exactly as
    code/benchmark_alertcalifornia.py::load_unique_camera_positions."""
    data = json.loads(CAMERAS_JSON.read_text())
    seen: set[tuple[float, float]] = set()
    for feat in data["features"]:
        lon = feat["properties"].get("longitude")
        lat = feat["properties"].get("latitude")
        if lon is None or lat is None:
            continue
        seen.add((float(lon), float(lat)))
    return len(seen)


def camera_stats(radius: int) -> tuple[int, int]:
    rows = read_rows(camera_csv(radius))
    k = sum(1 for r in rows if r["detected"].strip().lower() in ("1", "true", "t"))
    return len(rows), k


def drone_detected(row: dict) -> bool:
    try:
        dt = float(row["delta_t"])
    except ValueError:
        return False
    return row["device"].strip().lower() != "undetected" and dt >= 0


def drone_stats(budget: int, top_tag: str) -> tuple[int, int, int]:
    rows = read_rows(drone_csv(budget, top_tag))
    det = [r for r in rows if drone_detected(r)]
    k0 = sum(1 for r in det if float(r["delta_t"]) == 0)
    return len(rows), len(det), k0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ----------------------------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------------------------
def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}"


def thousands(x: int) -> str:
    """6000 -> 6{,}000 (LaTeX thousands separator used in the manuscript)."""
    return f"{x:,}".replace(",", "{,}")


def money_list(values: list[str]) -> str:
    """['a','b','c'] -> 'a, b and c'."""
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


def radii_math() -> str:
    parts = [f"$r={r}$\\,km" for r in RADII]
    return money_list(parts)


def build(top_tag: str) -> tuple[str, dict]:
    n_sites = n_unique_sites()
    cams = {r: camera_stats(r) for r in RADII}
    drones = {b: drone_stats(b, top_tag) for b in BUDGETS}

    n_fires_all = {n for n, _ in cams.values()} | {n for n, _, _ in drones.values()}
    if len(n_fires_all) != 1:
        sys.exit(f"inconsistent {YEAR} fire counts across inputs: {sorted(n_fires_all)}")
    n_fires = n_fires_all.pop()

    low_musd = round(n_sites * COST_LOW_USD * HORIZON_YEARS / 1e6)
    high_musd = round(n_sites * COST_HIGH_USD * HORIZON_YEARS / 1e6)
    breakeven = {b: b * 1e6 / (n_sites * HORIZON_YEARS) for b in BUDGETS}
    breakeven_txt = money_list([f"\\${thousands(int(round(v, -2)))}" for v in breakeven.values()])
    n_budgets_word = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(len(BUDGETS), str(len(BUDGETS)))

    cam_cell = "\\\\".join(f"$\\leq${pct(cams[r][1], cams[r][0])} ({r}\\,km)" for r in RADII)

    fmt = dict(year=YEAR, n_fires=n_fires, radii_math=radii_math())
    caption = (
        "\\caption{\\textbf{" + CAPTION_TITLE.format(**fmt) + "}\n"
        + "\n".join(s.format(**fmt) for s in CAPTION_SENTENCES)
        + "}"
    )

    lines = [
        "\\begin{table}[!t]",
        caption,
        "\\label{tab:existing}",
        "{\\small",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}p{0.22\\textwidth}p{0.37\\textwidth}ll@{}}",
        "\\toprule",
        "Option & Five-year cost (US\\$M) and basis & \\begin{tabular}[b]{@{}l@{}}Detected\\\\(\\%)\\end{tabular}"
        " & \\begin{tabular}[b]{@{}l@{}}Within\\\\1\\,h (\\%)\\end{tabular} \\\\",
        "\\midrule",
        f"\\raggedright (a) Maintain the existing ALERTCalifornia network ({n_sites} sites) &",
        (
            f"\\raggedright No published operating budget. Illustrative: {low_musd}--{high_musd}, from {n_sites} sites"
            f" $\\times$ \\${thousands(COST_LOW_USD)}--\\${thousands(COST_HIGH_USD)} per site-year $\\times$"
            f" {HORIZON_YEARS} years (reported per-station costs"
            "~\\cite{GovTech2025SantaFeAI,rev_tahoedonner2019,MauiNews2024HawaiianElectric};"
            " the upper figure also covers installation and around-the-clock monitoring)."
            f" Break-even with the {n_budgets_word} drone budgets below: {breakeven_txt} per site-year. &"
        ),
        f"\\begin{{tabular}}[t]{{@{{}}l@{{}}}}{cam_cell}\\end{{tabular}} & Not modeled \\\\",
        "\\addlinespace",
    ]
    for b in BUDGETS:
        n, k, k0 = drones[b]
        lines.append(
            f"\\raggedright (b) Drones only, \\${b}M & {b} (hardware total cost of ownership) & {pct(k, n)} & {pct(k0, n)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular*}", "}", "\\end{table}"]
    tex = "\n".join(lines) + "\n"

    numbers = dict(
        n_sites=n_sites, n_fires=n_fires, cost_low_usd=COST_LOW_USD, cost_high_usd=COST_HIGH_USD,
        maintain_5yr_musd=[n_sites * COST_LOW_USD * HORIZON_YEARS / 1e6, n_sites * COST_HIGH_USD * HORIZON_YEARS / 1e6],
        breakeven_per_site_year_usd={f"{b}M": v for b, v in breakeven.items()},
        camera={f"{r}km": dict(n=n, detected=k, pct=100 * k / n, wilson95=[100 * x for x in wilson(k, n)])
                for r, (n, k) in cams.items()},
        drone={f"{b}M": dict(n=n, detected=k, dt0=k0, pct=100 * k / n, within1h_pct=100 * k0 / n,
                             wilson95=[100 * x for x in wilson(k, n)],
                             within1h_wilson95=[100 * x for x in wilson(k0, n)])
               for b, (n, k, k0) in drones.items()},
        top_tag=top_tag,
    )
    return tex, numbers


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
                    help="also print unrounded values, n and Wilson 95%% CIs behind every cell")
    ap.add_argument("--list-inputs", action="store_true", help="list input files with their git status and exit")
    ap.add_argument("--require-committed", action="store_true",
                    help="exit with an error if any input is untracked or has uncommitted changes")
    a = ap.parse_args()

    status = git_status(input_paths(a.top_tag))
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

    tex, numbers = build(a.top_tag)
    if a.stdout:
        sys.stdout.write(tex)
    else:
        a.out_dir.mkdir(parents=True, exist_ok=True)
        out = a.out_dir / OUT_NAME
        out.write_text(tex)
        print(f"Wrote {out}")
    if a.extended:
        print(json.dumps(numbers, indent=1), file=sys.stderr if a.stdout else sys.stdout)


if __name__ == "__main__":
    main()
