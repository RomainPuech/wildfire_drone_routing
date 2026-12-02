#!/usr/bin/env python3
"""Build Table 1 (detection rates) pooled across all benchmark years.

Each (budget, strategy) cell pools the per-fire rows from every benchmark year
(2021–2024) and reports the overall detection rate with a 95% Wilson score
interval and the within-1h share (Delta t = 0). Detection rates and confidence
intervals are computed over the full pooled fire population (each fire is one
trial), not by averaging per-year percentages.

The default output is the manuscript Table 1 exactly (columns, labels, number
formatting and caption, including the revision caption P-T9-6). ``--extended``
writes the older working layout, which adds the mean detection delay over
detected fires and the pooled fire count per cell.

Reuses the canonical CSV specs and routing aggregation from
``paper/final_report/generate_final_report.py`` so the table, the markdown
report (§2), and Figure 3 stay numerically identical.

Per-fire CSV set: ``CSV_SUFFIX`` below (or ``--csv-suffix``) switches to an
alternative set of per-fire CSVs (e.g. ``_complete`` for the re-run that fills
the two TOP fires missing at $75M and $100M). For each cell and year, a file
named ``benchmark_results_yearly_{budget}M_{year}_{strategy}_<tail>{suffix}.csv``
or ``benchmark_results_yearly_{budget}M_{year}_{strategy}{suffix}.csv`` (no
tail) in the CSV directory replaces the default file; every substitution is
printed. The run stops with an error if a suffix is set and either no file
matches at all or more than one file matches for some cell and year.
``--csv-dir`` points at another CSV directory.

Run from the project root:
    python paper/Nature_Wildfires/scripts/build_table1_detection.py
    python paper/Nature_Wildfires/scripts/build_table1_detection.py --out /tmp/t1.tex
    python paper/Nature_Wildfires/scripts/build_table1_detection.py --extended
    python paper/Nature_Wildfires/scripts/build_table1_detection.py --csv-suffix <suffix>
        (stops with FireSetMismatchError if a selected 2021 file lacks the 55 restored fires,
         e.g. --csv-suffix _complete)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "paper" / "final_report"))

from generate_final_report import (  # noqa: E402
    CSV_DIR,
    ROUTING_CSV_SPECS,
    ROUTING_CSV_VARIANTS,
    ROUTING_YEARS,
    check_2021_fire_set,
    load_rows_multi,
    routing_block,
)

OUT_PATH = REPO / "paper" / "Nature_Wildfires" / "table1_detection.tex"

BUDGET_ORDER = [20, 50, 75, 100, 500]

# Per-fire CSV set. "" = the default files of ROUTING_CSV_SPECS (resolved by
# generate_final_report.resolve_routing_csv: the _complete / _plus55 variants, so
# every cell pools the full 2021-2024 set). A suffix (e.g. "_complete") forces one
# variant per cell; the pooled 2021 file must still hold exactly the fires of
# California2021Dataset/scenarii (check_2021_fire_set), so a suffix that selects a
# pre-T23 981-fire 2021 file stops with FireSetMismatchError.
CSV_SUFFIX = ""

# Strategy names in the CSVs -> labels printed in the manuscript.
STRATEGY_LABELS = {"TOPGrowing": "TOP"}


def _fmt_det(p: float, ci: tuple[float, float] | None) -> str:
    if ci is None:
        return f"{100 * p:.1f}"
    return f"{100 * p:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _fmt_count_tex(n: int) -> str:
    """3693 -> 3{,}693 (math-mode thousands separator)."""
    return f"{n:,}".replace(",", "{,}")


def _resolve_paths(
    budget: int, strat: str, paths: list[Path], csv_dir: Path, suffix: str
) -> tuple[list[Path], list[tuple[Path, Path]], list[str]]:
    """Return the per-year paths for one cell, applying csv_dir and suffix.

    Also returns the substitutions made and one message per ambiguous
    (budget, year, strategy), i.e. where more than one file matches the suffix.
    """
    out: list[Path] = []
    subs: list[tuple[Path, Path]] = []
    ambiguous: list[str] = []
    for year, default in zip(ROUTING_YEARS, paths):
        base = csv_dir / default.name
        if suffix:
            stem = f"benchmark_results_yearly_{budget}M_{year}_{strat}"
            # with a tail (e.g. a run stamp) before the suffix, or without one
            matches = sorted(
                set(csv_dir.glob(f"{stem}_*{suffix}.csv")) | set(csv_dir.glob(f"{stem}{suffix}.csv"))
            )
            if len(matches) == 1:
                subs.append((base, matches[0]))
                out.append(matches[0])
                continue
            if len(matches) > 1:
                ambiguous.append(
                    f"{len(matches)} files match suffix {suffix!r} for ${budget}M {year} {strat} "
                    "(ambiguous): " + ", ".join(m.name for m in matches)
                )
        out.append(base)
    return out, subs, ambiguous


def build_table(out_path: Path, extended: bool, csv_dir: Path, suffix: str) -> None:
    # budget -> ordered list of (strategy, stats)
    cells: dict[int, list[tuple[str, dict]]] = {b: [] for b in BUDGET_ORDER}
    all_subs: list[tuple[Path, Path]] = []
    all_ambiguous: list[str] = []
    for budget, strat, _mode, paths in ROUTING_CSV_SPECS:
        paths, subs, ambiguous = _resolve_paths(budget, strat, paths, csv_dir, suffix)
        all_subs += subs
        all_ambiguous += ambiguous
        # The pooled 2021 file must hold exactly the deposited 2021 fires (also with
        # --csv-dir / --csv-suffix); raises FireSetMismatchError otherwise.
        for year, path in zip(ROUTING_YEARS, paths):
            if year == 2021 and path.is_file():
                check_2021_fire_set(path)
        rows = load_rows_multi(paths)
        # n_disc only affects the (unused) among-discoverable column; pass 0.
        cells[budget].append((strat, routing_block(rows, 0)))

    for old, new in all_subs:
        print(f"CSV substitution: {old.name} -> {new.name}", file=sys.stderr)
    if all_ambiguous:
        for msg in all_ambiguous:
            print(f"ERROR: {msg}", file=sys.stderr)
        sys.exit(f"ERROR: --csv-suffix {suffix!r} is ambiguous for {len(all_ambiguous)} cell-year(s) in "
                 f"{csv_dir}; remove the extra files or use a more specific suffix. Nothing written.")
    if suffix and not all_subs:
        sys.exit(f"ERROR: --csv-suffix {suffix!r} matched no per-fire CSV in {csv_dir}")

    yr = f"{ROUTING_YEARS[0]}\\textendash{ROUTING_YEARS[-1]}"
    n_cells = {(b, s): st["n"] for b, col in cells.items() for s, st in col}
    n_max = max(n_cells.values())
    short = {k: v for k, v in n_cells.items() if v < n_max}
    for (b, s), n in sorted(short.items()):
        print(
            f"WARNING: ${b}M {s} pools {n:,} fires, fewer than the {n_max:,} of the "
            "full population stated in the caption",
            file=sys.stderr,
        )

    lines: list[str] = [
        f"% Table 1 — Detection rates across strategies and budgets ({ROUTING_YEARS[0]}–{ROUTING_YEARS[-1]}, pooled over all fires)",
        "% Generated by paper/Nature_Wildfires/scripts/build_table1_detection.py",
        "% Pooled per-fire across years (base runs 75M: 20260522_170454; 500M eps1 + T20 ground-sensor opt-cell fix: "
        "20260523_212551_sensorfix; others: 20260520_062339); each per-year file is the first existing of "
        + ", ".join(f"<run>{v}" for v in ROUTING_CSV_VARIANTS)
        + " (ROUTING_CSV_VARIANTS / resolve_routing_csv in generate_final_report.py)",
        "% Confidence intervals: 95% Wilson score interval on the pooled fire population",
    ]
    if suffix:
        lines.append(f"% Per-fire CSV set: suffix {suffix!r} ({len(all_subs)} files substituted)")

    if extended:
        n_values = sorted(set(n_cells.values()))
        n_label = (
            f"{n_values[0]:,}" if len(n_values) == 1
            else f"{min(n_values):,}\\textendash{max(n_values):,}"
        )
        lines += [
            "\\begin{table}[!t]",
            "\\caption{Detection performance across routing strategies and deployment budgets,",
            f"  pooled over California wildfire years {yr} (\\(n = {n_label}\\) fires per cell).",
            "  Rates are computed over the full pooled fire population, not by averaging per-year rates.",
            "  \\emph{Det.\\ rate}: overall detection rate with 95\\% Wilson score interval.",
            "  \\emph{Within 1\\,h}: share of all fires detected within the first hour after ignition (\\(\\Delta t = 0\\)).",
            "  \\emph{Mean $\\Delta t$}: mean detection delay (hours) over detected fires only.",
            "  TOP, MaxCov and LinearMinTime are the drone-routing strategies defined in Study design and Methods.}",
            "\\label{tab:detection}",
            "\\begin{tabular}{@{}llrrrr@{}}",
            "\\toprule",
            "Budget & Strategy & Det.\\ rate (\\%) & Within 1\\,h (\\%) & Mean $\\Delta t$ (h) & $n$ fires \\\\",
            "\\midrule",
        ]
    else:
        lines += [
            "\\begin{table}[!t]",
            "\\caption{Detection performance across routing strategies and deployment budgets,",
            f"pooled over California wildfire years {yr} (\\(n = {_fmt_count_tex(n_max)}\\) fires).",
            "Rates are computed over the full pooled fire population.",
            "\\emph{Det.\\ rate}: overall detection rate with 95\\% Wilson score interval.",
            "\\emph{Within 1\\,h}: share of all fires detected within the first hour after ignition (\\(\\Delta t = 0\\)). TOP, MaxCov and LinearMinTime are the drone-routing strategies defined in Study design and Methods.}",
            "\\label{tab:detection}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrr@{}}",
            "\\toprule",
            "Budget & Strategy & Det.\\ rate (\\%) & Within 1\\,h (\\%) \\\\",
            "\\midrule",
        ]

    for bi, budget in enumerate(BUDGET_ORDER):
        for si, (strat, st) in enumerate(cells[budget]):
            det = _fmt_det(st["p"], st["ci_p"])
            w1h = f"{100 * st['within1h_p']:.1f}"
            label = STRATEGY_LABELS.get(strat, strat)
            if extended:
                # older working layout: aligned columns, CSV strategy names
                budget_cell = f"\\${budget}M" if si == 0 else ""
                row = f"{budget_cell} & {strat:<14} & {det} & {w1h}"
            else:
                budget_cell = f"\\${budget}M " if si == 0 else ""
                row = f"{budget_cell}& {label} & {det} & {w1h}"
            if extended:
                mdt = "---" if math.isnan(st["mean_dt"]) else f"{st['mean_dt']:.2f}"
                row += f" & {mdt} & {st['n']}"
            lines.append(row + " \\\\")
        if bi != len(BUDGET_ORDER) - 1:
            lines.append("\\addlinespace")

    lines += [
        "\\bottomrule",
        "\\end{tabular}" if extended else "\\end{tabular*}",
        "\\end{table}",
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(lines)} lines, {'extended' if extended else 'manuscript'} layout)")
    print(f"Years pooled: {ROUTING_YEARS}; n per cell: {min(n_cells.values()):,}-{n_max:,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=OUT_PATH, help=f"output .tex (default: {OUT_PATH})")
    ap.add_argument(
        "--extended", action="store_true",
        help="older working layout with Mean Delta t and n columns (default: manuscript layout)",
    )
    ap.add_argument("--csv-dir", type=Path, default=CSV_DIR, help=f"per-fire CSV directory (default: {CSV_DIR})")
    ap.add_argument(
        "--csv-suffix", default=CSV_SUFFIX,
        help="use benchmark_results_yearly_{budget}M_{year}_{strategy}[_*]SUFFIX.csv where one exists; "
        "exits non-zero if none matches at all or several match one cell-year "
        f"(default: CSV_SUFFIX = {CSV_SUFFIX!r})",
    )
    args = ap.parse_args()
    build_table(args.out, args.extended, args.csv_dir, args.csv_suffix)


if __name__ == "__main__":
    main()
