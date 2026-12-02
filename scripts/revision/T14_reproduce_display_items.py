#!/usr/bin/env python3
"""T14.3 - Regenerate every data-based display item of the paper from a code
tree and compare with the manuscript files.

Two uses:
  * revised paper (default): --code-root = export of the revision tree (git archive HEAD),
    reference figures in results/revision/T13/pdf (Figs. 2-5) and
    results/revision/T13/fig6_v2/four_panel (Fig. 6, four panels fig01-fig04, written by the
    explainer with FIG6_LAYOUT=four), reference tables in --tables-dir (the read-only copies
    of the live Overleaf tables), results written to results/revision/T14/release/;
  * submitted paper: --code-root = archived code (Zenodo 10.5281/zenodo.21359445,
    identical to GitHub public-release @107af22), --submitted-fig6, reference figures
    in <manuscript-dir>/Figures/pdf (four Fig. 6 panels fig01-fig04). The evidence for the
    submitted tables is the 2026-11-23 run in results/revision/T14/display_items_check.csv:
    the archived table generators print an older layout (no output flags; Suppl. Table 2
    did not exist), so a rerun reports their text against --tables-dir as differing.
  The revised paper has no Table 3 (tab:existing, removed 2026-11-25; Table 3 is again the
  notation table, which has no generator). build_table3_existing_network.py still computes
  the numbers of the Results paragraph 'Cost of maintaining or extending the existing
  network' but is not checked here, since its LaTeX table is not in the paper.

Display items (revised numbering) and their generators:
  Fig. 2   paper/Nature_Wildfires/make_figure3_frontier.py
  Fig. 3   paper/figure4/generate_placement_composite_figure.py
  Fig. 4   paper/figure5bis/make_figure5bis_breakeven_lines.py
  Fig. 5   paper/figure6/generate_alertcalifornia_composite_figure.py
  Fig. 6   code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py
           (needs the Zenodo data record; fetch with T14_fetch_fig6_inputs.py). Four panels
           fig01_pyrologix_california_boundary, fig02_pyrologix_exclude_urban,
           fig03_pyrologix_exclude_always_unburnable, fig04_pyrologix_components_ge_9km2
           (revised tree: FIG6_LAYOUT=four is passed; the archived tree writes these four by
           default). --fig6-two-panel instead expects the T13 two-panel draft fig6a/fig6b
           (FIG6_LAYOUT=two, references in results/revision/T13/fig6_v2/two_panel). FIG6_DATA_DIR /
           FIG6_D1_DIR / FIG6_USFS_CSV set in the environment are passed through.
  Table 1  paper/Nature_Wildfires/scripts/build_table1_detection.py --out    vs table1_detection.tex
  Table 2  paper/Nature_Wildfires/scripts/build_table2_alertcalifornia.py --out-dir
                                                                          vs table2_alertcalifornia.tex
  Suppl. Table 1  paper/Nature_Wildfires/scripts/compute_pyrologix_quality.py --force --out-dir
                                                                          vs supp_tab_pyrologix_quality.tex
  Suppl. Table 2  paper/Nature_Wildfires/scripts/build_si_table2_existing_drones.py --out-dir
                                                                          vs supp_tab_si_existing_drones.tex
Fig. 1 (schematic), the notation table (tab:infra_overview) and the parameter-values table
(tab:benchmark_params, table4_parameters.tex in the live snapshot) contain no computed data
and have no generator.

Tables. Every current generator writes into <out-dir>/regenerated/tables/ (its --out /
--out-dir flag), so the code root is not modified; a current generator that exits without
writing the expected file is reported as "no output (...)". Only with --submitted-fig6 is an
archived generator without such a flag accepted: one that ignores the flag (exit 0) or one
that rejects it ("unrecognized arguments", then rerun without it) writes its file into
<code-root>/paper/Nature_Wildfires/, which IS modified; that file, if this run wrote it, is
copied into regenerated/tables/. Without --tables-dir the tables are regenerated but not
compared ("not compared"). Two comparisons with the file of the same item in --tables-dir:
  comparison      the TEXT. Both files are normalised, then must be identical:
                  1. remove every group "{\\color{teal}...}", keeping its (brace-matched)
                     content, then every remaining "\\color{teal}";
                  2. drop every line that is entirely a comment (first non-blank character %);
                  3. remove the wrappers \\revR{...} and \\revD{...}, keeping their content
                     (brace-matched, nested braces allowed);
                  4. collapse every run of whitespace to one space and strip both ends.
  numeric_tokens  secondary: the numbers (regex \\d+(\\.\\d+)?, after removing "{,}"
                  thousands separators) of the normalised text between \\toprule and
                  \\bottomrule (whole text if absent), compared as a sequence.

Usage:
    # revised paper: code tree = git archive HEAD; Fig. 6 inputs fetched into a SEPARATE
    # folder (see the caveat below) and passed with FIG6_DATA_DIR / FIG6_D1_DIR
    python scripts/revision/T14_fetch_fig6_inputs.py --code-root <fig6-inputs>
    FIG6_DATA_DIR=<fig6-inputs>/code/dataset_creation/nature_dataset_creation/data \
    FIG6_D1_DIR=<fig6-inputs>/California2020Dataset_Day1 \
    python scripts/revision/T14_reproduce_display_items.py \
        --code-root <git archive HEAD> \
        --python /opt/anaconda3/envs/wf/bin/python --with-fig6 \
        --tables-dir <folder with the live Overleaf tables> \
        --out-dir results/revision/T14/release
    # submitted paper (as run first on 2026-11-23)
    python scripts/revision/T14_reproduce_display_items.py \
        --code-root <unpacked Zenodo code archive> \
        --python /opt/anaconda3/envs/wf/bin/python \
        --manuscript-dir <folder with sn-article.tex, table*.tex, Figures/pdf/> \
        --with-fig6 --submitted-fig6
    # re-compare already regenerated figures and tables only (no generator run); same
    # --out-dir, --figures-dir, --fig6-figures-dir, --tables-dir and Fig. 6 mode as the run
    # being re-compared:
    python scripts/revision/T14_reproduce_display_items.py --compare-only \
        [--manuscript-dir <folder>] [--figures-dir <folder>] [--tables-dir <folder>] \
        [--out-dir <folder>] [--submitted-fig6 | --fig6-two-panel]
    --compare-only re-compares a table row only if the CSV has a numeric_tokens column (an
    older CSV holds hand-checked table verdicts and no regenerated/tables/; those rows and the
    CSV's own columns are kept as they are). A table file missing from regenerated/tables/
    then gives "no output".

Exit status: 0 if every compared item reproduces exactly (table text identical, figure
pixel-identical) and every generator exited 0; 1 otherwise (any difference, "no output",
"no reference", generator not in the tree, non-zero generator exit); 2 for a usage error.
Tables "not compared" (no --tables-dir) do not count either way. The CSV is written first.

Caveat, state outline of Figs. 3 and 5 (as of 2026-11-25). Both boundary loaders
(code/plot_alertcalifornia_coverage.py::_load_ca_boundary for Fig. 5 and
visualize_sensor_placement_2021.py::california_boundary_pixel_paths for Fig. 3) read the
TIGER tract shapefile code/dataset_creation/nature_dataset_creation/data/tl_2024_06_tract/
first and the shipped ca_boundary_wgs84.geojson only if it is absent. The T13 reference PDFs
were made without the shapefile. Running T14_fetch_fig6_inputs.py --code-root <the code tree
itself> puts the shapefile there, and Figs. 3 and 5 then differ from the references along the
state border (2026-11-25: 0.005% and 0.022% of pixels by >32/255). Hence the separate
<fig6-inputs> folder above; the script prints a warning when the shapefile is in the tree.

Limit: this regenerates the display items from the deposited per-fire results,
placements and break-even outputs. It does not re-run the upstream Julia/Gurobi
placement and routing optimization (that needs Julia and a Gurobi licence).

Reference figures. --figures-dir (Figs. 2-5) defaults to <manuscript-dir>/Figures/pdf with
--submitted-fig6 and to results/revision/T13/pdf otherwise. --fig6-figures-dir (Fig. 6)
defaults to the --figures-dir value with --submitted-fig6, to results/revision/T13/fig6_v2/two_panel with
--fig6-two-panel and to results/revision/T13/fig6_v2/four_panel otherwise.

Outputs (--out-dir). The default follows the mode: results/revision/T14/ with
--submitted-fig6 (the evidence for the submitted paper), results/revision/T14/revised/ with
--fig6-two-panel (the 2026-11-23 rerun on the two-panel draft) and
results/revision/T14/release/ otherwise (final four-panel Fig. 6). A run into a folder that
holds another mode's evidence is refused: results/revision/T14/ needs --submitted-fig6, and
.../T14/revised/ and .../T14/revised_no_tract_shp/ (both 2026-11-23) need --fig6-two-panel,
so an old command line cannot overwrite them. A missing reference PDF or table is reported
as "no reference", and a reference or regenerated table with unbalanced \\revR{ / \\revD{
braces as "... not parseable", in the CSV instead of stopping the run.
    display_items_check.csv   one row per item: generator, exit code, comparison, numeric_tokens
    diff_<figure>.png         overlay (reference figure in grey, differing pixels red)
    regenerated/pdf/, regenerated/tables/, regenerated/logs/
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_SUBMITTED = REPO / "results" / "revision" / "T14"   # evidence for the submitted paper
OUT_REVISED = OUT_SUBMITTED / "revised"                  # 2026-11-23 rerun, two-panel Fig. 6 draft
OUT_RELEASE = OUT_SUBMITTED / "release"                  # final revised paper, four-panel Fig. 6
OUT = OUT_SUBMITTED                                      # set in main() from --out-dir
# folders holding one mode's evidence: a run in another mode into them is refused
EVIDENCE = {OUT_SUBMITTED: "submitted", OUT_REVISED: "two",
            OUT_SUBMITTED / "revised_no_tract_shp": "two"}
MODE_FLAG = {"submitted": "--submitted-fig6", "two": "--fig6-two-panel",
             "four": "neither --submitted-fig6 nor --fig6-two-panel"}
T13 = REPO / "results" / "revision" / "T13"
TRACT_SHP = "code/dataset_creation/nature_dataset_creation/data/tl_2024_06_tract/tl_2024_06_tract.shp"
EXPLAINER = "code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py"
# Fig. 6, four panels (submitted paper and final revised paper, FIG6_LAYOUT=four).
FIG6 = ["fig01_pyrologix_california_boundary", "fig02_pyrologix_exclude_urban",
        "fig03_pyrologix_exclude_always_unburnable", "fig04_pyrologix_components_ge_9km2"]
# T13 two-panel draft (FIG6_LAYOUT=two), only with --fig6-two-panel.
FIG6_TWO = ["fig6a_pyrologix_study_region_excl_urban", "fig6b_pyrologix_excl_unburnable_small_regions"]
FIGS = {"Fig. 2": "frontier", "Fig. 3": "placement_composite", "Fig. 4": "breakeven_costsensitivity_lines",
        "Fig. 5": "alertcalifornia_coverage_composite"}
SCRIPTS = "paper/Nature_Wildfires/scripts"
# item, generator, extra args, output flag ("out" = file, "out-dir" = folder), generated
# file name, reference file name in --tables-dir
TABLES = [
    ("Table 1", f"{SCRIPTS}/build_table1_detection.py", [], "out",
     "table1_detection.tex", "table1_detection.tex"),
    ("Table 2", f"{SCRIPTS}/build_table2_alertcalifornia.py", [], "out-dir",
     "table2_alertcalifornia.tex", "table2_alertcalifornia.tex"),
    ("Suppl. Table 1", f"{SCRIPTS}/compute_pyrologix_quality.py", ["--force"], "out-dir",
     "appendix_pyrologix_quality.tex", "supp_tab_pyrologix_quality.tex"),
    ("Suppl. Table 2", f"{SCRIPTS}/build_si_table2_existing_drones.py", [], "out-dir",
     "si_table2_existing_drones.tex", "supp_tab_si_existing_drones.tex"),
]
FIELDS = ["item", "generator", "exit_code", "seconds", "comparison", "numeric_tokens"]


def run(cmd, cwd, env=None, log=None):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, env={**os.environ, "MPLBACKEND": "Agg", **(env or {})},
                       capture_output=True, text=True)
    if log:
        Path(log).write_text(p.stdout + "\n--- stderr ---\n" + p.stderr)
    return p.returncode, round(time.time() - t, 1)


# ---------------------------------------------------------------- tables
def unwrap(tex: str, names: tuple[str, ...] = ("revR", "revD"), pat: "re.Pattern | None" = None) -> str:
    """Remove the macros \\revR{...} / \\revD{...}, keeping their (brace-matched) content.
    With pat, remove every match of pat (which must end just after an opening brace) and its
    matching closing brace instead."""
    if pat is None:
        pat = re.compile(r"\\(?:%s)\s*\{" % "|".join(names))
    out, i = [], 0
    while True:
        m = pat.search(tex, i)
        if m is None:
            out.append(tex[i:])
            return "".join(out)
        out.append(tex[i:m.start()])
        k, depth = m.end(), 1
        while k < len(tex):
            c = tex[k]
            if c == "\\":          # skip escaped characters such as \{ \} \%
                k += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        if depth:
            raise ValueError(f"unbalanced braces after {m.group(0)!r} at offset {m.start()}")
        # the content may itself hold wrappers: process it like the rest of the text
        out.append(unwrap(tex[m.end():k], names, pat))
        i = k + 1


TEAL_GROUP = re.compile(r"\{\s*\\color\{teal\}")


def normalise(tex: str) -> str:
    """The table comparison rule (see the module docstring)."""
    tex = unwrap(tex, pat=TEAL_GROUP)          # {\color{teal}1036} -> 1036
    tex = tex.replace(r"\color{teal}", "")
    tex = "\n".join(line for line in tex.splitlines() if not line.lstrip().startswith("%"))
    return " ".join(unwrap(tex).split())


def numbers(norm: str) -> list[str]:
    body = norm
    a, b = norm.find(r"\toprule"), norm.rfind(r"\bottomrule")
    if a >= 0 and b > a:
        body = norm[a:b]
    return re.findall(r"\d+(?:\.\d+)?", body.replace("{,}", ""))


def compare_table(regen: Path, ref: Path | None) -> tuple[str, str, str]:
    """(text comparison, numeric-token comparison, status) of a regenerated table with its
    reference; status is "pass", "fail" or "neutral" (not compared)."""
    if not regen.is_file():
        return "no output", "no output", "fail"
    if ref is None:
        msg = "not compared (no --tables-dir given)"
        return msg, msg, "neutral"
    if not ref.is_file():
        msg = f"no reference ({ref.name} not found in the tables folder)"
        return msg, msg, "fail"
    try:
        x = normalise(regen.read_text())
    except ValueError as e:
        msg = f"regenerated table not parseable: {e} (offset in the text without comment lines)"
        return msg, msg, "fail"
    try:
        y = normalise(ref.read_text())
    except ValueError as e:
        msg = f"reference not parseable: {e} (offset in the text without comment lines)"
        return msg, msg, "fail"
    if x == y:
        text = f"text identical to {ref.name} after normalisation ({len(x)} characters)"
    else:
        k = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), min(len(x), len(y)))
        text = (f"text differs from {ref.name} at character {k} of {len(x)}/{len(y)}: "
                f"regenerated '...{x[max(0, k - 30):k + 50]}' vs reference '...{y[max(0, k - 30):k + 50]}'")
    a, b = numbers(x), numbers(y)
    if a == b:
        num = f"all {len(a)} numbers identical"
    else:
        bad = [(i, u, v) for i, (u, v) in enumerate(zip(a, b)) if u != v]
        num = (f"numbers differ ({len(a)} vs {len(b)} tokens; {len(bad)} positions differ"
               + (f", first (index, regenerated, reference): {bad[:3]}" if bad else "") + ")")
    return text, num, ("pass" if x == y else "fail")


def run_table(script, extra, flag, gen_name, root: Path, py: str, tabdir: Path, logs: Path,
              legacy_ok: bool):
    """Run one table generator into tabdir. Only with legacy_ok (--submitted-fig6) is an
    archived generator without an output flag accepted; its file is then read from its own
    output folder <code-root>/paper/Nature_Wildfires/, and only if this run wrote it.
    Returns (exit code, seconds, note); note is prefixed to the comparison."""
    target = tabdir / gen_name
    if target.exists():
        target.unlink()
    out_args = ["--out", str(target)] if flag == "out" else ["--out-dir", str(tabdir)]
    log = logs / f"{Path(script).stem}.log"
    legacy = root / "paper" / "Nature_Wildfires" / gen_name
    t0 = time.time()
    rc, dt = run([py, script, *extra, *out_args], root, log=log)
    if target.is_file():
        return rc, dt, ""
    no_out = f"no output (generator exited {rc} without writing {gen_name}). "
    if not legacy_ok:
        return rc, dt, no_out
    def fresh() -> bool:   # written by this run (a stale copy in the code root is ignored)
        return legacy.is_file() and legacy.stat().st_mtime >= t0 - 1
    note = (f"generator has no {out_args[0]} flag; output read from "
            f"paper/Nature_Wildfires/{gen_name} in the code root. ")
    if rc == 0:
        # archived generator without argparse: it ignored the flag and wrote its default file
        if not fresh():
            return rc, dt, no_out
    elif "unrecognized arguments" in log.read_text():
        # archived generator with argparse but no output flag: rerun it as it was meant to be run
        t0 = time.time()
        rc, dt = run([py, script, *extra], root, log=logs / f"{Path(script).stem}.legacy.log")
        if not fresh():
            return rc, dt, f"no output (generator rerun without {out_args[0]} exited {rc} without writing {gen_name}). "
    else:
        return rc, dt, no_out
    shutil.copy2(legacy, target)
    return rc, dt, note


# ---------------------------------------------------------------- figures
def raster(pdf: Path, dpi: int = 100) -> np.ndarray:
    import pymupdf
    pix = pymupdf.open(str(pdf))[0].get_pixmap(dpi=dpi)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)[:, :, :3].astype(int)


def compare_figs(new: Path, ms: Path, name: str) -> str:
    """Render both PDFs at 100 dpi and report the share of pixels that differ at all,
    the share that differ by more than 32/255 in any channel, and the largest
    channel difference. A diff overlay (pixels >32/255 in red) is saved when any differ."""
    from PIL import Image
    if not ms.is_file():
        return f"no reference ({ms.name} not found in the reference figures folder)"
    a, b = raster(ms), raster(new)
    if a.shape != b.shape:
        return f"page size differs {a.shape} vs {b.shape}"
    d = np.abs(a - b).max(axis=2)
    n_any, n_32, dmax = int((d > 0).sum()), int((d > 32).sum()), int(d.max())
    if n_any == 0:
        return "same page size; pixel-identical at 100 dpi (0 differing pixels)"
    diff = d > 32
    if n_32 > 0:
        vis = (a * 0.35 + 255 * 0.65).astype(np.uint8)
        vis[diff] = [255, 0, 0]
        img = Image.fromarray(vis)
        img.thumbnail((1400, 1400))
        img.save(OUT / f"diff_{name}.png")
    return (f"same page size; at 100 dpi {100*n_32/d.size:.3f}% of pixels differ by >32/255 and "
            f"{100*n_any/d.size:.2f}% differ at all (max channel difference {dmax}/255)")


def fig6_items(fig6: list[str]) -> dict[str, str]:
    return {f"Fig. 6{'abcd'[k]}": n for k, n in enumerate(fig6)}


def fig_status(cmp: str) -> str:
    return "pass" if cmp.startswith("same page size; pixel-identical") else "fail"


def write_csv(rows: list[dict], fields: list[str] = FIELDS) -> int:
    """Write the CSV, print the rows and a summary; return the exit status (0 or 1)."""
    with (OUT / "display_items_check.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: r.get(k, "") for k in fields})
    # a non-zero generator exit fails the row whatever its comparison
    for r in rows:
        if str(r.get("exit_code", "")).strip() not in ("", "0") and r.get("_status") != "kept":
            r["_status"] = "fail"
    n = {s: [r["item"] for r in rows if r.get("_status") == s] for s in ("pass", "fail", "neutral", "kept")}
    print(f"summary: {len(n['pass'])} reproduce exactly, {len(n['fail'])} do not"
          + (f" ({', '.join(n['fail'])})" if n["fail"] else "")
          + (f", {len(n['neutral'])} tables not compared (no --tables-dir)" if n["neutral"] else "")
          + (f", {len(n['kept'])} rows kept as recorded in the older CSV" if n["kept"] else ""))
    return 1 if n["fail"] else 0


def compare_only(figdir: Path, fig6dir: Path, fig6: list[str], tables_dir: Path | None) -> int:
    """Re-run only the figure and table comparisons on the files already saved in
    regenerated/pdf/ and regenerated/tables/, keeping the exit codes and run times
    recorded in display_items_check.csv. An older CSV without numeric_tokens (2026-11-23,
    hand-checked table verdicts, no regenerated/tables/) is accepted: its table rows and
    its columns are kept as they are. Returns the exit status."""
    path = OUT / "display_items_check.csv"
    if not path.is_file():
        raise SystemExit(f"--compare-only: {path} not found; run the full check into this --out-dir first")
    with path.open() as fh:
        reader = csv.DictReader(fh)
        rows, fields = list(reader), list(reader.fieldnames or FIELDS)
    old_format = "numeric_tokens" not in fields
    figs = {**{k: (n, figdir) for k, n in FIGS.items()}, **{k: (n, fig6dir) for k, n in fig6_items(fig6).items()}}
    tabs = {t[0]: t for t in TABLES}
    for r in rows:
        if r["item"] in figs:
            n, ref = figs[r["item"]]
            target = OUT / "regenerated" / "pdf" / f"{n}.pdf"
            r["comparison"] = compare_figs(target, ref / f"{n}.pdf", n) if target.exists() else "no output"
            r["_status"] = fig_status(r["comparison"])
            if not old_format:
                r["numeric_tokens"] = ""
        elif r["item"] in tabs:
            if old_format:
                r["_status"] = "kept"
            elif r["comparison"] == "generator not in this code tree":
                r["_status"] = "fail"
            else:
                gen_name, ref_name = tabs[r["item"]][4], tabs[r["item"]][5]
                # the legacy note of a --submitted-fig6 run is kept in front of the new verdict
                note = r["comparison"].split(". ", 1)[0] + ". " if r["comparison"].startswith("generator has no ") else ""
                text, r["numeric_tokens"], r["_status"] = compare_table(
                    OUT / "regenerated" / "tables" / gen_name, tables_dir / ref_name if tables_dir else None)
                r["comparison"] = note + text if text != "no output" else text
        else:
            r["_status"] = "kept"
    if old_format:
        print(f"note: {path} has no numeric_tokens column (older format); its table rows are kept "
              "as recorded and not re-compared")
    return write_csv(rows, fields)


def main() -> int:
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code-root", type=Path)
    ap.add_argument("--python", default="python")
    ap.add_argument("--manuscript-dir", type=Path,
                    help="submitted LaTeX folder; only used for the default --figures-dir with "
                         "--submitted-fig6")
    ap.add_argument("--figures-dir", type=Path,
                    help="reference PDFs of Figs. 2-5 (default: <manuscript-dir>/Figures/pdf with "
                         "--submitted-fig6, results/revision/T13/pdf otherwise)")
    ap.add_argument("--fig6-figures-dir", type=Path,
                    help="reference PDFs of Fig. 6 (default: the --figures-dir value with "
                         "--submitted-fig6, results/revision/T13/fig6_v2/two_panel with --fig6-two-panel, "
                         "results/revision/T13/fig6_v2/four_panel otherwise)")
    ap.add_argument("--tables-dir", type=Path,
                    help="reference table files (the read-only copies of the live Overleaf tables); "
                         "without it the tables are regenerated but not compared")
    ap.add_argument("--out-dir", type=Path,
                    help="where display_items_check.csv, diff_*.png and regenerated/ go "
                         "(default: results/revision/T14 with --submitted-fig6, results/revision/T14/revised "
                         "with --fig6-two-panel, results/revision/T14/release otherwise)")
    ap.add_argument("--with-fig6", action="store_true")
    ap.add_argument("--submitted-fig6", action="store_true",
                    help="submitted paper: archived explainer (four panels fig01-fig04, no FIG6_LAYOUT), "
                         "submitted reference figures, output in results/revision/T14")
    ap.add_argument("--fig6-two-panel", action="store_true",
                    help="expect the T13 two-panel draft fig6a/fig6b (FIG6_LAYOUT=two) instead of the "
                         "final four panels; output in results/revision/T14/revised")
    ap.add_argument("--compare-only", action="store_true",
                    help="only re-compare the figures and tables already in regenerated/ (no generator is run)")
    args = ap.parse_args()
    if args.submitted_fig6 and args.fig6_two_panel:
        ap.error("--fig6-two-panel applies to the revised tree only; drop it with --submitted-fig6")
    mode = "submitted" if args.submitted_fig6 else "two" if args.fig6_two_panel else "four"
    OUT = (args.out_dir or {"submitted": OUT_SUBMITTED, "two": OUT_REVISED, "four": OUT_RELEASE}[mode]).resolve()
    held = {k.resolve(): v for k, v in EVIDENCE.items()}.get(OUT)
    if held is not None and held != mode:
        what = {"submitted": "the evidence for the submitted paper",
                "two": "the 2026-11-23 rerun on the two-panel Fig. 6 draft"}[held]
        ap.error(f"{OUT} holds {what}; use {MODE_FLAG[held]} to re-check it, or choose another --out-dir")
    if args.submitted_fig6 and args.figures_dir is None and args.manuscript_dir is None:
        ap.error("--submitted-fig6 needs --manuscript-dir (for <manuscript-dir>/Figures/pdf) or --figures-dir")
    figdir = (args.figures_dir or (args.manuscript_dir / "Figures" / "pdf" if args.submitted_fig6
                                   else T13 / "pdf")).resolve()
    if args.submitted_fig6:
        fig6, fig6_env, fig6dir = FIG6, {}, figdir
    elif args.fig6_two_panel:
        fig6, fig6_env, fig6dir = FIG6_TWO, {"FIG6_LAYOUT": "two"}, T13 / "fig6_v2" / "two_panel"
    else:
        fig6, fig6_env, fig6dir = FIG6, {"FIG6_LAYOUT": "four"}, T13 / "fig6_v2" / "four_panel"
    fig6dir = (args.fig6_figures_dir or fig6dir).resolve()
    tables_dir = args.tables_dir.resolve() if args.tables_dir else None
    if tables_dir is None:
        print("note: no --tables-dir given; the tables are not compared")
    if args.compare_only:
        return compare_only(figdir, fig6dir, fig6, tables_dir)
    if args.code_root is None:
        ap.error("--code-root is required unless --compare-only is given")
    root, py = args.code_root.resolve(), args.python
    if (root / TRACT_SHP).is_file():
        print(f"WARNING: {TRACT_SHP} is in the code tree. The state-outline loaders of Figs. 3 and 5 "
              "read it before the shipped ca_boundary_wgs84.geojson (as of 2026-11-25), while the T13 "
              "reference PDFs were made without it, so Figs. 3 and 5 can differ along the state border. "
              "Fetch the Fig. 6 inputs into a separate folder and pass FIG6_DATA_DIR / FIG6_D1_DIR "
              "(see the docstring).")
    OUT.mkdir(parents=True, exist_ok=True)
    work = OUT / "regenerated"
    for sub in ("pdf", "tables", "logs"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    logs = work / "logs"
    rows = []

    # Tables
    for item, script, extra, flag, gen_name, ref_name in TABLES:
        if not (root / script).is_file():
            rows.append({"item": item, "generator": script, "exit_code": "", "seconds": "",
                         "comparison": "generator not in this code tree", "numeric_tokens": "",
                         "_status": "fail"})
            continue
        rc, dt, note = run_table(script, extra, flag, gen_name, root, py, work / "tables", logs,
                                 legacy_ok=args.submitted_fig6)
        text, num, status = compare_table(work / "tables" / gen_name,
                                          tables_dir / ref_name if tables_dir else None)
        if note.startswith("no output"):
            text, num, status = note.strip(), "no output", "fail"
        else:
            text = note + text
        rows.append({"item": item, "generator": script, "exit_code": rc, "seconds": dt,
                     "comparison": text, "numeric_tokens": num, "_status": status})

    # Figures 2-5
    scripts = {"Fig. 2": ("paper/Nature_Wildfires/make_figure3_frontier.py", "env"),
               "Fig. 3": ("paper/figure4/generate_placement_composite_figure.py", "out"),
               "Fig. 4": ("paper/figure5bis/make_figure5bis_breakeven_lines.py", "env"),
               "Fig. 5": ("paper/figure6/generate_alertcalifornia_composite_figure.py", "out")}
    for item, name in FIGS.items():
        script, how = scripts[item]
        cmd = [py, script]
        target = work / "pdf" / f"{name}.pdf"
        if target.exists():
            target.unlink()
        if how == "env":
            rc, dt = run(cmd, root, env={"FIG_OUT": str(target)}, log=logs / f"{name}.log")
        else:
            rc, dt = run(cmd + ["--out", str(target)], root, log=logs / f"{name}.log")
        cmp = compare_figs(target, figdir / f"{name}.pdf", name) if target.exists() else "no output"
        rows.append({"item": item, "generator": script, "exit_code": rc, "seconds": dt, "comparison": cmp,
                     "_status": fig_status(cmp)})

    # Fig. 6
    if args.with_fig6:
        for name in fig6:
            (work / "pdf" / f"{name}.pdf").unlink(missing_ok=True)
        rc, dt = run([py, EXPLAINER], root,
                     env={"FIG_EXT": "pdf", "FIG_OUT_DIR": str(work / "pdf"), "FIG_DPI": "600", **fig6_env},
                     log=logs / "fig6_explainer.log")
        for item, name in fig6_items(fig6).items():
            target = work / "pdf" / f"{name}.pdf"
            cmp = compare_figs(target, fig6dir / f"{name}.pdf", name) if target.exists() else "no output"
            rows.append({"item": item, "generator": EXPLAINER + "".join(f" {k}={v}" for k, v in fig6_env.items()),
                         "exit_code": rc, "seconds": dt, "comparison": cmp, "_status": fig_status(cmp)})

    return write_csv(rows)


if __name__ == "__main__":
    raise SystemExit(main())
