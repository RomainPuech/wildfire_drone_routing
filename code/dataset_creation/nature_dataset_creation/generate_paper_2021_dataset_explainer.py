#!/usr/bin/env python3
"""
Build figures and counts for report/paper_2021_dataset_creation_explainer/
(co-located paper_2021_dataset_creation_explainer.md and counts.md).

Uses Pyrologix on the 1 km grid, cumulative mask steps (CA → −urban → WFPI union
burnable → largest CC), and 2021 USFS fire categories aligned with
filter_wfpi_and_plot.py. Benchmark subset matches run_benchmark_california2021_yearly.py.

Run from project root:
  conda run -n wf python code/dataset_creation/nature_dataset_creation/generate_paper_2021_dataset_explainer.py
Fig. 6 layout: FIG6_LAYOUT=two (fig6a/fig6b, default) | four (fig01-fig04) | both.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.transform
from affine import Affine
from pyproj import Transformer
from rasterio.features import rasterize
from scipy import ndimage
from shapely.geometry import Point

SCRIPT_DIR = Path(__file__).resolve().parent
# nature_dataset_creation → dataset_creation → code → repo root
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CODE_DIR = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from displays import (
    make_usfs_fire_legend_handles,
    plot_pyrologix_fire_categories,
    plot_pyrologix_valid_region,
)

# Raw inputs (TIGER shapefiles, USFS CSV, WFPI zips) live in ``data/`` next to this script by
# default; FIG6_DATA_DIR / FIG6_D1_DIR / FIG6_USFS_CSV override the locations (e.g. when the
# inputs are unpacked from the Zenodo record 10.5281/zenodo.21359921 elsewhere).
DATA_DIR = Path(os.environ.get("FIG6_DATA_DIR", str(SCRIPT_DIR / "data")))
CA_TRACTS = DATA_DIR / "tl_2024_06_tract" / "tl_2024_06_tract.shp"
URBAN_SHP = DATA_DIR / "tl_2025_us_uac20" / "tl_2025_us_uac20.shp"
# Georef only (grid identical across WFPI forecast horizons); forecast-1 is what we ship.
WFPI_ZIP_DIR = DATA_DIR / "2021_Wind-enhanced_Fire_Potential_Index_Forecast_1_DATA"
D1_DIR = Path(os.environ.get("FIG6_D1_DIR", str(PROJECT_ROOT / "California2020Dataset_Day1")))
CSV_PATH = Path(os.environ.get("FIG6_USFS_CSV", str(DATA_DIR / "USFS_ignition_points.csv")))
WFPI_2021_D2_DIR = DATA_DIR / "2021_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA"

PYROLOGIX_PATH = PROJECT_ROOT / "California2021Dataset" / "static_risk_pyrologix.npy"
MASK_FINAL_PATH = PROJECT_ROOT / "California2020Dataset" / "mask_union_burnable_no_snow_excluded_day1.npy"
CONFIG_PATH = PROJECT_ROOT / "California2021Dataset" / "config_california_2021.json"
SCENARII_DIR = PROJECT_ROOT / "California2021Dataset" / "scenarii"

REPORT_DIR = PROJECT_ROOT / "report"
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", str(REPORT_DIR / "paper_2021_dataset_creation_explainer")))
# Output extension for the paper panels (Fig. 6a/6b); set FIG_EXT=pdf for vector export.
_EXT = os.environ.get("FIG_EXT", "png")
_DPI = int(os.environ.get("FIG_DPI", "150"))
# Fig. 6 layout: "two" = revision two-panel version (fig6a/fig6b, default), "four" = submitted
# four-panel version (fig01-fig04), "both" = write both sets. Same markers and legends in both.
FIG6_LAYOUT = os.environ.get("FIG6_LAYOUT", "two").strip().lower()
if FIG6_LAYOUT not in ("two", "four", "both"):
    raise ValueError(f"FIG6_LAYOUT must be 'two', 'four' or 'both', got {FIG6_LAYOUT!r}")
BENCHMARK_SUBSET_SIZE = 100
RANDOM_SEED = 42


def get_cropped_transform_and_dims():
    sample_zip = next(Path(WFPI_ZIP_DIR).glob("wfpi-forecast-1_data_*.zip"))
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(str(sample_zip)) as z:
            z.extractall(tmp)
        tif = next(
            f
            for f in Path(tmp).rglob("*")
            if f.suffix in (".tif", ".tiff") and not f.name.endswith(".xml")
        )
        with rasterio.open(str(tif)) as src:
            raw_t = src.transform
            wfpi_crs = src.crs
            raw_h, raw_w = src.height, src.width

    ca_tracts = gpd.read_file(CA_TRACTS).to_crs("EPSG:4326")
    ca_tracts["geometry"] = ca_tracts.buffer(0)
    ca_boundary = ca_tracts.dissolve()
    ca_wfpi = ca_boundary.to_crs(wfpi_crs)
    minx, miny, maxx, maxy = ca_wfpi.total_bounds
    buf = 50_000
    minx -= buf
    miny -= buf
    maxx += buf
    maxy += buf
    row_min, col_min = rasterio.transform.rowcol(raw_t, minx, maxy)
    row_max, col_max = rasterio.transform.rowcol(raw_t, maxx, miny)
    row_min = max(0, int(np.floor(row_min)))
    col_min = max(0, int(np.floor(col_min)))
    row_max = min(raw_h, int(np.ceil(row_max)) + 1)
    col_max = min(raw_w, int(np.ceil(col_max)) + 1)
    cropped_t = Affine(
        raw_t.a,
        raw_t.b,
        raw_t.c + col_min * raw_t.a,
        raw_t.d,
        raw_t.e,
        raw_t.f + row_min * raw_t.e,
    )
    grid_h = row_max - row_min
    grid_w = col_max - col_min
    return cropped_t, wfpi_crs, grid_h, grid_w, ca_wfpi


def compute_ever_burnable_d1(grid_h: int, grid_w: int) -> np.ndarray:
    files = sorted(D1_DIR.glob("wfpi_day1_*.npy"))
    if not files:
        raise FileNotFoundError(f"No Day1 WFPI npy in {D1_DIR}")
    ever = np.zeros((grid_h, grid_w), dtype=bool)
    for f in files:
        d = np.load(f)[0]
        ever |= (d < 249) | (d == 250)
    return ever


def rasterize_ca_and_urban(ca_wfpi, cropped_t, grid_h, grid_w, wfpi_crs):
    ca_poly = ca_wfpi.geometry.iloc[0]
    ca_raster = rasterize(
        [(ca_poly, 1)],
        out_shape=(grid_h, grid_w),
        transform=cropped_t,
        fill=0,
        dtype=np.float32,
        all_touched=True,
    )
    urban_gdf = gpd.read_file(URBAN_SHP).to_crs(wfpi_crs)
    urban_gdf["geometry"] = urban_gdf.buffer(0)
    urban_raster = rasterize(
        [(g, 1) for g in urban_gdf.geometry],
        out_shape=(grid_h, grid_w),
        transform=cropped_t,
        fill=0,
        dtype=np.float32,
        all_touched=True,
    )
    return ca_raster, urban_raster


def largest_cc(mask_bool: np.ndarray) -> np.ndarray:
    labeled, n = ndimage.label(mask_bool)
    if n == 0:
        return np.zeros_like(mask_bool, dtype=bool)
    sizes = ndimage.sum(mask_bool, labeled, range(1, n + 1))
    keep = int(np.argmax(sizes) + 1)
    return labeled == keep


def mask_keep_components_min_area_km2(m_pre_lcc: np.ndarray, side_km: float = 9.0) -> np.ndarray:
    """
    From a boolean pre–connected-component mask (~1 km cells), keep every connected
    component whose area is at least side_km × side_km (in cell count: side_km**2).
    """
    min_cells = max(1, int(round(side_km * side_km)))
    labeled, n = ndimage.label(m_pre_lcc)
    if n == 0:
        return np.zeros_like(m_pre_lcc, dtype=bool)
    sizes = ndimage.sum(m_pre_lcc, labeled, range(1, n + 1))
    out = np.zeros_like(m_pre_lcc, dtype=bool)
    for i, sz in enumerate(sizes, start=1):
        if sz >= min_cells:
            out |= labeled == i
    return out


def get_missing_2021_wfpi_dates():
    d2_dir = Path(WFPI_2021_D2_DIR)
    if not d2_dir.exists():
        return set()
    have = set()
    for f in d2_dir.glob("wfpi-forecast-2_data_*_*.zip"):
        parts = f.stem.split("_")
        if len(parts) >= 4 and len(parts[3]) == 8:
            have.add(parts[3])
    all_2021 = set(
        (date(2021, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(365)
    )
    return all_2021 - have


def _scenario_sanitize(s) -> str:
    """Same as ``sanitize`` in create_california_2021_dataset.py (scenario file base names)."""
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(s))


def scenario_base_name(row) -> str:
    """Scenario base name written by create_california_2021_dataset.py for one fire record."""
    fire_name = row.get("FIRENAME") or row.get("UNIQFIREID") or "Fire"
    uniq = row.get("UNIQFIREID", "")
    return f"{_scenario_sanitize(fire_name)}_{_scenario_sanitize(uniq)}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Grid, ever-burnable (2020 D1), CA / urban rasters …")
    cropped_t, wfpi_crs, gh, gw, ca_wfpi = get_cropped_transform_and_dims()
    ever_burnable = compute_ever_burnable_d1(gh, gw)
    ca_raster, urban_raster = rasterize_ca_and_urban(ca_wfpi, cropped_t, gh, gw, wfpi_crs)

    in_ca = ca_raster == 1
    urban_bool = urban_raster >= 0.5
    urban_eroded = ndimage.binary_erosion(urban_bool, iterations=1)
    non_urban = ~urban_eroded
    m_pre_cc = in_ca & non_urban & ever_burnable
    components_filtered = mask_keep_components_min_area_km2(m_pre_cc, side_km=9.0)
    mask_final = ndimage.binary_dilation(components_filtered, iterations=1)
    if MASK_FINAL_PATH.is_file():
        mask_saved = np.load(MASK_FINAL_PATH).astype(bool)
        if not np.array_equal(mask_final, mask_saved):
            print(
                "  WARNING: recomputed mask != saved mask file; using saved file for fires.",
            )
    else:
        print(
            f"  WARNING: saved final mask missing at {MASK_FINAL_PATH}; "
            "using recomputed mask for figures.",
        )
        mask_saved = mask_final

    mask_step1 = in_ca
    mask_step2 = in_ca & non_urban
    mask_step3 = m_pre_cc
    mask_step4 = mask_saved

    print("[2/4] Pyrologix …")
    pyrologix = np.load(PYROLOGIX_PATH)[0].astype(np.float32)

    print("[3/4] USFS 2021 fire coordinates …")
    transformer = Transformer.from_crs("EPSG:4326", wfpi_crs, always_xy=True)

    def latlon_to_rowcol(lat, lon):
        x, y = transformer.transform(lon, lat)
        r, c = rasterio.transform.rowcol(cropped_t, x, y)
        return int(r), int(c)

    df_all = pd.read_csv(CSV_PATH, low_memory=False)
    urban_gdf = gpd.read_file(URBAN_SHP).to_crs("EPSG:4326")
    urban_gdf["geometry"] = urban_gdf.buffer(0)

    df_y = df_all[
        (df_all["FIREYEAR"] == 2021)
        & (df_all["UNIQFIREID"].str.startswith("2021-CA", na=False))
        & (df_all["FIRETYPECATEGORY"] == "WF")
        & (df_all["LATDD83"].notna())
        & (df_all["LONGDD83"].notna())
        & (df_all["DISCOVERYDATETIME"].notna())
    ].copy()
    df_y["discovery_dt"] = pd.to_datetime(df_y["DISCOVERYDATETIME"], errors="coerce", utc=True)
    df_y = df_y[df_y["discovery_dt"].notna()].copy()

    fire_gdf = gpd.GeoDataFrame(
        df_y,
        geometry=[Point(lon, lat) for lon, lat in zip(df_y["LONGDD83"], df_y["LATDD83"])],
        crs="EPSG:4326",
    )
    ca_tracts = gpd.read_file(CA_TRACTS).to_crs("EPSG:4326")
    ca_tracts["geometry"] = ca_tracts.buffer(0)
    ca_boundary = ca_tracts.dissolve()
    in_ca_idx = gpd.sjoin(fire_gdf, ca_boundary[["geometry"]], how="inner", predicate="within").index
    outside_ca = fire_gdf[~fire_gdf.index.isin(in_ca_idx)].copy()
    in_ca_gdf = fire_gdf.loc[in_ca_idx].copy()

    in_urban = gpd.sjoin(in_ca_gdf, urban_gdf[["geometry"]], how="inner", predicate="within")
    urban_ids = set(in_urban.index.tolist())
    urban_fires = in_ca_gdf[in_ca_gdf.index.isin(urban_ids)].copy()
    non_urban_fires = in_ca_gdf[~in_ca_gdf.index.isin(urban_ids)].copy()

    rows, cols = [], []
    for lat, lon in zip(non_urban_fires["LATDD83"], non_urban_fires["LONGDD83"]):
        r, c = latlon_to_rowcol(lat, lon)
        rows.append(r)
        cols.append(c)
    non_urban_fires = non_urban_fires.copy()
    non_urban_fires["_row"] = rows
    non_urban_fires["_col"] = cols

    in_bounds = (
        (non_urban_fires["_row"] >= 0)
        & (non_urban_fires["_row"] < gh)
        & (non_urban_fires["_col"] >= 0)
        & (non_urban_fires["_col"] < gw)
    )
    oob = non_urban_fires[~in_bounds].copy()
    bounded = non_urban_fires[in_bounds].copy()
    in_mask = bounded.apply(
        lambda r_: mask_saved[int(r_["_row"]), int(r_["_col"])], axis=1
    )
    masked_drop = bounded[~in_mask].copy()
    kept_stage2 = bounded[in_mask].copy()

    # Fires discovered on a 2021 date without a WFPI forecast-2 zip: create_california_2021_dataset.py
    # drops them, but add_restored_2021_fires.py restores them in the deposited dataset (T23,
    # approved 2026-11-25), so they are no longer excluded here; the count is only reported.
    missing_dates = get_missing_2021_wfpi_dates()
    have_d2_dir = Path(WFPI_2021_D2_DIR).is_dir()
    kept_stage2 = kept_stage2.copy()
    kept_stage2["_date_str"] = kept_stage2["discovery_dt"].apply(
        lambda x: x.strftime("%Y%m%d") if hasattr(x, "strftime") else str(x)[:10].replace("-", "")
    )
    on_missing = kept_stage2["_date_str"].isin(missing_dates)
    restored_missing = kept_stage2[on_missing].copy()
    in_dataset = kept_stage2.copy()

    # Fires actually evaluated = pipeline fires whose scenario file exists on disk. A pipeline
    # fire has no file of its own when its base name differs only in case from another record of
    # the same UNIQFIREID (LION_ vs Lion_2021-CAENF-011521 as committed; Frisco_ vs
    # FRISCO_2021-CAENF-001854, dropped by add_restored_2021_fires.py), so the scenario files are
    # what enters the benchmark. Fig. 6 therefore draws and counts only the fires with a scenario
    # file (approved 2026-11-25; questions/T13.md Q7). Falls back to the pipeline set if
    # SCENARII_DIR is absent.
    in_dataset["_scenario_base"] = in_dataset.apply(scenario_base_name, axis=1)
    if SCENARII_DIR.is_dir():
        _scen_stems = {
            p.stem[: -len("_scenario1")] for p in SCENARII_DIR.glob("*_scenario1.npy")
        }
        _has_scen = in_dataset["_scenario_base"].isin(_scen_stems)
        no_scenario = in_dataset[~_has_scen].copy()
        in_dataset_eval = in_dataset[_has_scen].copy()
        if not no_scenario.empty:
            print(
                f"  {len(no_scenario)} pipeline fire(s) without a scenario file (not drawn in "
                f"Fig. 6): {', '.join(no_scenario['_scenario_base'])}"
            )
    else:
        print(f"  WARNING: {SCENARII_DIR} missing; Fig. 6 uses the filter-pipeline fire set.")
        no_scenario = in_dataset.iloc[0:0].copy()
        in_dataset_eval = in_dataset

    def rc(gdf):
        if gdf.empty:
            return np.array([], dtype=int), np.array([], dtype=int)
        return gdf["_row"].astype(int).values, gdf["_col"].astype(int).values

    # Outside CA / urban: lat/lon only — project to grid for plotting
    def rc_from_latlon(gdf):
        if gdf.empty:
            return np.array([], dtype=int), np.array([], dtype=int)
        rs, cs = [], []
        for lat, lon in zip(gdf["LATDD83"], gdf["LONGDD83"]):
            r, c = latlon_to_rowcol(lat, lon)
            rs.append(r)
            cs.append(c)
        return np.asarray(rs, dtype=int), np.asarray(cs, dtype=int)

    r_out, c_out = rc_from_latlon(outside_ca)
    r_urb, c_urb = rc_from_latlon(urban_fires)
    r_oob, c_oob = rc(oob)
    r_mask, c_mask = rc(masked_drop)
    n_restored_missing_wfpi = len(restored_missing)
    r_ok, c_ok = rc(in_dataset)  # filter-pipeline set; upstream counts use it
    r_eval, c_eval = rc(in_dataset_eval)  # fires with a scenario file

    wfpi_combined_r = np.concatenate([r_oob, r_mask]) if len(r_oob) or len(r_mask) else np.array([], int)
    wfpi_combined_c = np.concatenate([c_oob, c_mask]) if len(c_oob) or len(c_mask) else np.array([], int)

    n_urb, n_off, n_ds = len(r_urb), len(wfpi_combined_r), len(r_eval)
    URBAN_TEAL = "#0d9488"
    # Revision (R3, Fig. 6): unburnable-area markers stay grey but are opaque, lighter
    # (#bbbbbb instead of #888888 at alpha 0.75), larger, outlined in black and drawn ON TOP
    # of the in-dataset black disks; urban triangles get a black outline and are drawn on top
    # too; every legend entry is its own row (marker directly left of its label).
    REMOVED_FILL = "#bbbbbb"
    MARKER_EDGE = "#000000"
    _urban_layer = {
        "rows": r_urb, "cols": c_urb, "color": URBAN_TEAL, "marker": "^", "s": 80,
        "alpha": 1.0, "edgecolors": MARKER_EDGE, "linewidths": 0.9, "zorder": 9,
        "include_in_legend": False,
    }
    _removed_layer = {
        "rows": wfpi_combined_r, "cols": wfpi_combined_c, "color": REMOVED_FILL, "marker": "o",
        "s": 70, "alpha": 1.0, "edgecolors": MARKER_EDGE, "linewidths": 1.4, "zorder": 10,
        "include_in_legend": False,
    }
    _dataset_layer = {
        "rows": r_eval, "cols": c_eval, "color": "#0d0d0d", "marker": "o", "s": 22, "zorder": 7,
        "include_in_legend": False,
    }

    from matplotlib.lines import Line2D as _L2D

    def _h_urban(label):
        return _L2D([0], [0], linestyle="none", marker="^", markerfacecolor=URBAN_TEAL,
                    markeredgecolor=MARKER_EDGE, markeredgewidth=0.9, markersize=11, label=label)

    def _h_removed(label):
        return _L2D([0], [0], linestyle="none", marker="o", markerfacecolor=REMOVED_FILL,
                    markeredgecolor=MARKER_EDGE, markeredgewidth=1.4, markersize=10, label=label)

    def _h_black(label):
        return _L2D([0], [0], linestyle="none", marker="o", color="#0d0d0d", markersize=7,
                    label=label)

    # Panel (a) = former (a)+(b): California study region with urban areas excluded.
    r_non_urban = np.concatenate([wfpi_combined_r, r_ok])
    c_non_urban = np.concatenate([wfpi_combined_c, c_ok])
    n_in_ca = n_urb + len(r_non_urban)
    legend_panel_a = [
        _h_urban(f"Urban fire (n={n_urb})"),
        _h_black(f"Non-urban fire (n={len(r_non_urban)})"),
    ]
    panel_a_layers = [
        {"rows": r_non_urban, "cols": c_non_urban, "color": "#0d0d0d", "marker": "o", "s": 22,
         "zorder": 7, "include_in_legend": False},
        _urban_layer,
    ]

    # Panel (b) = former (c)+(d): unburnable cells and small isolated regions removed (final mask).
    legend_full = [
        _h_urban(f"Urban fire (n={n_urb})"),
        # Label as in the submitted figure (T13's "Non-urban fire excluded" reverted, approved
        # 2026-11-25; questions/T13.md Q8). n_ds counts fires with a scenario file (Q7).
        _h_removed(f"Fire in unburnable area (n={n_off})"),
        _h_black(f"Fire in dataset (n={n_ds})"),
    ]
    all_fire_layers = [_dataset_layer, _urban_layer, _removed_layer]

    print("[4/4] Mask progression + figures …")
    _border_kw = dict(ca_boundary_gdf_wfpi=ca_wfpi, cropped_affine=cropped_t)
    # Manuscript Fig. 6 legend: previous 11 pt was doubled to 22; +1.3x total scale.
    _fig2_legend_fontsize = 11 * 2 * 1.3
    # Fig. 6 (revision): two panels instead of four; legends stacked (one entry per row).
    # Colorbar text enlarged (was 13/14 pt, about 3-4 pt once printed) and the legend moved up
    # to the map so that more of the printed height goes to the maps.
    _fig6_panel_kw = dict(
        legend_y_anchor=-0.01,
        colorbar_tick_fontsize=22,
        colorbar_label_fontsize=22,
    )
    def _fig6_panel(mask, name, layers, handles, colorbar):
        plot_pyrologix_valid_region(
            pyrologix,
            mask,
            OUT_DIR / f"{name}.{_EXT}",
            fire_layers=layers,
            legend_handles=handles,
            legend_fontsize=_fig2_legend_fontsize,
            legend_ncol=1,
            show_colorbar=colorbar,
            dpi=_DPI,
            **_fig6_panel_kw,
            **_border_kw,
        )

    if FIG6_LAYOUT in ("two", "both"):
        # Revision layout: (a) = submitted (a)+(b), (b) = submitted (c)+(d).
        _fig6_panel(mask_step2, "fig6a_pyrologix_study_region_excl_urban",
                    panel_a_layers, legend_panel_a, True)
        _fig6_panel(mask_step4, "fig6b_pyrologix_excl_unburnable_small_regions",
                    all_fire_layers, legend_full, False)
    if FIG6_LAYOUT in ("four", "both"):
        # Submitted four-panel layout (file names as in the manuscript), with the revised
        # markers and one legend row per entry. (a): every in-CA fire as a black dot.
        r_all_in_ca = np.concatenate([r_urb, r_non_urban])
        c_all_in_ca = np.concatenate([c_urb, c_non_urban])
        legend_fig01 = [_h_black(f"Fire inside California (n={len(r_all_in_ca)})")]
        fig01_layers = [
            {"rows": r_all_in_ca, "cols": c_all_in_ca, "color": "#0d0d0d", "marker": "o",
             "s": 22, "zorder": 7, "include_in_legend": False},
        ]
        _fig6_panel(mask_step1, "fig01_pyrologix_california_boundary",
                    fig01_layers, legend_fig01, False)
        _fig6_panel(mask_step2, "fig02_pyrologix_exclude_urban",
                    panel_a_layers, legend_panel_a, True)
        _fig6_panel(mask_step3, "fig03_pyrologix_exclude_always_unburnable",
                    all_fire_layers, legend_full, False)
        _fig6_panel(mask_step4, "fig04_pyrologix_components_ge_9km2",
                    all_fire_layers, legend_full, False)

    plot_pyrologix_fire_categories(
        pyrologix,
        mask_step4.astype(bool),
        all_fire_layers,
        OUT_DIR / "fig05_fires_all_categories.png",
        legend_handles=legend_full,
    )

    plot_pyrologix_fire_categories(
        pyrologix,
        mask_step4.astype(bool),
        [
            {
                "rows": r_eval,
                "cols": c_eval,
                "color": "#0d0d0d",
                "marker": "o",
                "s": 26,
                "zorder": 7,
                "include_in_legend": False,
            },
        ],
        OUT_DIR / "fig06_fires_dataset_only.png",
        legend_handles=legend_full,
    )

    config = json.loads(CONFIG_PATH.read_text())
    all_scenario_files = sorted(SCENARII_DIR.glob("*.npy"))
    n_scenario_files = len(all_scenario_files)
    valid_scenarios = [
        sf
        for sf in all_scenario_files
        if all(
            f"{k}_{sf.stem.replace('_scenario1', '')}" in config
            for k in ("offset", "date", "time")
        )
    ]
    rng = np.random.default_rng(RANDOM_SEED)
    subset_idx = np.sort(
        rng.choice(len(valid_scenarios), size=BENCHMARK_SUBSET_SIZE, replace=False)
    )
    bench_files = [valid_scenarios[i] for i in subset_idx]

    br, bc = [], []
    for sf in bench_files:
        pt = np.load(sf)
        br.append(int(pt[0]))
        bc.append(int(pt[1]))
    br = np.asarray(br, dtype=int)
    bc = np.asarray(bc, dtype=int)

    legend_benchmark = legend_full + [
        _h_black(f"Fire in benchmark subset (n={len(br)}, seed={RANDOM_SEED})"),
    ]
    plot_pyrologix_fire_categories(
        pyrologix,
        mask_step4.astype(bool),
        [
            {
                "rows": br,
                "cols": bc,
                "color": "#0d0d0d",
                "marker": "o",
                "s": 38,
                "zorder": 7,
                "include_in_legend": False,
            },
        ],
        OUT_DIR / "fig07_fires_benchmark_100_seed42.png",
        legend_handles=legend_benchmark,
    )

    # Panels (a)/(b) draw every filter-pipeline fire; panels (c)/(d) only those with a
    # scenario file, so their totals differ by len(no_scenario). Report, for each record
    # without a file, the kept record with the same UNIQFIREID and their grid distance.
    no_scen_notes = []
    for _, nrow in no_scenario.iterrows():
        same_id = in_dataset_eval[in_dataset_eval["UNIQFIREID"] == nrow["UNIQFIREID"]]
        if same_id.empty:
            no_scen_notes.append(f"{nrow['_scenario_base']} (no kept record with the same UNIQFIREID)")
            continue
        krow = same_id.iloc[0]
        d_cells = max(abs(int(krow["_row"]) - int(nrow["_row"])), abs(int(krow["_col"]) - int(nrow["_col"])))
        where = "same 1 km cell" if d_cells == 0 else f"{d_cells} grid cell(s) ({d_cells} km) away"
        no_scen_notes.append(
            f"{nrow['_scenario_base']} (same UNIQFIREID as the kept {krow['_scenario_base']}; {where})"
        )
    n_cd_total = n_urb + n_off + n_ds
    fig6_note = (
        f"Note: four-panel panels (a)-(b) (two-panel: (a)) show every filter-pipeline fire (urban "
        f"{n_urb:,} + non-urban {len(r_non_urban):,} = {n_in_ca:,}); four-panel panels (c)-(d) "
        f"(two-panel: (b)) show only fires with a scenario file "
        f"(urban {n_urb:,} + unburnable {n_off:,} + in dataset {n_ds:,} = {n_cd_total:,}). "
        f"The difference of {n_in_ca - n_cd_total:,} is the record(s) without a scenario file"
        + (": " + "; ".join(no_scen_notes) + "." if no_scen_notes else ".")
    )

    n_valid_cells = int(mask_step4.sum())
    stats_lines = [
        "# Auto-generated counts (see paper_2021_dataset_creation_explainer.md in this folder)",
        "",
        "## Mask steps (cell counts)",
        "",
        "| Step | Valid cells |",
        "|------|-------------|",
        f"| (1) California boundary | {int(mask_step1.sum()):,} |",
        f"| (2) Excluding urban | {int(mask_step2.sum()):,} |",
        f"| (3) Excluding always WFPI-invalid | {int(mask_step3.sum()):,} |",
        f"| (4) Components ≥ 9×9 km² + 1 px dilation | {n_valid_cells:,} |",
        "",
        "## 2021 USFS wildfires (ignition points)",
        "",
        "| Category | Count |",
        "|----------|-------|",
        f"| Raw CA wildfires (CSV filters) | {len(df_y):,} |",
        f"| Outside CA boundary | {len(outside_ca):,} |",
        f"| Shown in Fig. 6 (urban + removed + in dataset) | {n_in_ca:,} |",
        f"| Urban | {len(urban_fires):,} |",
        f"| Non-urban, off grid or mask | {len(wfpi_combined_r):,} |",
        (
            f"| In dataset, discovered on a missing WFPI forecast-2 date (restored by "
            f"add_restored_2021_fires.py; not excluded) | {n_restored_missing_wfpi:,} |"
            if have_d2_dir
            else f"| In dataset, discovered on a missing WFPI forecast-2 date | not computed "
            f"({WFPI_2021_D2_DIR.name} not found) |"
        ),
        f"| **In dataset (filter pipeline)** | **{len(r_ok):,}** |",
        f"| Scenario files `*.npy` on disk | {n_scenario_files:,} |",
        f"| In dataset with a scenario file (Fig. 6 legend 'Fire in dataset') | {n_ds:,} |",
        f"| In dataset without a scenario file (not drawn) | {len(no_scenario):,}"
        + (f" ({', '.join(no_scenario['_scenario_base'])})" if len(no_scenario) else "")
        + " |",
        "",
        fig6_note,
        "",
        "## Benchmark pool",
        "",
        f"| Scenarios with date/time in config | {len(valid_scenarios):,} |",
        f"| Random benchmark subset | {BENCHMARK_SUBSET_SIZE} (seed {RANDOM_SEED}) |",
        "",
    ]
    (OUT_DIR / "counts.md").write_text("\n".join(stats_lines))

    print(f"Figures and counts → {OUT_DIR}")


if __name__ == "__main__":
    main()
