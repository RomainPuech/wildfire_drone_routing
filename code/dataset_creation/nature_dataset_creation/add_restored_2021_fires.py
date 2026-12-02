#!/usr/bin/env python3
"""
Add to California2021Dataset the 2021 fires that the WFPI-date filter removed.

Background
----------
`create_california_2021_dataset.py` drops every 2021 fire whose discovery date
has no WFPI forecast-2 daily zip (27 dates in 2021). That filter is not needed by
the benchmark: the simulation and routing use the committed static risk map and
the per-fire ignition point/date/time, not the daily WFPI forecast of the
discovery date. This script restores those fires *on top of* the filtered
dataset, without touching anything already in it:

  * the existing scenario files in `scenarii/` are never rewritten;
  * the existing entries of `config_california_2021.json` keep their values and
    their order; the new `offset_`/`date_`/`time_` entries are appended at the end
    (same `json.dump(indent=2)` format, no trailing newline).

Offsets (`offset_<base>`, the ignition-to-discovery lag in 30-min steps)
------------------------------------------------------------------------
`create_california_2021_dataset.py` draws one `random.randint(1, 12)` per kept
fire, in CSV order, after `random.seed(42)`. One stream covers all fires, so
switching the WFPI-date filter off in that script would shift the stream and
re-draw the offsets of most existing fires. This script therefore computes two
streams over the same unfiltered candidate list:

  * filtered stream (draws only for fires NOT on a missing-WFPI date): must
    reproduce every existing config entry exactly (gate; the script aborts
    otherwise), so the existing offsets are provably those of the original run;
  * unfiltered stream (draws for every candidate fire, including the dropped
    duplicate below): the restored fires take their offsets from this stream,
    i.e. the values the original script would have drawn for them with the
    filter switched off.

Duplicate rule
--------------
A restored fire is skipped (no scenario file, no config entry) if its scenario
base name equals, case-insensitively, the base of an earlier candidate in CSV
order with the same UNIQFIREID. In 2021 this drops exactly one record,
`Frisco_2021-CAENF-001854` (00:00 UTC), a duplicate of `FRISCO_2021-CAENF-001854`
(13:27 UTC, kept): same UNIQFIREID, same 1 km cell, so the scenario file is the
same either way. On a case-insensitive file system the two names are one file.
The existing filtered set already contains such a pair (Lion/LION,
2021-CAENF-011521): it has config keys for both but a single scenario file
`Lion_...` (written on a case-insensitive file system, it holds the cell of the
later LION record). That pre-existing pair is left exactly as committed; for the
restored fires the duplicate is dropped from both the files and the config, so
each restored fire is simulated once.

Result for 2021: 55 restored fires (the 56 on missing-WFPI dates minus Frisco_),
i.e. 981 + 55 = 1,036 scenario files and 55 x 3 new config entries.

Rebuilding California2021Dataset from scratch
---------------------------------------------
  1. python code/dataset_creation/nature_dataset_creation/create_california_2021_dataset.py
     (filter applied: the committed 981-file dataset; this also rewrites the config,
     dropping any restored entries)
  2. python code/dataset_creation/nature_dataset_creation/add_restored_2021_fires.py
     (adds the 55 restored fires -> 1,036)
Do NOT run remove_2021_fires_missing_wfpi_dates.py afterwards: it would delete
the restored fires again.

Inputs (the same raw inputs as create_california_2021_dataset.py, default
`<this dir>/data/`, see README "Large inputs"): USFS_ignition_points.csv, the
TIGER tract and urban-area shapefiles, the 2021 WFPI forecast-2 zip directory
(only the file names are read, to find the missing dates) and, optionally, one
WFPI zip for the grid georeference (otherwise `wfpi_georef.json` is used; when a
zip is found, its cropped grid is asserted equal to `wfpi_georef.json`).
Environment: the geo env (geopandas, rasterio, pyproj).

Usage (from the repo root):
    python code/dataset_creation/nature_dataset_creation/add_restored_2021_fires.py \
        [--data-dir <raw inputs>] [--dataset-dir California2021Dataset] \
        [--out-dir <dir>] [--dry-run] [--report <json>]
With --out-dir, the updated config and the restored scenario files are written to
<dir> (config_california_2021.json, scenarii/) and the dataset is left untouched.
Re-running in place is a no-op (files and entries already present and identical).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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
from rasterio.crs import CRS
from shapely.geometry import Point

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "code"))
from dataset import save_scenario_ignition_point  # noqa: E402

GEOREF_JSON = SCRIPT_DIR / "wfpi_georef.json"
YEAR = 2021


def sanitize(s):
    """Filesystem-safe scenario base name (same as create_california_2021_dataset.py)."""
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(s))


def get_missing_wfpi_dates(d2_dir: Path) -> set[str]:
    """YYYYMMDD dates of YEAR without a forecast-2 zip (same rule as create_california_2021_dataset.py)."""
    zips = list(d2_dir.glob("wfpi-forecast-2_data_*_*.zip")) if d2_dir.is_dir() else []
    if not zips:
        raise FileNotFoundError(f"No WFPI forecast-2 zips in {d2_dir}: cannot identify the missing dates")
    have = set()
    for f in zips:
        parts = f.stem.split("_")
        if len(parts) >= 4 and len(parts[3]) == 8:
            have.add(parts[3])
    n_days = (date(YEAR + 1, 1, 1) - date(YEAR, 1, 1)).days
    all_days = {(date(YEAR, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(n_days)}
    return all_days - have


def _wfpi_raw_georef(data_dir: Path):
    """Raw (uncropped) transform/CRS/shape from a WFPI zip that holds a GeoTIFF, or None."""
    candidates = sorted((data_dir / "2020_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA").glob("wfpi-forecast-2_data_*.zip"))
    candidates += sorted((data_dir / f"{YEAR}_Wind-enhanced_Fire_Potential_Index_Forecast_1_DATA").glob("wfpi-forecast-1_data_*.zip"))
    candidates += sorted((data_dir / f"{YEAR}_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA").glob("wfpi-forecast-2_data_*.zip"))
    for z in candidates:
        if z.stat().st_size == 0:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(str(z)) as zf:
                zf.extractall(tmp)
            tifs = [f for f in Path(tmp).rglob("*") if f.suffix in (".tif", ".tiff") and not f.name.endswith(".xml")]
            if not tifs:
                continue
            with rasterio.open(str(tifs[0])) as src:
                return src.transform, src.crs, src.height, src.width, z.name
    return None


def get_grid(data_dir: Path):
    """Cropped WFPI grid (transform, CRS, H, W) and the CA boundary, as in create_california_2021_dataset.py."""
    geo = json.loads(GEOREF_JSON.read_text())
    ca_tracts = gpd.read_file(data_dir / "tl_2024_06_tract/tl_2024_06_tract.shp").to_crs("EPSG:4326")
    ca_tracts["geometry"] = ca_tracts.buffer(0)
    ca_boundary = ca_tracts.dissolve()
    raw = _wfpi_raw_georef(data_dir)
    if raw is None:
        cropped_t = Affine(*geo["cropped_transform"])
        wfpi_crs = CRS.from_wkt(geo["crs_wkt"])
        grid_h, grid_w = geo["crop_height"], geo["crop_width"]
        source = GEOREF_JSON.name
    else:
        raw_t, wfpi_crs, raw_H, raw_W, source = raw
        minx, miny, maxx, maxy = ca_boundary.to_crs(wfpi_crs).total_bounds
        buf = 50_000
        minx -= buf; miny -= buf; maxx += buf; maxy += buf
        row_min, col_min = rasterio.transform.rowcol(raw_t, minx, maxy)
        row_max, col_max = rasterio.transform.rowcol(raw_t, maxx, miny)
        row_min = max(0, int(np.floor(row_min))); col_min = max(0, int(np.floor(col_min)))
        row_max = min(raw_H, int(np.ceil(row_max)) + 1); col_max = min(raw_W, int(np.ceil(col_max)) + 1)
        cropped_t = Affine(raw_t.a, raw_t.b, raw_t.c + col_min * raw_t.a,
                           raw_t.d, raw_t.e, raw_t.f + row_min * raw_t.e)
        grid_h, grid_w = row_max - row_min, col_max - col_min
        assert list(cropped_t)[:6] == geo["cropped_transform"] and (grid_h, grid_w) == (geo["crop_height"], geo["crop_width"]), \
            f"grid from {source} differs from {GEOREF_JSON.name}: {cropped_t}, {grid_h}x{grid_w}"
    return cropped_t, wfpi_crs, grid_h, grid_w, ca_boundary, source


def build_candidates(data_dir: Path, mask: np.ndarray) -> tuple[pd.DataFrame, str]:
    """All YEAR fires that pass every filter of create_california_2021_dataset.py except the
    WFPI-date filter, in the order that script iterates them, with both offset streams."""
    cropped_t, wfpi_crs, grid_h, grid_w, ca_boundary, georef_source = get_grid(data_dir)
    transformer = Transformer.from_crs("EPSG:4326", wfpi_crs, always_xy=True)

    def to_rowcol(lat, lon):
        x, y = transformer.transform(lon, lat)
        r, c = rasterio.transform.rowcol(cropped_t, x, y)
        return int(r), int(c)

    df_all = pd.read_csv(data_dir / "USFS_ignition_points.csv", low_memory=False)
    urban_gdf = gpd.read_file(data_dir / "tl_2025_us_uac20/tl_2025_us_uac20.shp").to_crs("EPSG:4326")
    urban_gdf["geometry"] = urban_gdf.buffer(0)
    df = df_all[
        (df_all["FIREYEAR"] == YEAR)
        & (df_all["UNIQFIREID"].str.startswith(f"{YEAR}-CA", na=False))
        & (df_all["FIRETYPECATEGORY"] == "WF")
        & (df_all["LATDD83"].notna())
        & (df_all["LONGDD83"].notna())
        & (df_all["DISCOVERYDATETIME"].notna())
    ].copy()
    df["discovery_dt"] = pd.to_datetime(df["DISCOVERYDATETIME"], errors="coerce", utc=True)
    df = df[df["discovery_dt"].notna()]
    fire_gdf = gpd.GeoDataFrame(df, geometry=[Point(lon, lat) for lon, lat in zip(df["LONGDD83"], df["LATDD83"])],
                                crs="EPSG:4326")
    in_ca = gpd.sjoin(fire_gdf, ca_boundary[["geometry"]], how="inner", predicate="within")
    fire_gdf = fire_gdf.loc[in_ca.index]
    in_urban = gpd.sjoin(fire_gdf, urban_gdf[["geometry"]], how="inner", predicate="within")
    non_urban = fire_gdf[~fire_gdf.index.isin(in_urban.index)].copy()
    rc = [to_rowcol(lat, lon) for lat, lon in zip(non_urban["LATDD83"], non_urban["LONGDD83"])]
    non_urban["_row"] = [r for r, _ in rc]
    non_urban["_col"] = [c for _, c in rc]
    in_bounds = ((non_urban["_row"] >= 0) & (non_urban["_row"] < grid_h)
                 & (non_urban["_col"] >= 0) & (non_urban["_col"] < grid_w))
    in_bounds_gdf = non_urban[in_bounds].copy()
    in_mask = in_bounds_gdf.apply(lambda r: mask[int(r["_row"]), int(r["_col"])] == 1, axis=1)
    kept = in_bounds_gdf[in_mask].copy()

    missing = get_missing_wfpi_dates(data_dir / f"{YEAR}_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA")
    rng_filtered, rng_unfiltered = random.Random(42), random.Random(42)  # == random.seed(42) + random.randint
    recs = []
    for idx, r in kept.iterrows():
        fire_name = r.get("FIRENAME") or r.get("UNIQFIREID") or "Fire"
        uniq = r.get("UNIQFIREID", "")
        dt = r["discovery_dt"]
        dt = dt.to_pydatetime() if hasattr(dt, "to_pydatetime") else dt
        date_str = dt.strftime("%Y%m%d")
        on_missing = date_str in missing
        recs.append(dict(
            base=f"{sanitize(fire_name)}_{sanitize(uniq)}", csv_index=idx, UNIQFIREID=uniq,
            FIRENAME=r.get("FIRENAME"), DISCOVERYDATETIME=r["DISCOVERYDATETIME"],
            LATDD83=r["LATDD83"], LONGDD83=r["LONGDD83"], row=int(r["_row"]), col=int(r["_col"]),
            date=date_str, time=dt.strftime("%H%M"), on_missing_wfpi_date=on_missing,
            offset_unfiltered=rng_unfiltered.randint(1, 12),
            offset_filtered=None if on_missing else rng_filtered.randint(1, 12),
        ))
    return pd.DataFrame(recs), georef_source


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=SCRIPT_DIR / "data", help="raw creation inputs")
    ap.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / f"California{YEAR}Dataset")
    ap.add_argument("--mask", type=Path, default=PROJECT_ROOT / "California2020Dataset" / "mask_union_burnable_no_snow_excluded_day1.npy",
                    help="mask used by create_california_2021_dataset.py (must equal <dataset-dir>/mask.npy)")
    ap.add_argument("--out-dir", type=Path, default=None, help="write here instead of in place")
    ap.add_argument("--dry-run", action="store_true", help="run all checks, write nothing")
    ap.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    a = ap.parse_args()

    ds = a.dataset_dir
    cfg_path = ds / f"config_california_{YEAR}.json"
    scen_dir = ds / "scenarii"
    assert md5(a.mask) == md5(ds / "mask.npy"), f"{a.mask} differs from {ds / 'mask.npy'}"
    cfg_text = cfg_path.read_text()
    cfg = json.loads(cfg_text)
    assert json.dumps(cfg, indent=2) == cfg_text, "existing config is not in json.dump(indent=2) format"

    cand, georef_source = build_candidates(a.data_dir, np.load(a.mask))
    print(f"Candidates without the WFPI-date filter: {len(cand)} (grid from {georef_source})")

    # Gate: the filtered stream reproduces every entry the original (filtered) run wrote,
    # plus any entries this script appended earlier (idempotent re-run).
    filt = cand[~cand["on_missing_wfpi_date"]]
    expected_filtered = {}
    for r in filt.itertuples():
        expected_filtered[f"offset_{r.base}"] = int(r.offset_filtered)
        expected_filtered[f"date_{r.base}"] = r.date
        expected_filtered[f"time_{r.base}"] = r.time
    n_filtered_keys = len(expected_filtered)
    assert list(cfg.items())[:n_filtered_keys] == list(expected_filtered.items()), \
        "existing config is not the output of the filtered create_california_2021_dataset.py run"

    # Restored fires: on a missing-WFPI date, minus case-insensitive duplicates of an earlier
    # candidate with the same UNIQFIREID (the earlier one is kept).
    first_by_key, dropped, restored = {}, [], []
    for r in cand.itertuples():
        key = r.base.lower()
        prev = first_by_key.get(key)
        if prev is not None and prev.UNIQFIREID == r.UNIQFIREID and r.on_missing_wfpi_date:
            assert (prev.row, prev.col) == (r.row, r.col), f"duplicate {r.base} is not in the cell of {prev.base}"
            dropped.append(dict(dropped=r.base, kept=prev.base, UNIQFIREID=r.UNIQFIREID, row=r.row, col=r.col,
                                date=r.date, time=r.time))
            continue
        first_by_key.setdefault(key, r)
        if r.on_missing_wfpi_date:
            restored.append(r)
    print(f"On missing WFPI dates: {int(cand['on_missing_wfpi_date'].sum())}; dropped duplicates: "
          f"{[d['dropped'] + ' (kept ' + d['kept'] + ')' for d in dropped]}; restored: {len(restored)}")

    existing_lower = {p.name.lower() for p in scen_dir.glob("*.npy")}
    new_entries = {}
    for r in restored:
        for k, v in ((f"offset_{r.base}", int(r.offset_unfiltered)), (f"date_{r.base}", r.date), (f"time_{r.base}", r.time)):
            assert k not in expected_filtered, f"{k} already written by the filtered run"
            new_entries[k] = v
    extra_existing = {k: v for k, v in list(cfg.items())[n_filtered_keys:]}
    if extra_existing:  # re-run: must be exactly a prefix-equal copy of what we would append
        assert extra_existing == new_entries, "config holds entries beyond the filtered run that differ from the restored set"
    new_cfg = dict(expected_filtered)
    new_cfg.update(new_entries)
    new_text = json.dumps(new_cfg, indent=2)
    assert new_text.startswith(cfg_text[:-2]), "appending changed existing config bytes"

    out = a.out_dir or ds
    out_scen = out / "scenarii"
    written, unchanged = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for r in restored:
            name = f"{r.base}_scenario1.npy"
            tmp_path = Path(tmp) / name
            save_scenario_ignition_point(row=r.row, col=r.col, start_timestep=0, out_filename=str(tmp_path))
            data = tmp_path.read_bytes()
            target = out_scen / name
            if target.exists():
                assert target.read_bytes() == data, f"{target} exists with different content; refusing to overwrite"
                unchanged.append(name)
                continue
            if out == ds:
                assert name.lower() not in existing_lower, f"{name} collides (case-insensitively) with an existing file"
            if not a.dry_run:
                out_scen.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            written.append(name)
    if not a.dry_run and (new_text != cfg_text or out != ds):
        out.mkdir(parents=True, exist_ok=True)
        (out / cfg_path.name).write_text(new_text)

    n_files = len({p.name.lower() for p in scen_dir.glob("*.npy")} | {n.lower() for n in written})
    summary = dict(n_candidates=len(cand), n_on_missing_wfpi_date=int(cand["on_missing_wfpi_date"].sum()),
                   n_restored=len(restored), dropped_duplicates=dropped,
                   n_files_written=len(written), n_files_already_present=len(unchanged),
                   n_config_keys_before=len(cfg), n_config_keys_after=len(new_cfg),
                   n_scenario_files_after=n_files if out == ds else None,
                   georef_source=georef_source, dry_run=a.dry_run, out_dir=str(out),
                   restored=[dict(base=r.base, UNIQFIREID=r.UNIQFIREID, row=r.row, col=r.col, date=r.date,
                                  time=r.time, offset=int(r.offset_unfiltered)) for r in restored])
    print(json.dumps({k: v for k, v in summary.items() if k != "restored"}, indent=1))
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
