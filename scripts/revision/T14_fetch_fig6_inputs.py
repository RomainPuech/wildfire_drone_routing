#!/usr/bin/env python3
"""T14.3 - Fetch, from the public Zenodo data record only, the inputs that the
Fig. 6 explainer (generate_paper_2021_dataset_explainer.py) needs, without
downloading the full 11 GB record.

Individual members are extracted from the multi-GB zips by HTTP range requests
on the zip central directory (only the bytes of the requested members are
transferred). Total transfer is about 0.6 GB.

Inputs fetched (Zenodo record 10.5281/zenodo.21359921):
  raw_creation_inputs.part01.zip : one WFPI forecast-1 daily zip (grid georeference)
  raw_creation_inputs.part06.zip : USFS_ignition_points.csv
  raw_creation_inputs.part07.zip : tl_2024_06_tract/*, tl_2025_us_uac20/*
  day1_wfpi_2020.zip             : whole archive (2020 day-1 WFPI rasters)
The explainer only reads the *file names* of the WFPI forecast-2 2021 archives
(to find dates without forecast data). Those names are taken from the Zenodo
central directory and written as empty placeholder files.

Usage:
    python scripts/revision/T14_fetch_fig6_inputs.py --code-root <unpacked Zenodo code archive>
Then run the explainer inside <code-root> (see results/revision/T14.md).
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from T14_zenodo_check import HTTPRangeFile, get_json  # noqa: E402

RID = "21359921"
F1 = "2021_Wind-enhanced_Fire_Potential_Index_Forecast_1_DATA/"
F2 = "2021_Wind-enhanced_Fire_Potential_Index_Forecast_2_DATA/"


def open_remote(files: dict, key: str) -> zipfile.ZipFile:
    f = files[key]
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(f["links"]["self"], f["size"]), buffer_size=8 << 20))


def extract(z: zipfile.ZipFile, member: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with z.open(member) as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 << 20)
    print(f"  {member} -> {dest} ({dest.stat().st_size/1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.code_root.resolve()
    data = root / "code" / "dataset_creation" / "nature_dataset_creation" / "data"
    rec = get_json(f"https://zenodo.org/api/records/{RID}")
    files = {f["key"]: f for f in rec["files"]}

    # forecast-1 sample (first daily zip of part01) + forecast-2 placeholder names
    n_f2 = 0
    for key in sorted(files):
        if not key.startswith("raw_creation_inputs"):
            continue
        z = open_remote(files, key)
        names = z.namelist()
        if key.endswith("part01.zip"):
            first = sorted(n for n in names if n.startswith(F1) and n.endswith(".zip"))[0]
            extract(z, first, data / first)
        for n in names:
            if n.startswith(F2) and n.endswith(".zip"):
                p = data / n
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()
                n_f2 += 1
        if key.endswith("part06.zip"):
            extract(z, "USFS_ignition_points.csv", data / "USFS_ignition_points.csv")
        if key.endswith("part07.zip"):
            for n in names:
                if n.startswith(("tl_2024_06_tract/", "tl_2025_us_uac20/")) and not n.endswith("/"):
                    extract(z, n, data / n)
    print(f"  forecast-2 2021 placeholders written: {n_f2}")

    # day-1 2020 WFPI rasters -> California2020Dataset_Day1/
    z = open_remote(files, "day1_wfpi_2020.zip")
    d1 = root / "California2020Dataset_Day1"
    for n in z.namelist():
        if n.endswith(".npy"):
            extract(z, n, d1 / Path(n).name)


if __name__ == "__main__":
    main()
