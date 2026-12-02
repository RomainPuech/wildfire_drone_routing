"""T15: compare the package sets resolved by `conda env create --dry-run` logs.

Usage:
    python scripts/revision/T15_dryrun_diff.py <reference_dryrun.log> <other_dryrun.log> [...]

For each other log: exit line, number of packages, packages only in the reference / only
in the other log, and packages whose version changed. The pinned geospatial stack is
listed separately so that a change there is easy to spot.
"""
from __future__ import annotations

import re
import sys

CORE = ["python", "numpy", "gdal", "libgdal-core", "rasterio", "geopandas", "pyogrio",
        "pyproj", "shapely", "matplotlib-base", "freetype", "proj", "geos"]
PKG = re.compile(r"\s+- conda-forge/[^:]+::([^=]+)==([^=]+)=(\S+)")


def parse(path: str) -> tuple[dict, str]:
    pkgs, exit_line = {}, ""
    for line in open(path, errors="replace"):
        m = PKG.match(line)
        if m:
            pkgs[m.group(1)] = m.group(2)
        if line.startswith("exit="):
            exit_line = line.strip()
    return pkgs, exit_line


def main() -> None:
    ref, ref_exit = parse(sys.argv[1])
    print(f"reference {sys.argv[1].split('/')[-1]}: {len(ref)} packages; {ref_exit}")
    for path in sys.argv[2:]:
        other, ex = parse(path)
        print(f"\n== {path.split('/')[-1]}: {len(other)} packages; {ex}")
        if not other:
            print("  (no solution)")
            continue
        changed = sorted(f"{k} {ref[k]}->{other[k]}" for k in ref if k in other and ref[k] != other[k])
        print("  only in reference:", sorted(set(ref) - set(other)))
        print("  only in this log:", sorted(set(other) - set(ref)))
        print(f"  version changed ({len(changed)}):", changed)
        print("  pinned stack (reference -> this log):",
              [f"{k} {ref.get(k)}->{other.get(k)}" for k in CORE if ref.get(k) != other.get(k)] or "unchanged")


if __name__ == "__main__":
    main()
