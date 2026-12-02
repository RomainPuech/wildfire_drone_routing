#!/usr/bin/env python3
"""
Remove redundant charging stations from a StationMaxUniformFixedDrones placement.

The $500M placement (test_budget_placement_station_max_uniform_fixed_drones_2021.py,
julia Max_Coverage_Kernel_Masked_Budget_StationMax_UniformFixedDrones, epsilon = 1)
stops at Gurobi's MIP gap / time limit with some charging stations whose removal
does not reduce the covered risk.  This script removes them after solving.

Coverage model (same as the MIP, evaluated at the incumbent):
  * risk r_ij: Pyrologix layer * 1 km mask, mean-pooled to the operational grid
    (coverage width 5 cells -> 261x161), repeated over the 7 operational substeps
    and divided by 7, then averaged over the first min(10, T) substeps as in Julia
    (so r_ij = pooled mean / 7);
  * feasible cells: max-pooled mask > 0;
  * an open station covers (binary) every feasible cell within the one-way reach
    (masked 8-neighbour BFS of floor(max_battery / 2) = 3 operational cells,
    port of reachable_masked_cells_within_reach);
  * a ground sensor covers its own cell;
  * covered risk = sum of r_ij over feasible cells covered by >= 1 device.

Pruning rule: repeatedly remove the station (together with its drones) whose
removal leaves the covered risk unchanged, i.e. whose uniquely covered risk
(cells covered by no other open station and no sensor) is <= tol * covered risk
(tol = 1e-9, relative), until no such station remains.  Ground sensors are kept.

Deterministic order: when several stations are removable, the first one in the
chosen order is removed, then the scan restarts.
  --order list  (default): order of "charging_station_locations" in the input JSON.
                This reproduces the paper's ..._fullpool_eps1_6h_pruned.json
                (359 -> 339 stations) exactly.
  --order coord: lexicographic (row, col) order of the station coordinates.
                This reproduces ..._fullpool_ws500f20_6h_pruned.json
                (epsilon = 0.1 solve, 505 -> 422 stations) exactly.
Removing a station can only increase the unique coverage of the others, so a
station that is not removable never becomes removable later; the result is
therefore the same as a single pass in that order.

The output JSON has the input's schema (ground_sensor_locations,
charging_station_locations, drones_per_charging_station, device_counts,
budget_millions, strategy if present) plus "pruned_from", as in the existing
..._ws500f20_6h_pruned.json.  The station order of the input is preserved.

Example (reproduce the paper's $500M deployment):
  python3 scripts/prune_redundant_stations.py \
      California2021Dataset/logs/sensor_alloc_GaussianBudget500M_StationMaxUniformFixedDrones_261x161_mean_fullpool_eps1_6h.json
writes ..._fullpool_eps1_6h_pruned.json next to the input (refuses to overwrite an
existing file unless --overwrite is given).  Only numpy is required.
"""

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "California2021Dataset"

# Constants of test_budget_placement_station_max_uniform_fixed_drones_2021.py
CELL_SIZE_M = 1000
SPEED_M_PER_MIN = 600
COVERAGE_R_M = 2900
COST_SENSOR = 0.1     # USD million
COST_STATION = 0.15   # USD million
COST_DRONE = 0.05     # USD million


def operational_geometry(cell_size_m, speed, coverage_r_m):
    """Coverage width (pooling factor) and substeps, as compute_operational_substeps."""
    w = max(1, round(2 * coverage_r_m / cell_size_m))
    if w % 2 == 0:
        w -= 1
    substeps = max(1, round((60 * speed) // (w * cell_size_m)))
    return w, substeps


def pool(a, k, fn):
    n, m = a.shape[-2] // k, a.shape[-1] // k
    a = a[..., : n * k, : m * k]
    return fn(a.reshape(a.shape[:-2] + (n, k, m, k)), axis=(-3, -1))


def build_risk_and_mask(dataset_dir, risk_map=None, mask_file=None,
                        cell_size_m=CELL_SIZE_M, speed=SPEED_M_PER_MIN, coverage_r_m=COVERAGE_R_M):
    """Return (r, mask, substeps) on the operational grid, as the placement pipeline."""
    w, substeps = operational_geometry(cell_size_m, speed, coverage_r_m)
    if risk_map is not None:
        # pre-rescaled map as cached by the entry script (T x N x M)
        static_map = np.load(risk_map).astype(np.float64)
    else:
        raw = np.load(Path(dataset_dir) / "static_risk_pyrologix.npy").astype(np.float64)
        mask_full = np.load(Path(dataset_dir) / "mask.npy").astype(np.float64)
        if raw.ndim == 2:
            raw = raw[None]
        pooled = pool(raw * mask_full, w, np.mean)            # pool_burnmap_mean
        static_map = np.repeat(pooled, substeps, axis=0) / substeps
    if mask_file is not None:
        mask = np.load(mask_file).astype(np.float64)
    else:
        mask = pool(np.load(Path(dataset_dir) / "mask.npy").astype(np.float64), w, np.max)  # pool_mask(mode="max")
    if static_map.ndim == 3:
        t = static_map.shape[0]
        r = static_map[: min(10, t)].mean(axis=0) if t != 1 else static_map[0]
    else:
        r = static_map
    return r, mask, substeps


def reachable(station, mask, reach):
    """Port of julia reachable_masked_cells_within_reach (0-indexed)."""
    N, M = mask.shape
    if mask[station] <= 0:
        return []
    x0, x1 = max(0, station[0] - reach), min(N - 1, station[0] + reach)
    y0, y1 = max(0, station[1] - reach), min(M - 1, station[1] + reach)
    dist = {station: 0}
    q = deque([station])
    while q:
        c = q.popleft()
        if dist[c] >= reach:
            continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = c[0] + dx, c[1] + dy
                if not (x0 <= nx <= x1 and y0 <= ny <= y1):
                    continue
                if mask[nx, ny] <= 0 or (nx, ny) in dist:
                    continue
                dist[(nx, ny)] = dist[c] + 1
                q.append((nx, ny))
    return list(dist.keys())


def covered_risk(stations, sensors, r, mask, reach):
    cov = np.zeros(r.shape, dtype=bool)
    for s in stations:
        for c in reachable(s, mask, reach):
            cov[c] = True
    for g in sensors:
        if mask[g] > 0:
            cov[g] = True
    return float(r[cov & (mask > 0)].sum())


def prune(stations, sensors, r, mask, reach, tol=1e-9, order="list"):
    """Return (kept_indices, removed_indices_in_removal_order, removal_losses)."""
    cells = [reachable(s, mask, reach) for s in stations]
    count = np.zeros(r.shape, dtype=np.int32)
    for cl in cells:
        for c in cl:
            count[c] += 1
    sensor_cov = np.zeros(r.shape, dtype=bool)
    for g in sensors:
        if mask[g] > 0:
            sensor_cov[g] = True
    base = covered_risk(stations, sensors, r, mask, reach)
    thr = tol * base

    if order == "list":
        scan = list(range(len(stations)))
    elif order == "coord":
        scan = sorted(range(len(stations)), key=lambda i: (stations[i][0], stations[i][1], i))
    else:
        raise ValueError(f"unknown order {order!r}")

    def loss(i):
        return float(sum(r[c] for c in cells[i] if count[c] == 1 and not sensor_cov[c]))

    alive = set(scan)
    removed, losses = [], []
    while True:
        pick = None
        for i in scan:
            if i in alive:
                li = loss(i)
                if li <= thr:
                    pick = (i, li)
                    break
        if pick is None:
            break
        i, li = pick
        for c in cells[i]:
            count[c] -= 1
        alive.discard(i)
        removed.append(i)
        losses.append(li)
    kept = [i for i in range(len(stations)) if i in alive]
    return kept, removed, losses


def summarize(d, r, mask, reach, cost_sensor, cost_station, cost_drone):
    st = [tuple(x) for x in d["charging_station_locations"]]
    se = [tuple(x) for x in d["ground_sensor_locations"]]
    drones = [int(x) for x in d["drones_per_charging_station"]]
    spend = len(se) * cost_sensor + len(st) * cost_station + sum(drones) * cost_drone
    return {
        "n_ground_sensors": len(se),
        "n_charging_stations": len(st),
        "n_drones": int(sum(drones)),
        "spend_MUSD": round(spend, 6),
        "covered_risk": covered_risk(st, se, r, mask, reach),
    }


def input_tag(path):
    m = re.search(r"_(?:mean|max|sum)_(.+)$", Path(path).stem)
    return m.group(1) if m else Path(path).stem


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("input", help="unpruned sensor_alloc_*.json")
    p.add_argument("-o", "--output", default=None,
                   help="output JSON (default: <input stem>_pruned.json next to the input)")
    p.add_argument("--overwrite", action="store_true", help="allow overwriting an existing output file")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET),
                   help="directory with static_risk_pyrologix.npy and mask.npy (default: California2021Dataset)")
    p.add_argument("--risk-map", default=None,
                   help="optional pre-rescaled risk map (T x N x M) instead of rebuilding it from --dataset-dir")
    p.add_argument("--mask", default=None, help="optional pre-rescaled operational mask (N x M)")
    p.add_argument("--reach", type=int, default=None,
                   help="one-way reach in operational cells (default: floor(substeps / 2) = 3)")
    p.add_argument("--tol", type=float, default=1e-9,
                   help="relative tolerance on the covered-risk loss (default 1e-9)")
    p.add_argument("--order", choices=("list", "coord"), default="list",
                   help="tie-break order among removable stations (default: input list order)")
    p.add_argument("--cost-sensor", type=float, default=COST_SENSOR)
    p.add_argument("--cost-station", type=float, default=COST_STATION)
    p.add_argument("--cost-drone", type=float, default=COST_DRONE)
    p.add_argument("--compare-to", default=None,
                   help="existing pruned JSON to compare the result with (station set, counts, spend, covered risk)")
    p.add_argument("--report", default=None, help="write a JSON report (pruning and comparison) to this path")
    a = p.parse_args(argv)

    in_path = Path(a.input)
    out_path = Path(a.output) if a.output else in_path.with_name(in_path.stem + "_pruned.json")
    if out_path.exists() and not a.overwrite:
        sys.exit(f"refusing to overwrite existing {out_path} (use -o or --overwrite)")

    r, mask, substeps = build_risk_and_mask(a.dataset_dir, a.risk_map, a.mask)
    reach = a.reach if a.reach is not None else substeps // 2
    costs = (a.cost_sensor, a.cost_station, a.cost_drone)

    d = json.loads(in_path.read_text())
    stations = [tuple(int(v) for v in x) for x in d["charging_station_locations"]]
    sensors = [tuple(int(v) for v in x) for x in d["ground_sensor_locations"]]
    drones = [int(x) for x in d["drones_per_charging_station"]]
    if len(drones) != len(stations):
        sys.exit("drones_per_charging_station and charging_station_locations differ in length")

    kept, removed, losses = prune(stations, sensors, r, mask, reach, tol=a.tol, order=a.order)

    out = {}
    for k, v in d.items():
        if k == "charging_station_locations":
            out[k] = [list(stations[i]) for i in kept]
        elif k == "drones_per_charging_station":
            out[k] = [drones[i] for i in kept]
        elif k == "device_counts":
            out[k] = {
                "n_ground_sensors": len(sensors),
                "n_charging_stations": len(kept),
                "n_drones": int(sum(drones[i] for i in kept)),
            }
        else:
            out[k] = v
    out["pruned_from"] = f"{input_tag(in_path)} ({len(removed)} redundant stations removed)"

    before = summarize(d, r, mask, reach, *costs)
    after = summarize(out, r, mask, reach, *costs)
    rel_change = (after["covered_risk"] - before["covered_risk"]) / before["covered_risk"]
    if abs(rel_change) > a.tol:
        sys.exit(f"covered risk changed by {rel_change:.3e} (> tol); not writing output")

    out_path.write_text(json.dumps(out, indent=2) + "\n")

    report = {
        "input": str(in_path),
        "output": str(out_path),
        "order": a.order,
        "tol_relative": a.tol,
        "reach": reach,
        "grid": list(r.shape),
        "feasible_cells": int((mask > 0).sum()),
        "total_risk_feasible": float(r[mask > 0].sum()),
        "before": before,
        "after": after,
        "covered_risk_relative_change": rel_change,
        "removed_in_order": [
            {"input_index": i, "station": list(stations[i]), "unique_risk_at_removal": li}
            for i, li in zip(removed, losses)
        ],
    }
    print(f"{in_path.name}: {before['n_charging_stations']} -> {after['n_charging_stations']} stations, "
          f"{before['n_drones']} -> {after['n_drones']} drones, "
          f"spend {before['spend_MUSD']:.2f} -> {after['spend_MUSD']:.2f} M USD, "
          f"covered risk {before['covered_risk']:.6f} -> {after['covered_risk']:.6f} "
          f"(rel. change {rel_change:.1e})")
    print(f"wrote {out_path}")

    if a.compare_to:
        ref = json.loads(Path(a.compare_to).read_text())
        ref_sum = summarize(ref, r, mask, reach, *costs)
        mine = [tuple(x) for x in out["charging_station_locations"]]
        theirs = [tuple(int(v) for v in x) for x in ref["charging_station_locations"]]
        cmp = {
            "reference": str(a.compare_to),
            "reference_summary": ref_sum,
            "station_set_identical": set(mine) == set(theirs),
            "station_list_identical_incl_order": mine == theirs,
            "only_in_result": sorted(list(x) for x in set(mine) - set(theirs)),
            "only_in_reference": sorted(list(x) for x in set(theirs) - set(mine)),
            "ground_sensors_identical": [tuple(x) for x in out["ground_sensor_locations"]]
                                        == [tuple(x) for x in ref["ground_sensor_locations"]],
            "drones_per_station_identical": out["drones_per_charging_station"] == ref["drones_per_charging_station"],
            "device_counts_identical": out["device_counts"] == ref.get("device_counts"),
            "spend_identical": abs(after["spend_MUSD"] - ref_sum["spend_MUSD"]) < 1e-9,
            "covered_risk_abs_diff": after["covered_risk"] - ref_sum["covered_risk"],
            "keys_result": list(out.keys()),
            "keys_reference": list(ref.keys()),
        }
        report["comparison"] = cmp
        print(f"vs {Path(a.compare_to).name}: station set identical={cmp['station_set_identical']}, "
              f"order identical={cmp['station_list_identical_incl_order']}, "
              f"counts identical={cmp['device_counts_identical']}, spend identical={cmp['spend_identical']}, "
              f"covered risk diff={cmp['covered_risk_abs_diff']:.3e}")

    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {a.report}")


if __name__ == "__main__":
    main()
