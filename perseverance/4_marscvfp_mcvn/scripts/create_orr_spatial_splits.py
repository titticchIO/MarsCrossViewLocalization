from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GroupInfo:
    key: str
    site: str
    sample_px: float
    line_px: float
    rows: tuple[dict[str, str], ...]


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def row_group_key(row: dict[str, str], group_column: str) -> str:
    value = row.get(group_column)
    if value:
        return str(value)
    return f"{int(row['site']):03d}{int(row['drive']):04d}"


def row_site(row: dict[str, str]) -> str:
    return str(row.get("site") or row.get("loc_site") or "")


def row_coords(row: dict[str, str]) -> tuple[float, float]:
    sample_keys = ("map_pixel_sample", "center_map_pixel_sample", "base_map_pixel_sample")
    line_keys = ("map_pixel_line", "center_map_pixel_line", "base_map_pixel_line")
    sample = next((row[key] for key in sample_keys if row.get(key)), None)
    line = next((row[key] for key in line_keys if row.get(key)), None)
    if sample is None or line is None:
        raise KeyError("Missing map pixel coordinates in row.")
    return float(sample), float(line)


def collect_groups(rows: list[dict[str, str]], group_column: str) -> list[GroupInfo]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row_group_key(row, group_column), []).append(row)

    out: list[GroupInfo] = []
    for key, group_rows in grouped.items():
        coords = np.asarray([row_coords(row) for row in group_rows], dtype=np.float64)
        sites = sorted({row_site(row) for row in group_rows})
        out.append(
            GroupInfo(
                key=key,
                site=sites[0] if sites else "",
                sample_px=float(coords[:, 0].mean()),
                line_px=float(coords[:, 1].mean()),
                rows=tuple(group_rows),
            )
        )
    return sorted(out, key=lambda group: group.key)


def flatten(groups: list[GroupInfo]) -> list[dict[str, str]]:
    return [row for group in groups for row in group.rows]


def group_distance_m(a: GroupInfo, b: GroupInfo, orbital_mpp: float) -> float:
    return math.hypot(a.sample_px - b.sample_px, a.line_px - b.line_px) * orbital_mpp


def shuffled(items: list[Any], seed: int) -> list[Any]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(items))
    rng.shuffle(indices)
    return [items[int(index)] for index in indices]


def assign_random_groups(
    groups: list[GroupInfo],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> tuple[list[GroupInfo], list[GroupInfo], list[GroupInfo]]:
    ordered = shuffled(groups, seed)
    train_cut = int(round(len(ordered) * train_ratio))
    val_cut = train_cut + int(round(len(ordered) * val_ratio))
    return ordered[:train_cut], ordered[train_cut:val_cut], ordered[val_cut:]


def create_site_split(
    groups: list[GroupInfo],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> dict[str, list[GroupInfo]]:
    by_site: dict[str, list[GroupInfo]] = {}
    for group in groups:
        by_site.setdefault(group.site, []).append(group)
    sites = shuffled(sorted(by_site), seed)
    train_cut = int(round(len(sites) * train_ratio))
    val_cut = train_cut + int(round(len(sites) * val_ratio))
    site_sets = {
        "train": set(sites[:train_cut]),
        "val": set(sites[train_cut:val_cut]),
        "test": set(sites[val_cut:]),
    }
    return {
        split: [group for group in groups if group.site in selected_sites]
        for split, selected_sites in site_sets.items()
    }


def create_buffered_split(
    groups: list[GroupInfo],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    buffer_m: float,
    orbital_mpp: float,
) -> dict[str, list[GroupInfo]]:
    # Select validation/test first, then exclude from train every group too close
    # to the held-out positions. This gives a strict spatial holdout instead of
    # letting nearby orbital crops leak into training.
    ordered = shuffled(groups, seed)
    val_count = int(round(len(ordered) * val_ratio))
    test_count = int(round(len(ordered) * max(0.0, 1.0 - train_ratio - val_ratio)))
    val_groups = ordered[:val_count]
    test_groups = ordered[val_count : val_count + test_count]
    holdout_keys = {group.key for group in val_groups + test_groups}
    holdouts = val_groups + test_groups

    train_groups: list[GroupInfo] = []
    excluded: list[GroupInfo] = []
    for group in groups:
        if group.key in holdout_keys:
            continue
        nearest_holdout = min(
            (group_distance_m(group, holdout, orbital_mpp) for holdout in holdouts),
            default=float("inf"),
        )
        if nearest_holdout < buffer_m:
            excluded.append(group)
        else:
            train_groups.append(group)

    return {
        "train": train_groups,
        "val": val_groups,
        "test": test_groups,
        "excluded_buffer": excluded,
    }


def create_site_buffered_split(
    groups: list[GroupInfo],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    buffer_m: float,
    orbital_mpp: float,
) -> dict[str, list[GroupInfo]]:
    # Hold out complete sites first, then remove train groups too close to
    # those held-out sites. This is stricter than a pose split but preserves
    # more training data than randomly scattering held-out poses everywhere.
    by_site: dict[str, list[GroupInfo]] = {}
    for group in groups:
        by_site.setdefault(group.site, []).append(group)
    sites = shuffled(sorted(by_site), seed)
    val_count = int(round(len(sites) * val_ratio))
    test_count = int(round(len(sites) * max(0.0, 1.0 - train_ratio - val_ratio)))
    val_sites = set(sites[:val_count])
    test_sites = set(sites[val_count : val_count + test_count])
    holdout_sites = val_sites | test_sites
    val_groups = [group for group in groups if group.site in val_sites]
    test_groups = [group for group in groups if group.site in test_sites]
    holdouts = val_groups + test_groups

    train_groups: list[GroupInfo] = []
    excluded: list[GroupInfo] = []
    for group in groups:
        if group.site in holdout_sites:
            continue
        nearest_holdout = min(
            (group_distance_m(group, holdout, orbital_mpp) for holdout in holdouts),
            default=float("inf"),
        )
        if nearest_holdout < buffer_m:
            excluded.append(group)
        else:
            train_groups.append(group)

    return {
        "train": train_groups,
        "val": val_groups,
        "test": test_groups,
        "excluded_buffer": excluded,
    }


def group_sort_key(group: GroupInfo) -> tuple[int, int, str]:
    row = group.rows[0]
    try:
        site = int(row.get("site") or 0)
    except ValueError:
        site = 0
    try:
        drive = int(row.get("drive") or 0)
    except ValueError:
        drive = 0
    return site, drive, group.key


def create_route_buffered_split(
    groups: list[GroupInfo],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    buffer_m: float,
    orbital_mpp: float,
    window_stride: int,
) -> dict[str, list[GroupInfo]]:
    # Keep validation/test as contiguous blocks along the site/drive ordering.
    # This avoids scattering holdouts throughout the traverse, so the spatial
    # buffer removes fewer otherwise useful training examples.
    ordered = sorted(groups, key=group_sort_key)
    count = len(ordered)
    val_count = int(round(count * val_ratio))
    test_count = int(round(count * max(0.0, 1.0 - train_ratio - val_ratio)))
    if val_count < 1 or test_count < 1:
        raise ValueError("Validation and test windows must contain at least one group.")
    stride = max(1, window_stride)

    coords = np.asarray([(group.sample_px, group.line_px) for group in ordered], dtype=np.float64)
    delta = coords[:, None, :] - coords[None, :, :]
    distances_m = np.sqrt((delta * delta).sum(axis=2)) * orbital_mpp

    best: tuple[int, int, int, np.ndarray] | None = None
    val_starts = list(range(0, count - val_count + 1, stride))
    test_starts = list(range(0, count - test_count + 1, stride))
    if val_starts[-1] != count - val_count:
        val_starts.append(count - val_count)
    if test_starts[-1] != count - test_count:
        test_starts.append(count - test_count)

    for val_start in val_starts:
        val_idx = np.arange(val_start, val_start + val_count)
        val_mask = np.zeros(count, dtype=bool)
        val_mask[val_idx] = True
        for test_start in test_starts:
            test_idx = np.arange(test_start, test_start + test_count)
            if val_mask[test_idx].any():
                continue
            holdout_mask = val_mask.copy()
            holdout_mask[test_idx] = True
            holdout_idx = np.flatnonzero(holdout_mask)
            nearest = distances_m[:, holdout_idx].min(axis=1)
            train_mask = (~holdout_mask) & (nearest >= buffer_m)
            train_count = int(train_mask.sum())
            # Primary objective: keep more training data. Tie-breakers: keep
            # windows away from the edges and apart from each other.
            center_bonus = -abs((val_start + val_count / 2.0) - count / 2.0)
            separation = abs(test_start - val_start)
            score = (train_count, int(separation), int(center_bonus))
            if best is None or score > (best[0], best[1], best[2]):
                best = (train_count, int(separation), int(center_bonus), holdout_mask)

    if best is None:
        raise RuntimeError("Could not create non-overlapping route windows.")

    holdout_mask = best[3]
    holdout_idx = np.flatnonzero(holdout_mask)
    nearest = distances_m[:, holdout_idx].min(axis=1)
    train_mask = (~holdout_mask) & (nearest >= buffer_m)
    excluded_mask = (~holdout_mask) & (~train_mask)

    # Recover val/test by taking the first contiguous holdout block as val and
    # the second as test, regardless of their order along the route.
    holdout_runs: list[np.ndarray] = []
    indices = np.flatnonzero(holdout_mask)
    start = 0
    for pos in range(1, len(indices) + 1):
        if pos == len(indices) or indices[pos] != indices[pos - 1] + 1:
            holdout_runs.append(indices[start:pos])
            start = pos
    if len(holdout_runs) != 2:
        raise RuntimeError("Expected two contiguous held-out route windows.")
    val_idx, test_idx = holdout_runs[0], holdout_runs[1]
    if len(val_idx) != val_count:
        val_idx, test_idx = test_idx, val_idx

    return {
        "train": [ordered[index] for index in np.flatnonzero(train_mask)],
        "val": [ordered[index] for index in val_idx],
        "test": [ordered[index] for index in test_idx],
        "excluded_buffer": [ordered[index] for index in np.flatnonzero(excluded_mask)],
    }


def nearest_cross_split_m(
    groups: list[GroupInfo],
    reference: list[GroupInfo],
    orbital_mpp: float,
) -> list[float]:
    if not reference:
        return []
    return [
        min(group_distance_m(group, ref, orbital_mpp) for ref in reference)
        for group in groups
    ]


def distance_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "median": None, "p10": None, "p90": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "median": float(np.percentile(array, 50)),
        "p10": float(np.percentile(array, 10)),
        "p90": float(np.percentile(array, 90)),
    }


def summarize(
    splits: dict[str, list[GroupInfo]],
    mode: str,
    buffer_m: float,
    orbital_mpp: float,
) -> dict[str, Any]:
    train_groups = splits.get("train", [])
    summary: dict[str, Any] = {
        "mode": mode,
        "buffer_m": buffer_m if mode == "buffered" else None,
        "orbital_mpp": orbital_mpp,
        "splits": {},
        "overlap": {},
        "distance_to_train_m": {},
    }
    for split, groups in splits.items():
        summary["splits"][split] = {
            "groups": len(groups),
            "rows": sum(len(group.rows) for group in groups),
            "sites": len({group.site for group in groups}),
        }

    split_keys = {split: {group.key for group in groups} for split, groups in splits.items()}
    for left in ("train", "val", "test"):
        for right in ("train", "val", "test"):
            if left >= right:
                continue
            summary["overlap"][f"{left}_{right}"] = len(split_keys.get(left, set()) & split_keys.get(right, set()))

    for split in ("val", "test"):
        summary["distance_to_train_m"][split] = distance_stats(
            nearest_cross_split_m(splits.get(split, []), train_groups, orbital_mpp)
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create ORR splits with stricter spatial separation.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["buffered", "route_buffered", "site_buffered", "site", "pose"], default="buffered")
    parser.add_argument("--group-column", default="sitedrive")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--buffer-m", type=float, default=50.0)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--window-search-stride", type=int, default=10)
    args = parser.parse_args()

    rows = read_rows(args.input)
    groups = collect_groups(rows, args.group_column)
    if args.mode == "site":
        splits = create_site_split(groups, args.seed, args.train_ratio, args.val_ratio)
    elif args.mode == "pose":
        train, val, test = assign_random_groups(groups, args.seed, args.train_ratio, args.val_ratio)
        splits = {"train": train, "val": val, "test": test}
    elif args.mode == "site_buffered":
        splits = create_site_buffered_split(
            groups,
            args.seed,
            args.train_ratio,
            args.val_ratio,
            args.buffer_m,
            args.orbital_mpp,
        )
    elif args.mode == "route_buffered":
        splits = create_route_buffered_split(
            groups,
            args.seed,
            args.train_ratio,
            args.val_ratio,
            args.buffer_m,
            args.orbital_mpp,
            args.window_search_stride,
        )
    else:
        splits = create_buffered_split(
            groups,
            args.seed,
            args.train_ratio,
            args.val_ratio,
            args.buffer_m,
            args.orbital_mpp,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, split_groups in splits.items():
        write_rows(flatten(split_groups), args.output_dir / f"{split}.csv")
    summary = summarize(splits, args.mode, args.buffer_m, args.orbital_mpp)
    write_json(summary, args.output_dir / "split_summary.json")

    print(f"Input rows: {len(rows)}")
    print(f"Input groups: {len(groups)}")
    print(f"Mode: {args.mode}")
    print(f"Output dir: {args.output_dir}")
    for split, info in summary["splits"].items():
        print(f"{split}: rows={info['rows']} groups={info['groups']} sites={info['sites']}")
    for split, info in summary["distance_to_train_m"].items():
        print(f"{split} nearest train distance: {info}")


if __name__ == "__main__":
    main()
