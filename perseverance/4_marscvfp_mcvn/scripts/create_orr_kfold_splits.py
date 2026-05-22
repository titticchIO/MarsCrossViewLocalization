from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build group-based K-fold splits for the ORR/MCVLD all-variants dataset. "
            "Groups (default: site) are kept entirely inside a single fold so that "
            "spatially close samples never leak between train and validation. The "
            "held-out test.csv is left untouched."
        )
    )
    parser.add_argument(
        "--input-csv",
        action="append",
        default=None,
        help="CSV pooled into the K-fold partition. Repeat to add multiple. "
        "Defaults to train.csv and val.csv of the all-variants route-buffer split.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/kfold_site_5fold"),
        help="Directory where fold_*/train.csv and fold_*/val.csv are written.",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument(
        "--group-column",
        default="site",
        help="Column kept inside a single fold. Use 'site' for leave-region-out "
        "(extrapolation) or 'sitedrive' for scattered interpolation folds.",
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=0.0,
        help="Drop train groups whose centroid is within this distance (m) of any "
        "val group, mirroring the route_buffer protocol. 0 disables the buffer.",
    )
    parser.add_argument("--orbital-mpp", type=float, default=0.25, help="Map metres-per-pixel for buffer distances.")
    parser.add_argument("--line-col", default="map_pixel_line")
    parser.add_argument("--sample-col", default="map_pixel_sample")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used only to break ties between equally sized groups.",
    )
    return parser.parse_args()


def load_rows(paths: list[Path]) -> tuple[list[dict[str, str]], list[str]]:
    rows: list[dict[str, str]] = []
    fieldnames: list[str] | None = None
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if fieldnames is None:
                fieldnames = list(reader.fieldnames or [])
            rows.extend(reader)
    if fieldnames is None:
        raise ValueError("No input rows found.")
    return rows, fieldnames


def assign_groups_to_folds(
    rows: list[dict[str, str]], group_column: str, n_splits: int, seed: int
) -> dict[str, int]:
    if group_column not in rows[0]:
        raise ValueError(f"Missing group column: {group_column}")
    sizes: dict[str, int] = defaultdict(int)
    for row in rows:
        sizes[str(row[group_column])] += 1

    # Largest groups first; a deterministic seed only shuffles equal-size ties.
    import random

    rng = random.Random(seed)
    groups = list(sizes.items())
    rng.shuffle(groups)
    groups.sort(key=lambda item: item[1], reverse=True)

    fold_rows = [0] * n_splits
    assignment: dict[str, int] = {}
    for group, size in groups:
        target = min(range(n_splits), key=lambda fold: fold_rows[fold])
        assignment[group] = target
        fold_rows[target] += size
    return assignment


def group_centroids(
    rows: list[dict[str, str]], group_column: str, line_col: str, sample_col: str
) -> dict[str, tuple[float, float]]:
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # sum_sample, sum_line, count
    for row in rows:
        try:
            sample = float(row[sample_col])
            line = float(row[line_col])
        except (KeyError, ValueError):
            continue
        key = str(row[group_column])
        acc[key][0] += sample
        acc[key][1] += line
        acc[key][2] += 1.0
    return {k: (v[0] / v[2], v[1] / v[2]) for k, v in acc.items() if v[2] > 0}


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    base = Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/splits_route_buffer50m")
    paths = (
        [Path(p) for p in args.input_csv]
        if args.input_csv
        else [base / "train.csv", base / "val.csv"]
    )
    rows, fieldnames = load_rows(paths)
    gc = args.group_column
    assignment = assign_groups_to_folds(rows, gc, args.n_splits, args.seed)

    buffer_px = args.buffer_m / args.orbital_mpp if args.buffer_m > 0 else 0.0
    centroids = group_centroids(rows, gc, args.line_col, args.sample_col) if buffer_px > 0 else {}

    for fold in range(args.n_splits):
        val_groups = {g for g, f in assignment.items() if f == fold}
        excluded: set[str] = set()
        if buffer_px > 0:
            val_cents = [centroids[g] for g in val_groups if g in centroids]
            for group, f in assignment.items():
                if f == fold or group not in centroids:
                    continue
                cs, cl = centroids[group]
                if any(((cs - vs) ** 2 + (cl - vl) ** 2) ** 0.5 < buffer_px for vs, vl in val_cents):
                    excluded.add(group)

        val_rows = [r for r in rows if str(r[gc]) in val_groups]
        train_rows = [r for r in rows if str(r[gc]) not in val_groups and str(r[gc]) not in excluded]
        write_csv(args.output_dir / f"fold_{fold}" / "train.csv", fieldnames, train_rows)
        write_csv(args.output_dir / f"fold_{fold}" / "val.csv", fieldnames, val_rows)
        print(
            f"fold_{fold}: train={len(train_rows)} val={len(val_rows)} "
            f"val_{gc}_groups={len(val_groups)} buffer_excluded_groups={len(excluded)}"
        )
    print(f"Saved {args.n_splits} folds to {args.output_dir} (group={gc}, buffer={args.buffer_m:g}m)")


if __name__ == "__main__":
    main()
