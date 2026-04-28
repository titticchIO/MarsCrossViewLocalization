from __future__ import annotations

# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in (*_PERS.glob("*/src"), *_PERS.glob("*/scripts")):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---

import argparse
import csv
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from evaluate_retrieval_best import (
    compute_embeddings,
    get_float,
    load_cache_manifest,
    load_ground_patch_manifest,
    load_model,
    map_center_distance_m,
    mean,
    median,
    resolve_device,
    within_rate,
)
from Retrieval.dataset_best_retrieval import get_transform


def parse_thresholds(value: str) -> list[float]:
    thresholds = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        threshold = float(item)
        if threshold <= 0:
            raise ValueError("distance thresholds must be > 0")
        thresholds.append(threshold)
    if not thresholds:
        raise ValueError("At least one distance threshold is required.")
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate rover localization by retrieving over a regular orbital "
            "map grid instead of only rover-position crops."
        )
    )
    parser.add_argument(
        "--csv", type=str, default="perseverance/1_dataset/mapping/perseverance_splits/val.csv"
    )
    parser.add_argument(
        "--grid-manifest",
        type=str,
        default="perseverance/1_dataset/mapping/manifests/perseverance_orbital_grid_2048_stride512_manifest.csv",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="log/perseverance_retrieval_triplet_dual_resnet18_multipatch5_e25/best.pt",
    )
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument(
        "--output", type=str, default="perseverance/2-3_baseline/mapping/results/map_localization_val_results.csv"
    )
    parser.add_argument("--cache-manifest", type=str, default=None)
    parser.add_argument("--ground-patch-manifest", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--ground-mode",
        choices=["single", "multipatch"],
        default="single",
    )
    parser.add_argument("--num-ground-patches", type=int, default=5)
    parser.add_argument("--ground-patch-top", type=float, default=0.10)
    parser.add_argument("--ground-patch-bottom", type=float, default=0.95)
    parser.add_argument("--ground-patch-aspect-ratio", type=float, default=1.6)
    parser.add_argument(
        "--patch-aggregation",
        choices=["mean", "max_similarity"],
        default="mean",
    )
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v2", "resnet18"],
        default=None,
    )
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument(
        "--distance-thresholds-m", type=str, default="50,100,250,500,1000"
    )
    parser.add_argument(
        "--temporal-window-size",
        type=int,
        default=1,
        help="Average localization scores over neighboring CSV rows before ranking.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    args = parser.parse_args()

    if args.num_ground_patches < 1:
        raise ValueError("--num-ground-patches must be >= 1")
    if not 0.0 <= args.ground_patch_top < args.ground_patch_bottom <= 1.0:
        raise ValueError(
            "--ground-patch-top and --ground-patch-bottom must satisfy "
            "0 <= top < bottom <= 1"
        )
    if args.ground_patch_aspect_ratio <= 0:
        raise ValueError("--ground-patch-aspect-ratio must be > 0")
    if args.map_resolution_meters_per_pixel <= 0:
        raise ValueError("--map-resolution-meters-per-pixel must be > 0")
    if args.temporal_window_size < 1:
        raise ValueError("--temporal-window-size must be >= 1")
    args.distance_thresholds_m = parse_thresholds(args.distance_thresholds_m)
    return args


def temporal_smooth_distances(distance_rows: list[torch.Tensor], window_size: int):
    if window_size <= 1:
        return distance_rows

    half_window = window_size // 2
    smoothed_rows = []
    for row_index in range(len(distance_rows)):
        start = max(0, row_index - half_window)
        end = min(len(distance_rows), row_index + half_window + 1)
        window_scores = torch.stack(
            [-distance_rows[index] for index in range(start, end)]
        )
        smoothed_rows.append(-window_scores.mean(dim=0))
    return smoothed_rows


def minimum_candidate_error(
    query_row: dict[str, object],
    candidate_rows: list[dict[str, object]],
    candidate_indices: list[int],
    meters_per_pixel: float,
) -> float | None:
    distances = [
        map_center_distance_m(query_row, candidate_rows[index], meters_per_pixel)
        for index in candidate_indices
    ]
    distances = [distance for distance in distances if distance is not None]
    if not distances:
        return None
    return min(distances)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Ground mode: {args.ground_mode}")
    print(f"Patch aggregation: {args.patch_aggregation}")
    print(f"Temporal window size: {args.temporal_window_size}")

    cache_paths = load_cache_manifest(args.cache_manifest)
    ground_patch_paths = load_ground_patch_manifest(
        ground_patch_manifest=args.ground_patch_manifest,
        num_patches=args.num_ground_patches,
        top_ratio=args.ground_patch_top,
        bottom_ratio=args.ground_patch_bottom,
        patch_aspect_ratio=args.ground_patch_aspect_ratio,
    )
    model = load_model(args.checkpoint, device, args.patch_aggregation, args.backbone)
    print(f"Backbone: {model.backbone}")
    ground_transform, overhead_transform = get_transform(is_train=False)

    query_df = pd.read_csv(args.csv)
    grid_df = pd.read_csv(args.grid_manifest)
    query_rows = query_df.to_dict("records")
    grid_rows = grid_df.to_dict("records")

    if "cache_relpath" not in grid_df.columns:
        raise ValueError("Grid manifest must contain a cache_relpath column.")
    if "grid_crop_id" not in grid_df.columns:
        raise ValueError("Grid manifest must contain a grid_crop_id column.")

    grid_embeddings = compute_embeddings(
        model=model,
        rows=grid_rows,
        path_column="cache_relpath",
        root_dir=args.root_dir,
        cache_paths={},
        transform=overhead_transform,
        device=device,
        batch_size=args.batch_size,
    )
    query_embeddings = compute_embeddings(
        model=model,
        rows=query_rows,
        path_column="image_relpath",
        root_dir=args.root_dir,
        cache_paths=cache_paths,
        transform=ground_transform,
        device=device,
        batch_size=args.batch_size,
        ground_mode=args.ground_mode,
        num_ground_patches=args.num_ground_patches,
        ground_patch_top=args.ground_patch_top,
        ground_patch_bottom=args.ground_patch_bottom,
        ground_patch_aspect_ratio=args.ground_patch_aspect_ratio,
        ground_patch_paths=ground_patch_paths,
        patch_aggregation=args.patch_aggregation,
    )

    distance_rows = []
    for query_index in tqdm(range(len(query_rows)), desc="Map scores"):
        if query_embeddings.dim() == 3:
            query_embedding = query_embeddings[query_index]
            distances = torch.cdist(query_embedding, grid_embeddings).min(dim=0).values
        else:
            query_embedding = query_embeddings[query_index].unsqueeze(0)
            distances = torch.cdist(query_embedding, grid_embeddings)[0]
        distance_rows.append(distances)

    ranked_distance_rows = temporal_smooth_distances(
        distance_rows,
        args.temporal_window_size,
    )

    results = []
    top1_errors = []
    top5_min_errors = []
    top10_min_errors = []
    nearest_grid_errors = []

    for query_index, row in enumerate(tqdm(query_rows, desc="Map localization")):
        distances = ranked_distance_rows[query_index]
        sorted_indices = torch.argsort(distances)
        top1_index = sorted_indices[0].item()
        top5_indices = sorted_indices[:5].tolist()
        top10_indices = sorted_indices[:10].tolist()

        top1_error = map_center_distance_m(
            row,
            grid_rows[top1_index],
            args.map_resolution_meters_per_pixel,
        )
        top5_min_error = minimum_candidate_error(
            row,
            grid_rows,
            top5_indices,
            args.map_resolution_meters_per_pixel,
        )
        top10_min_error = minimum_candidate_error(
            row,
            grid_rows,
            top10_indices,
            args.map_resolution_meters_per_pixel,
        )

        all_grid_errors = [
            map_center_distance_m(row, candidate, args.map_resolution_meters_per_pixel)
            for candidate in grid_rows
        ]
        all_grid_errors = [error for error in all_grid_errors if error is not None]
        nearest_grid_error = min(all_grid_errors) if all_grid_errors else None

        if top1_error is not None:
            top1_errors.append(top1_error)
        if top5_min_error is not None:
            top5_min_errors.append(top5_min_error)
        if top10_min_error is not None:
            top10_min_errors.append(top10_min_error)
        if nearest_grid_error is not None:
            nearest_grid_errors.append(nearest_grid_error)

        results.append(
            {
                "image_relpath": row["image_relpath"],
                "true_crop_id": row.get("crop_id"),
                "top1_grid_crop_id": grid_rows[top1_index]["grid_crop_id"],
                "top1_distance": distances[top1_index].item(),
                "top1_error_m": top1_error,
                "top5_min_error_m": top5_min_error,
                "top10_min_error_m": top10_min_error,
                "nearest_grid_error_m": nearest_grid_error,
                "true_center_map_pixel_line": get_float(row, "center_map_pixel_line"),
                "true_center_map_pixel_sample": get_float(
                    row, "center_map_pixel_sample"
                ),
                "top1_center_map_pixel_line": get_float(
                    grid_rows[top1_index],
                    "center_map_pixel_line",
                ),
                "top1_center_map_pixel_sample": get_float(
                    grid_rows[top1_index],
                    "center_map_pixel_sample",
                ),
                "top5_grid_crop_ids": "|".join(
                    str(grid_rows[index]["grid_crop_id"]) for index in top5_indices
                ),
                "top10_grid_crop_ids": "|".join(
                    str(grid_rows[index]["grid_crop_id"]) for index in top10_indices
                ),
            }
        )

    print(f"Queries: {len(query_rows)}")
    print(f"Grid candidates: {len(grid_rows)}")
    print(f"Top-1 mean error (m): {mean(top1_errors):.2f}")
    print(f"Top-1 median error (m): {median(top1_errors):.2f}")
    print(f"Top-5 min mean error (m): {mean(top5_min_errors):.2f}")
    print(f"Top-10 min mean error (m): {mean(top10_min_errors):.2f}")
    print(f"Nearest grid mean error (m): {mean(nearest_grid_errors):.2f}")
    print(f"Nearest grid median error (m): {median(nearest_grid_errors):.2f}")
    for threshold in args.distance_thresholds_m:
        print(
            f"Top-1 within {threshold:g} m: {within_rate(top1_errors, threshold):.4f}"
        )
        print(
            f"Top-5 within {threshold:g} m: {within_rate(top5_min_errors, threshold):.4f}"
        )
        print(
            f"Top-10 within {threshold:g} m: {within_rate(top10_min_errors, threshold):.4f}"
        )
        print(
            f"Nearest grid within {threshold:g} m: "
            f"{within_rate(nearest_grid_errors, threshold):.4f}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
