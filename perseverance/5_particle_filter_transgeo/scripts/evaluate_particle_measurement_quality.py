from __future__ import annotations
# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in sorted(_PERS.glob('*/src')) + sorted(_PERS.glob('*/scripts')):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---


import argparse
import csv
import math
import random
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


from evaluate_local_map_localization_best import (
    center_distance_m,
    compute_candidate_embeddings,
    compute_ground_embedding,
    get_map_center,
    load_ground_tensor,
    load_mixed_model,
    offset_values,
    parse_float_list,
    rank_candidates,
    sample_prior_offset,
)
from evaluate_retrieval_best import (
    load_cache_manifest,
    load_ground_patch_manifest,
    mean,
    median,
    resolve_device,
    within_rate,
)
from generate_perseverance_hard_negatives import PdsRgbRaster
from PaperTransGeo.dataset import get_transgeo_transform
from Retrieval.dataset_best_retrieval import get_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether a local cross-view retrieval model is a useful "
            "particle-filter measurement model."
        )
    )
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument("--raster", type=str, default="perseverance/orbit_perseverance/m20_orbital_map.img")
    parser.add_argument(
        "--raster-label",
        type=str,
        default="perseverance/orbit_perseverance/m20_orbital_map.xml",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="perseverance/5_particle_filter_transgeo/mapping/results/particle_filter/particle_measurement_quality.csv",
    )
    parser.add_argument("--cache-manifest", type=str, default=None)
    parser.add_argument("--ground-patch-manifest", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ground-mode", choices=["single", "multipatch"], default="single")
    parser.add_argument("--num-ground-patches", type=int, default=5)
    parser.add_argument("--ground-patch-top", type=float, default=0.10)
    parser.add_argument("--ground-patch-bottom", type=float, default=0.95)
    parser.add_argument("--ground-patch-aspect-ratio", type=float, default=1.6)
    parser.add_argument("--patch-aggregation", choices=["mean", "max_similarity"], default="mean")
    parser.add_argument(
        "--backbone",
        choices=["mobilenet_v2", "resnet18", "transgeo_deit_small_distilled"],
        default=None,
    )
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--search-windows-m", type=str, default="100,250")
    parser.add_argument("--prior-error-m", type=float, default=0.0)
    parser.add_argument("--prior-samples", type=int, default=1)
    parser.add_argument("--candidate-step-m", type=float, default=25.0)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--positive-radius-m", type=float, default=10.0)
    parser.add_argument("--negative-radius-m", type=float, default=25.0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--distance-thresholds-m", type=str, default="5,10,25,50,100")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    if args.positive_radius_m < 0:
        raise ValueError("--positive-radius-m must be >= 0")
    if args.negative_radius_m <= args.positive_radius_m:
        raise ValueError("--negative-radius-m must be > --positive-radius-m")
    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.candidate_step_m <= 0:
        raise ValueError("--candidate-step-m must be > 0")
    if args.prior_samples < 1:
        raise ValueError("--prior-samples must be >= 1")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")
    if args.max_queries is not None and args.max_queries < 1:
        raise ValueError("--max-queries must be >= 1")

    args.search_windows_m = parse_float_list(args.search_windows_m)
    args.distance_thresholds_m = parse_float_list(args.distance_thresholds_m)
    return args


def entropy_from_probabilities(probabilities: torch.Tensor) -> float:
    safe = probabilities.clamp_min(1e-12)
    return float(-(safe * safe.log()).sum().item())


def effective_sample_size(probabilities: torch.Tensor) -> float:
    return float(1.0 / probabilities.square().sum().item())


def normalized_entropy(probabilities: torch.Tensor) -> float:
    if probabilities.numel() <= 1:
        return 0.0
    return entropy_from_probabilities(probabilities) / math.log(probabilities.numel())


def spearman_distance_correlation(
    visual_distances: torch.Tensor,
    spatial_errors_m: torch.Tensor,
) -> float:
    frame = pd.DataFrame(
        {
            "visual_distance": visual_distances.numpy(),
            "spatial_error_m": spatial_errors_m.numpy(),
        }
    )
    value = frame["visual_distance"].rank().corr(frame["spatial_error_m"].rank())
    return float(value) if pd.notna(value) else float("nan")


def format_float(value: float) -> str:
    return f"{value:.6f}"


def summarize(rows: list[dict[str, object]], thresholds: list[float]) -> None:
    by_window: dict[float, list[dict[str, object]]] = {}
    for row in rows:
        by_window.setdefault(float(row["search_window_m"]), []).append(row)

    for window_m in sorted(by_window):
        window_rows = by_window[window_m]
        top1_errors = [float(row["top1_error_m"]) for row in window_rows]
        top5_errors = [float(row["top5_min_error_m"]) for row in window_rows]
        expected_errors = [float(row["expected_error_m"]) for row in window_rows]
        positive_mass = [float(row["positive_mass"]) for row in window_rows]
        uniform_positive_mass = [float(row["uniform_positive_mass"]) for row in window_rows]
        positive_margin = [float(row["positive_negative_margin"]) for row in window_rows]
        uniform_expected_errors = [float(row["uniform_expected_error_m"]) for row in window_rows]
        ess = [float(row["likelihood_ess"]) for row in window_rows]
        entropy = [float(row["normalized_entropy"]) for row in window_rows]
        spearman = [
            float(row["spearman_visual_vs_spatial"])
            for row in window_rows
            if math.isfinite(float(row["spearman_visual_vs_spatial"]))
        ]

        print("")
        print(f"Local window: {window_m:g} m")
        print(f"Evaluations: {len(window_rows)}")
        print(f"Candidates/query: {window_rows[0]['candidate_count']}")
        print(f"Top-1 mean error (m): {mean(top1_errors):.2f}")
        print(f"Top-5 min mean error (m): {mean(top5_errors):.2f}")
        print(f"Expected error under visual likelihood (m): {mean(expected_errors):.2f}")
        print(f"Expected error under uniform likelihood (m): {mean(uniform_expected_errors):.2f}")
        print(f"Positive likelihood mass mean: {mean(positive_mass):.4f}")
        print(f"Uniform positive mass mean: {mean(uniform_positive_mass):.4f}")
        print(f"Positive-vs-negative visual margin mean: {mean(positive_margin):.4f}")
        print(f"Likelihood ESS mean: {mean(ess):.2f}")
        print(f"Normalized entropy mean: {mean(entropy):.4f}")
        if spearman:
            print(f"Spearman visual-vs-spatial mean: {mean(spearman):.4f}")
        for threshold in thresholds:
            print(
                f"Top-1 within {threshold:g} m: "
                f"{within_rate(top1_errors, threshold):.4f}"
            )
            print(
                f"Top-5 within {threshold:g} m: "
                f"{within_rate(top5_errors, threshold):.4f}"
            )


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Local windows: {', '.join(str(value) for value in args.search_windows_m)} m")
    print(f"Candidate step: {args.candidate_step_m:g} m")
    print(f"Positive/negative radii: {args.positive_radius_m:g}/{args.negative_radius_m:g} m")
    print(f"Likelihood temperature: {args.temperature:g}")

    cache_paths = load_cache_manifest(args.cache_manifest)
    ground_patch_paths = load_ground_patch_manifest(
        ground_patch_manifest=args.ground_patch_manifest,
        num_patches=args.num_ground_patches,
        top_ratio=args.ground_patch_top,
        bottom_ratio=args.ground_patch_bottom,
        patch_aspect_ratio=args.ground_patch_aspect_ratio,
    )
    model = load_mixed_model(args.checkpoint, device, args.patch_aggregation, args.backbone)
    print(f"Backbone: {model.backbone}")
    if getattr(model, "_localization_model_family", "retrieval") == "paper_transgeo":
        image_size = int(getattr(model, "_localization_image_size", 256))
        ground_transform = get_transgeo_transform(
            image_size=image_size,
            is_train=False,
            augmentation_preset="basic",
            modality="ground",
        )
        overhead_transform = get_transgeo_transform(
            image_size=image_size,
            is_train=False,
            augmentation_preset="basic",
            modality="aerial",
        )
        print(f"Transform: PaperTransGeo {image_size}x{image_size}")
    else:
        ground_transform, overhead_transform = get_transform(is_train=False)
        print("Transform: Retrieval 224x224")

    frame = pd.read_csv(args.csv)
    if args.max_queries is not None:
        frame = frame.head(args.max_queries)
    rows = frame.to_dict("records")
    raster = PdsRgbRaster(Path(args.raster), Path(args.raster_label))
    rng = random.Random(args.seed)

    results: list[dict[str, object]] = []
    skipped_no_center = 0
    skipped_outside = 0
    skipped_without_positive = 0
    skipped_without_negative = 0

    for query_index, row in enumerate(tqdm(rows, desc="Measurement quality")):
        map_center = get_map_center(row)
        if map_center is None:
            skipped_no_center += 1
            continue
        true_line, true_sample = map_center
        ground_tensor = load_ground_tensor(
            row=row,
            root_dir=args.root_dir,
            cache_paths=cache_paths,
            ground_patch_paths=ground_patch_paths,
            transform=ground_transform,
            args=args,
        )
        query_embedding = compute_ground_embedding(
            model=model,
            ground_tensor=ground_tensor,
            device=device,
            patch_aggregation=args.patch_aggregation,
        )

        for window_m in args.search_windows_m:
            offsets_m = offset_values(window_m, args.candidate_step_m)
            for prior_sample_index in range(args.prior_samples):
                line_offset_m, sample_offset_m = sample_prior_offset(rng, args.prior_error_m)
                prior_line = true_line + line_offset_m / args.map_resolution_meters_per_pixel
                prior_sample = true_sample + sample_offset_m / args.map_resolution_meters_per_pixel

                candidate_rows: list[dict[str, float]] = []
                candidate_tensors: list[torch.Tensor] = []
                for candidate_line_offset_m in offsets_m:
                    for candidate_sample_offset_m in offsets_m:
                        candidate_line = prior_line + (
                            candidate_line_offset_m / args.map_resolution_meters_per_pixel
                        )
                        candidate_sample = prior_sample + (
                            candidate_sample_offset_m / args.map_resolution_meters_per_pixel
                        )
                        try:
                            crop = raster.read_crop(
                                center_sample=candidate_sample,
                                center_line=candidate_line,
                                crop_size=args.crop_size,
                            )
                        except ValueError:
                            skipped_outside += 1
                            continue
                        candidate_rows.append(
                            {
                                "center_line": candidate_line,
                                "center_sample": candidate_sample,
                            }
                        )
                        candidate_tensors.append(
                            overhead_transform(Image.fromarray(crop, mode="RGB"))
                        )
                if not candidate_rows:
                    continue

                candidate_embeddings = compute_candidate_embeddings(
                    model=model,
                    candidate_tensors=candidate_tensors,
                    device=device,
                    batch_size=args.batch_size,
                )
                visual_distances = rank_candidates(query_embedding, candidate_embeddings)
                spatial_errors = torch.tensor(
                    [
                        center_distance_m(
                            reference_line=true_line,
                            reference_sample=true_sample,
                            candidate_line=candidate["center_line"],
                            candidate_sample=candidate["center_sample"],
                            meters_per_pixel=args.map_resolution_meters_per_pixel,
                        )
                        for candidate in candidate_rows
                    ],
                    dtype=torch.float32,
                )
                positive_mask = spatial_errors <= args.positive_radius_m
                negative_mask = spatial_errors >= args.negative_radius_m
                if not positive_mask.any():
                    skipped_without_positive += 1
                    continue
                if not negative_mask.any():
                    skipped_without_negative += 1
                    continue

                sorted_indices = torch.argsort(visual_distances)
                top1_index = int(sorted_indices[0].item())
                top5_indices = sorted_indices[: min(5, len(candidate_rows))]
                top10_indices = sorted_indices[: min(10, len(candidate_rows))]
                probabilities = torch.softmax(-visual_distances / args.temperature, dim=0)
                best_positive_distance = float(visual_distances[positive_mask].min().item())
                best_negative_distance = float(visual_distances[negative_mask].min().item())
                positive_negative_margin = best_negative_distance - best_positive_distance

                results.append(
                    {
                        "query_index": query_index,
                        "image_relpath": row.get("image_relpath", ""),
                        "crop_id": row.get("crop_id", ""),
                        "search_window_m": format_float(window_m),
                        "prior_sample_index": prior_sample_index,
                        "prior_line_offset_m": format_float(line_offset_m),
                        "prior_sample_offset_m": format_float(sample_offset_m),
                        "candidate_count": len(candidate_rows),
                        "positive_candidate_count": int(positive_mask.sum().item()),
                        "negative_candidate_count": int(negative_mask.sum().item()),
                        "top1_error_m": format_float(float(spatial_errors[top1_index].item())),
                        "top5_min_error_m": format_float(
                            float(spatial_errors[top5_indices].min().item())
                        ),
                        "top10_min_error_m": format_float(
                            float(spatial_errors[top10_indices].min().item())
                        ),
                        "positive_top1": int(bool(positive_mask[top1_index].item())),
                        "positive_top5": int(bool(positive_mask[top5_indices].any().item())),
                        "positive_top10": int(bool(positive_mask[top10_indices].any().item())),
                        "best_positive_visual_distance": format_float(best_positive_distance),
                        "best_negative_visual_distance": format_float(best_negative_distance),
                        "positive_negative_margin": format_float(positive_negative_margin),
                        "positive_mass": format_float(float(probabilities[positive_mask].sum().item())),
                        "uniform_positive_mass": format_float(
                            float(positive_mask.float().mean().item())
                        ),
                        "expected_error_m": format_float(
                            float((probabilities * spatial_errors).sum().item())
                        ),
                        "uniform_expected_error_m": format_float(
                            float(spatial_errors.mean().item())
                        ),
                        "likelihood_ess": format_float(effective_sample_size(probabilities)),
                        "normalized_entropy": format_float(normalized_entropy(probabilities)),
                        "spearman_visual_vs_spatial": format_float(
                            spearman_distance_correlation(visual_distances, spatial_errors)
                        ),
                    }
                )

    if not results:
        raise ValueError("No measurement-quality rows were produced.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("")
    print(f"Queries read: {len(rows)}")
    print(f"Evaluations saved: {len(results)}")
    print(f"Skipped without map center: {skipped_no_center}")
    print(f"Skipped outside-raster candidates: {skipped_outside}")
    print(f"Skipped without positive candidates: {skipped_without_positive}")
    print(f"Skipped without negative candidates: {skipped_without_negative}")
    summarize(results, args.distance_thresholds_m)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
