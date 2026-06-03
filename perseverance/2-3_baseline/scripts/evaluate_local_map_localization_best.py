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

import sys
from PaperTransGeo.model import TransGeoDualEncoder, is_paper_transgeo_checkpoint
from PaperTransGeo.dataset import get_transgeo_transform
from evaluate_retrieval_best import (
    get_float,
    load_cache_manifest,
    load_ground_patch_manifest,
    load_model,
    mean,
    median,
    resolve_device,
    resolve_image_path,
    resolve_path,
    within_rate,
)
from generate_perseverance_hard_negatives import PdsRgbRaster
from Retrieval.dataset_best_retrieval import extract_ground_patches, get_transform


def parse_float_list(value: str) -> list[float]:
    values = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError("Expected at least one comma-separated value.")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate local rover localization by searching only around a coarse "
            "prior on the orbital map."
        )
    )
    parser.add_argument("--csv", type=str, default="perseverance/1_dataset/mapping/perseverance_splits/test.csv")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="log/perseverance_retrieval_triplet_dual_resnet18_multipatch5_e25/best.pt",
    )
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument(
        "--raster",
        type=str,
        default="perseverance/orbit_perseverance/m20_orbital_map.img",
        help="Full orbital IMG raster used to extract local candidate crops.",
    )
    parser.add_argument(
        "--raster-label",
        type=str,
        default="perseverance/orbit_perseverance/m20_orbital_map.xml",
        help="PDS XML label for the full orbital raster.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="perseverance/2-3_baseline/mapping/results/local_map_localization_test_results.csv",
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
        choices=["mobilenet_v2", "resnet18", "transgeo_deit_small_distilled"],
        default=None,
    )
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument(
        "--search-windows-m",
        type=str,
        default="25,30,40",
        help="Comma-separated side lengths of the local square search windows.",
    )
    parser.add_argument(
        "--prior-error-m",
        type=float,
        default=None,
        help=(
            "Maximum synthetic prior offset along each map axis. If omitted, "
            "each window uses half of its side length, so the true point remains "
            "inside the searched area."
        ),
    )
    parser.add_argument(
        "--prior-samples",
        type=int,
        default=1,
        help="Number of random local priors sampled for each query/window.",
    )
    parser.add_argument(
        "--candidate-step-m",
        type=float,
        default=5.0,
        help="Spacing between candidate crop centers inside each local window.",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=2048,
        help="Orbital crop size in raster pixels. Keep this equal to training crop size.",
    )
    parser.add_argument(
        "--distance-thresholds-m",
        type=str,
        default="5,10,25,50,100,250",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional smoke-test limit on the number of rover images.",
    )
    parser.add_argument("--seed", type=int, default=13)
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
    if args.prior_samples < 1:
        raise ValueError("--prior-samples must be >= 1")
    if args.candidate_step_m <= 0:
        raise ValueError("--candidate-step-m must be > 0")
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")
    if args.max_queries is not None and args.max_queries < 1:
        raise ValueError("--max-queries must be >= 1")

    args.search_windows_m = parse_float_list(args.search_windows_m)
    if any(window <= 0 for window in args.search_windows_m):
        raise ValueError("--search-windows-m values must be > 0")
    args.distance_thresholds_m = parse_float_list(args.distance_thresholds_m)
    if any(threshold <= 0 for threshold in args.distance_thresholds_m):
        raise ValueError("--distance-thresholds-m values must be > 0")
    return args


def get_map_center(row: dict[str, object]) -> tuple[float, float] | None:
    line = get_float(row, "center_map_pixel_line")
    sample = get_float(row, "center_map_pixel_sample")
    if line is None or sample is None:
        return None
    return line, sample


def offset_values(window_m: float, step_m: float) -> list[float]:
    half_window = window_m / 2.0
    values = []
    current = -half_window
    while current <= half_window + 1e-9:
        values.append(current)
        current += step_m
    values.extend([-half_window, 0.0, half_window])
    rounded = sorted({round(value, 6) for value in values})
    return [float(value) for value in rounded]


def center_distance_m(
    reference_line: float,
    reference_sample: float,
    candidate_line: float,
    candidate_sample: float,
    meters_per_pixel: float,
) -> float:
    distance_px = math.hypot(
        candidate_sample - reference_sample,
        candidate_line - reference_line,
    )
    return distance_px * meters_per_pixel


def format_optional_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.6f}"


def load_ground_tensor(
    row: dict[str, object],
    root_dir: str,
    cache_paths: dict[str, str],
    ground_patch_paths: dict[str, list[str]],
    transform,
    args: argparse.Namespace,
) -> torch.Tensor:
    relpath = row["image_relpath"]
    cached_patch_paths = ground_patch_paths.get(relpath)

    if args.ground_mode == "multipatch" and cached_patch_paths:
        patch_tensors = []
        for patch_path in cached_patch_paths:
            with Image.open(resolve_path(patch_path, root_dir)) as patch_img:
                patch_tensors.append(transform(patch_img.convert("RGB")))
        return torch.stack(patch_tensors, dim=0)

    use_cache = args.ground_mode != "multipatch"
    image_path = resolve_image_path(relpath, root_dir, cache_paths, use_cache=use_cache)
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if args.ground_mode == "multipatch":
            patches = extract_ground_patches(
                image=img,
                num_patches=args.num_ground_patches,
                top_ratio=args.ground_patch_top,
                bottom_ratio=args.ground_patch_bottom,
                patch_aspect_ratio=args.ground_patch_aspect_ratio,
            )
            return torch.stack([transform(patch) for patch in patches], dim=0)
        return transform(img)


@torch.no_grad()
def compute_ground_embedding(
    model,
    ground_tensor: torch.Tensor,
    device: torch.device,
    patch_aggregation: str,
) -> torch.Tensor:
    batch = ground_tensor.unsqueeze(0).to(device)
    if ground_tensor.dim() == 4 and patch_aggregation == "max_similarity":
        return model.forward_ground_patches(batch)
    return model.forward_ground(batch)


@torch.no_grad()
def compute_candidate_embeddings(
    model,
    candidate_tensors: list[torch.Tensor],
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    embeddings = []
    for start in range(0, len(candidate_tensors), batch_size):
        batch = torch.stack(candidate_tensors[start : start + batch_size]).to(device)
        if hasattr(model, "forward_aerial"):
            embeddings.append(model.forward_aerial(batch).cpu())
        else:
            embeddings.append(model.forward_once(batch).cpu())
    return torch.cat(embeddings, dim=0)


def rank_candidates(
    query_embedding: torch.Tensor,
    candidate_embeddings: torch.Tensor,
) -> torch.Tensor:
    candidate_embeddings = candidate_embeddings.to(query_embedding.device)
    if query_embedding.dim() == 3:
        distances = torch.cdist(
            query_embedding.squeeze(0),
            candidate_embeddings,
        ).min(dim=0).values
    else:
        distances = torch.cdist(query_embedding, candidate_embeddings)[0]
    return distances.cpu()


def sample_prior_offset(
    rng: random.Random,
    prior_error_m: float,
) -> tuple[float, float]:
    if prior_error_m <= 0:
        return 0.0, 0.0
    line_offset_m = rng.uniform(-prior_error_m, prior_error_m)
    sample_offset_m = rng.uniform(-prior_error_m, prior_error_m)
    return line_offset_m, sample_offset_m


def summarize(rows: list[dict[str, object]], thresholds: list[float]) -> None:
    by_window: dict[float, list[dict[str, object]]] = {}
    for row in rows:
        by_window.setdefault(float(row["search_window_m"]), []).append(row)

    for window_m in sorted(by_window):
        window_rows = by_window[window_m]
        top1_errors = [float(row["top1_error_m"]) for row in window_rows]
        top5_errors = [float(row["top5_min_error_m"]) for row in window_rows]
        top10_errors = [float(row["top10_min_error_m"]) for row in window_rows]
        nearest_errors = [float(row["nearest_candidate_error_m"]) for row in window_rows]

        print("")
        print(f"Local window: {window_m:g} m")
        print(f"Evaluations: {len(window_rows)}")
        print(f"Candidates/query: {window_rows[0]['candidate_count']}")
        print(f"Top-1 mean error (m): {mean(top1_errors):.2f}")
        print(f"Top-1 median error (m): {median(top1_errors):.2f}")
        print(f"Top-5 min mean error (m): {mean(top5_errors):.2f}")
        print(f"Top-10 min mean error (m): {mean(top10_errors):.2f}")
        print(f"Nearest candidate mean error (m): {mean(nearest_errors):.2f}")
        print(f"Nearest candidate median error (m): {median(nearest_errors):.2f}")
        for threshold in thresholds:
            print(
                f"Top-1 within {threshold:g} m: "
                f"{within_rate(top1_errors, threshold):.4f}"
            )
            print(
                f"Top-5 within {threshold:g} m: "
                f"{within_rate(top5_errors, threshold):.4f}"
            )
            print(
                f"Top-10 within {threshold:g} m: "
                f"{within_rate(top10_errors, threshold):.4f}"
            )



def load_mixed_model(checkpoint_path, device, patch_aggregation, backbone):
    import torch
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_backbone = str(checkpoint.get("args", {}).get("backbone", ""))
    if is_paper_transgeo_checkpoint(checkpoint):
        ckpt_args = checkpoint["args"]
        model = TransGeoDualEncoder(
            backbone=checkpoint_backbone,
            image_size=int(ckpt_args.get("image_size", 256)),
            patch_size=int(ckpt_args.get("patch_size", 16)),
            transformer_dim=int(ckpt_args.get("transformer_dim", 384)),
            num_layers=int(ckpt_args.get("num_layers", 12)),
            num_heads=int(ckpt_args.get("num_heads", 6)),
            embedding_dim=int(ckpt_args.get("embedding_dim", 32)),
            dropout=float(ckpt_args.get("dropout", 0.0)),
            pooling=str(ckpt_args.get("pooling", "mean")),
            pretrained_transgeo=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.backbone = checkpoint_backbone
        model._localization_model_family = "paper_transgeo"
        model._localization_image_size = int(ckpt_args.get("image_size", 256))
        model.to(device)
        model.eval()
        return model
    else:
        model = load_model(checkpoint_path, device, patch_aggregation, backbone)
        model._localization_model_family = "retrieval"
        model._localization_image_size = 224
        return model

def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Ground mode: {args.ground_mode}")
    print(f"Patch aggregation: {args.patch_aggregation}")
    print(f"Local windows: {', '.join(str(w) for w in args.search_windows_m)} m")
    print(f"Candidate step: {args.candidate_step_m:g} m")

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

    df = pd.read_csv(args.csv)
    if args.max_queries is not None:
        df = df.head(args.max_queries)
    rows = df.to_dict("records")

    raster = PdsRgbRaster(Path(args.raster), Path(args.raster_label))
    rng = random.Random(args.seed)

    results = []
    skipped_no_center = 0
    skipped_outside = 0

    for query_index, row in enumerate(tqdm(rows, desc="Local localization")):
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
            prior_error_m = (
                window_m / 2.0 if args.prior_error_m is None else args.prior_error_m
            )
            offsets_m = offset_values(window_m, args.candidate_step_m)

            for prior_sample_index in range(args.prior_samples):
                line_offset_m, sample_offset_m = sample_prior_offset(
                    rng=rng,
                    prior_error_m=prior_error_m,
                )
                prior_line = true_line + (
                    line_offset_m / args.map_resolution_meters_per_pixel
                )
                prior_sample = true_sample + (
                    sample_offset_m / args.map_resolution_meters_per_pixel
                )

                candidate_rows = []
                candidate_tensors = []
                for candidate_line_offset_m in offsets_m:
                    for candidate_sample_offset_m in offsets_m:
                        candidate_line = prior_line + (
                            candidate_line_offset_m
                            / args.map_resolution_meters_per_pixel
                        )
                        candidate_sample = prior_sample + (
                            candidate_sample_offset_m
                            / args.map_resolution_meters_per_pixel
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
                distances = rank_candidates(query_embedding, candidate_embeddings)
                sorted_indices = torch.argsort(distances)
                top1_index = sorted_indices[0].item()
                top5_indices = sorted_indices[: min(5, len(candidate_rows))].tolist()
                top10_indices = sorted_indices[: min(10, len(candidate_rows))].tolist()

                errors = [
                    center_distance_m(
                        reference_line=true_line,
                        reference_sample=true_sample,
                        candidate_line=candidate["center_line"],
                        candidate_sample=candidate["center_sample"],
                        meters_per_pixel=args.map_resolution_meters_per_pixel,
                    )
                    for candidate in candidate_rows
                ]
                top1_error = errors[top1_index]
                top5_min_error = min(errors[index] for index in top5_indices)
                top10_min_error = min(errors[index] for index in top10_indices)
                nearest_candidate_error = min(errors)

                top1_candidate = candidate_rows[top1_index]
                results.append(
                    {
                        "query_index": query_index,
                        "image_relpath": row.get("image_relpath", ""),
                        "crop_id": row.get("crop_id", ""),
                        "search_window_m": f"{window_m:.6f}",
                        "prior_sample_index": prior_sample_index,
                        "prior_error_m": f"{prior_error_m:.6f}",
                        "prior_line_offset_m": f"{line_offset_m:.6f}",
                        "prior_sample_offset_m": f"{sample_offset_m:.6f}",
                        "candidate_count": len(candidate_rows),
                        "true_center_line": f"{true_line:.6f}",
                        "true_center_sample": f"{true_sample:.6f}",
                        "top1_center_line": f"{top1_candidate['center_line']:.6f}",
                        "top1_center_sample": f"{top1_candidate['center_sample']:.6f}",
                        "top1_distance": f"{distances[top1_index].item():.6f}",
                        "top1_error_m": f"{top1_error:.6f}",
                        "top5_min_error_m": f"{top5_min_error:.6f}",
                        "top10_min_error_m": f"{top10_min_error:.6f}",
                        "nearest_candidate_error_m": f"{nearest_candidate_error:.6f}",
                    }
                )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_index",
        "image_relpath",
        "crop_id",
        "search_window_m",
        "prior_sample_index",
        "prior_error_m",
        "prior_line_offset_m",
        "prior_sample_offset_m",
        "candidate_count",
        "true_center_line",
        "true_center_sample",
        "top1_center_line",
        "top1_center_sample",
        "top1_distance",
        "top1_error_m",
        "top5_min_error_m",
        "top10_min_error_m",
        "nearest_candidate_error_m",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("")
    print(f"Queries read: {len(rows)}")
    print(f"Evaluations saved: {len(results)}")
    print(f"Skipped without map center: {skipped_no_center}")
    print(f"Skipped outside-raster candidates: {skipped_outside}")
    if results:
        summarize(results, args.distance_thresholds_m)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
