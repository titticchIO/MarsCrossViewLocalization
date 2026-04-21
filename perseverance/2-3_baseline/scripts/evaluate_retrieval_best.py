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
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import sys


from Retrieval.dataset_best_retrieval import (
    extract_ground_patches,
    get_transform,
    load_ground_patch_manifest,
)
from Retrieval.model_best_retrieval import (
    CrossViewDualEncoderNetwork,
    CrossViewSiameseNetwork,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate image retrieval performance."
    )
    parser.add_argument(
        "--csv", type=str, default="perseverance/1_dataset/mapping/perseverance_splits/val.csv"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="log/perseverance_retrieval_triplet_dual_resnet18_multipatch5_e25/best.pt",
    )
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument(
        "--output", type=str, default="perseverance/2-3_baseline/mapping/results/retrieval_val_results.csv"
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
    parser.add_argument("--distance-thresholds-m", type=str, default="10,25,50,100,250")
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
    args.distance_thresholds_m = parse_distance_thresholds(args.distance_thresholds_m)
    return args


def parse_distance_thresholds(value):
    thresholds = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        threshold = float(item)
        if threshold <= 0:
            raise ValueError("--distance-thresholds-m values must be > 0")
        thresholds.append(threshold)
    if not thresholds:
        raise ValueError("--distance-thresholds-m must contain at least one value")
    return thresholds


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")
    return torch.device(device_arg)


def load_cache_manifest(cache_manifest):
    if cache_manifest is None:
        return {}
    cache_paths = {}
    with open(cache_manifest, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cache_paths[row["original_relpath"]] = row["cache_relpath"]
    return cache_paths


def resolve_image_path(rel_path, root_dir, cache_paths, use_cache=True):
    if use_cache and rel_path in cache_paths:
        return Path(cache_paths[rel_path])
    return Path(root_dir) / rel_path


def resolve_path(path, root_dir):
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(root_dir) / path


def load_model(checkpoint_path, device, patch_aggregation, backbone=None):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint_args = checkpoint.get("args", {})
    checkpoint_backbone = backbone or checkpoint_args.get("backbone", "mobilenet_v2")
    trainable_backbone_layers = checkpoint_args.get("trainable_backbone_layers", 4)
    encoder_sharing = checkpoint_args.get("encoder_sharing", "shared")

    state_dict = checkpoint["model_state_dict"]
    if any(key.startswith("ground_encoder.") for key in state_dict):
        encoder_sharing = "separate"

    model_class = (
        CrossViewSiameseNetwork
        if encoder_sharing == "shared"
        else CrossViewDualEncoderNetwork
    )
    model = model_class(
        patch_aggregation=patch_aggregation,
        backbone=checkpoint_backbone,
        trainable_backbone_layers=trainable_backbone_layers,
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def get_float(row, column):
    value = row.get(column)
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    return value


def get_map_center(row):
    line = get_float(row, "center_map_pixel_line")
    sample = get_float(row, "center_map_pixel_sample")
    if line is None or sample is None:
        return None
    return line, sample


def map_center_distance_px(reference_row, candidate_row):
    reference_center = get_map_center(reference_row)
    candidate_center = get_map_center(candidate_row)
    if reference_center is None or candidate_center is None:
        return None
    reference_line, reference_sample = reference_center
    candidate_line, candidate_sample = candidate_center
    return math.hypot(
        candidate_sample - reference_sample,
        candidate_line - reference_line,
    )


def map_center_distance_m(reference_row, candidate_row, meters_per_pixel):
    distance_px = map_center_distance_px(reference_row, candidate_row)
    if distance_px is None:
        return None
    return distance_px * meters_per_pixel


def mean(values):
    if not values:
        return None
    return sum(values) / len(values)


def median(values):
    if not values:
        return None
    sorted_values = sorted(values)
    middle = len(sorted_values) // 2
    if len(sorted_values) % 2 == 1:
        return sorted_values[middle]
    return (sorted_values[middle - 1] + sorted_values[middle]) / 2


def within_rate(values, threshold):
    if not values:
        return None
    return sum(value <= threshold for value in values) / len(values)


@torch.no_grad()
def compute_embeddings(
    model,
    rows,
    path_column,
    root_dir,
    cache_paths,
    transform,
    device,
    batch_size,
    ground_mode="single",
    num_ground_patches=5,
    ground_patch_top=0.10,
    ground_patch_bottom=0.95,
    ground_patch_aspect_ratio=1.6,
    ground_patch_paths=None,
    patch_aggregation="mean",
):
    embeddings = []
    batch_tensors = []
    is_ground_query = path_column == "image_relpath"
    ground_patch_paths = ground_patch_paths or {}

    for row in tqdm(rows, desc=f"Computing embeddings for {path_column}"):
        row_relpath = row[path_column]
        cached_patch_paths = ground_patch_paths.get(row_relpath)

        if is_ground_query and ground_mode == "multipatch" and cached_patch_paths:
            patch_tensors = []
            for patch_path in cached_patch_paths:
                with Image.open(resolve_path(patch_path, root_dir)) as patch_img:
                    patch_tensors.append(transform(patch_img.convert("RGB")))
            tensor = torch.stack(patch_tensors, dim=0)
        else:
            use_cache = not (is_ground_query and ground_mode == "multipatch")
            image_path = resolve_image_path(
                row_relpath,
                root_dir,
                cache_paths,
                use_cache=use_cache,
            )
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                if is_ground_query and ground_mode == "multipatch":
                    patches = extract_ground_patches(
                        image=img,
                        num_patches=num_ground_patches,
                        top_ratio=ground_patch_top,
                        bottom_ratio=ground_patch_bottom,
                        patch_aspect_ratio=ground_patch_aspect_ratio,
                    )
                    tensor = torch.stack([transform(patch) for patch in patches], dim=0)
                else:
                    tensor = transform(img)

        batch_tensors.append(tensor)
        if len(batch_tensors) == batch_size:
            batch = torch.stack(batch_tensors).to(device)
            if (
                is_ground_query
                and ground_mode == "multipatch"
                and patch_aggregation == "max_similarity"
            ):
                batch_embeddings = model.forward_ground_patches(batch)
            elif is_ground_query and ground_mode == "multipatch":
                batch_embeddings = model.forward_ground(batch)
            else:
                batch_embeddings = model.forward_once(batch)
            embeddings.append(batch_embeddings.cpu())
            batch_tensors = []

    if batch_tensors:
        batch = torch.stack(batch_tensors).to(device)
        if (
            is_ground_query
            and ground_mode == "multipatch"
            and patch_aggregation == "max_similarity"
        ):
            batch_embeddings = model.forward_ground_patches(batch)
        elif is_ground_query and ground_mode == "multipatch":
            batch_embeddings = model.forward_ground(batch)
        else:
            batch_embeddings = model.forward_once(batch)
        embeddings.append(batch_embeddings.cpu())

    return torch.cat(embeddings, dim=0)


def run_retrieval(args):
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Ground mode: {args.ground_mode}")
    print(f"Patch aggregation: {args.patch_aggregation}")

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

    df = pd.read_csv(args.csv)
    crop_df = df.drop_duplicates("crop_id").reset_index(drop=True)
    query_rows = df.to_dict("records")
    crop_rows = crop_df.to_dict("records")

    crop_embeddings = compute_embeddings(
        model=model,
        rows=crop_rows,
        path_column="crop_relpath",
        root_dir=args.root_dir,
        cache_paths=cache_paths,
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

    candidate_crop_ids = crop_df["crop_id"].astype(str).tolist()
    candidate_index_by_crop_id = {
        crop_id: index for index, crop_id in enumerate(candidate_crop_ids)
    }

    results = []
    ranks = []
    top1_center_distances_m = []
    top5_min_center_distances_m = []
    top10_min_center_distances_m = []

    for query_index, row in enumerate(tqdm(query_rows, desc="Retrieval")):
        if query_embeddings.dim() == 3:
            query_embedding = query_embeddings[query_index]
            distances = torch.cdist(query_embedding, crop_embeddings).min(dim=0).values
        else:
            query_embedding = query_embeddings[query_index].unsqueeze(0)
            distances = torch.cdist(query_embedding, crop_embeddings)[0]

        sorted_indices = torch.argsort(distances)
        true_crop_id = str(row["crop_id"])
        sorted_crop_ids = [candidate_crop_ids[i] for i in sorted_indices.tolist()]
        rank = sorted_crop_ids.index(true_crop_id) + 1
        top1_index = sorted_indices[0].item()
        top1_crop_id = candidate_crop_ids[top1_index]
        top1_distance = distances[top1_index].item()
        top1_row = crop_rows[top1_index]

        true_index = candidate_index_by_crop_id[true_crop_id]
        true_distance = distances[true_index].item()

        top5_crop_ids = sorted_crop_ids[:5]
        top5_indices = sorted_indices[:5].tolist()
        top10_indices = sorted_indices[:10].tolist()

        top1_center_distance_m = map_center_distance_m(
            row,
            top1_row,
            args.map_resolution_meters_per_pixel,
        )
        top5_center_distances_m = [
            map_center_distance_m(
                row, crop_rows[index], args.map_resolution_meters_per_pixel
            )
            for index in top5_indices
        ]
        top5_center_distances_m = [
            distance for distance in top5_center_distances_m if distance is not None
        ]
        top10_center_distances_m = [
            map_center_distance_m(
                row, crop_rows[index], args.map_resolution_meters_per_pixel
            )
            for index in top10_indices
        ]
        top10_center_distances_m = [
            distance for distance in top10_center_distances_m if distance is not None
        ]
        top5_min_center_distance_m = (
            min(top5_center_distances_m) if top5_center_distances_m else None
        )
        top10_min_center_distance_m = (
            min(top10_center_distances_m) if top10_center_distances_m else None
        )

        if top1_center_distance_m is not None:
            top1_center_distances_m.append(top1_center_distance_m)
        if top5_min_center_distance_m is not None:
            top5_min_center_distances_m.append(top5_min_center_distance_m)
        if top10_min_center_distance_m is not None:
            top10_min_center_distances_m.append(top10_min_center_distance_m)

        results.append(
            {
                "image_relpath": row["image_relpath"],
                "true_crop_id": true_crop_id,
                "rank": rank,
                "top1_crop_id": top1_crop_id,
                "top1_distance": top1_distance,
                "true_distance": true_distance,
                "top1_center_distance_m": top1_center_distance_m,
                "top5_min_center_distance_m": top5_min_center_distance_m,
                "top10_min_center_distance_m": top10_min_center_distance_m,
                "top5_crop_ids": "|".join(top5_crop_ids),
            }
        )
        ranks.append(rank)

    rank_tensor = torch.tensor(ranks, dtype=torch.float32)
    top1 = (rank_tensor <= 1).float().mean().item()
    top5 = (rank_tensor <= 5).float().mean().item()
    top10 = (rank_tensor <= 10).float().mean().item()
    mean_rank = rank_tensor.mean().item()
    median_rank = rank_tensor.median().item()
    mrr = (1.0 / rank_tensor).mean().item()

    print(f"Queries: {len(query_rows)}")
    print(f"Candidates: {len(crop_rows)}")
    print(f"Top-1: {top1:.4f}")
    print(f"Top-5: {top5:.4f}")
    print(f"Top-10: {top10:.4f}")
    print(f"Mean rank: {mean_rank:.2f}")
    print(f"Median rank: {median_rank:.2f}")
    print(f"MRR: {mrr:.4f}")
    print(f"Top-1 mean center error (m): {mean(top1_center_distances_m):.2f}")
    print(f"Top-1 median center error (m): {median(top1_center_distances_m):.2f}")
    print(f"Top-5 min mean center error (m): {mean(top5_min_center_distances_m):.2f}")
    print(f"Top-10 min mean center error (m): {mean(top10_min_center_distances_m):.2f}")
    for threshold in args.distance_thresholds_m:
        print(
            f"Top-1 within {threshold:g} m: {within_rate(top1_center_distances_m, threshold):.4f}"
        )
        print(
            f"Top-5 within {threshold:g} m: {within_rate(top5_min_center_distances_m, threshold):.4f}"
        )
        print(
            f"Top-10 within {threshold:g} m: {within_rate(top10_min_center_distances_m, threshold):.4f}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    run_retrieval(parse_args())
