"""Train the TransGeo dual-encoder on Perseverance Mars cross-view data.

This script bridges the paper-faithful TransGeo architecture with the
Perseverance rover dataset.  It supports:

  - Single-image or multi-patch ground input (panoramic mosaics)
  - Soft-margin triplet loss (paper default) or InfoNCE
  - Pre-trained DeiT-small-distilled, ViT-B/16, ResNet18, or lightweight custom encoder
  - Fine-tuning from a Zenodo pre-trained checkpoint
  - Cache manifests and ground-patch manifests for fast I/O

Typical usage:

  $env:PYTHONPATH = "perseverance/5_particle_filter_transgeo/src"
  python -m PaperTransGeo.train_perseverance `
    --train-csv perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_splits/train.csv `
    --val-csv   perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_splits/val.csv `
    --ground-mode single `
    --backbone vit_b_16 --pretrained-imagenet `
    --loss soft_triplet_cosine `
    --epochs 100 --batch-size 16 --lr 1e-5 `
    --output-dir log/transgeo_perseverance
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
SHARED_SRC = Path(__file__).resolve().parents[3] / "_shared" / "src"
for _p in (SRC_DIR, SHARED_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from PaperTransGeo.asam import SAM
from PaperTransGeo.dataset import PairCsvDataset
from PaperTransGeo.losses import (
    SoftTripletBiLoss,
    mean_similarity_separation_from_scores,
    retrieval_metrics_from_scores,
    symmetric_batch_all_triplet_loss,
)
from PaperTransGeo.model import TransGeoDualEncoder
from training_history import upsert_metrics_row


# -----------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TransGeo dual-encoder on Perseverance data."
    )
    # Data
    parser.add_argument(
        "--train-csv",
        default="perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_splits/train.csv",
    )
    parser.add_argument(
        "--val-csv",
        default="perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_splits/val.csv",
    )
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--cache-manifest", default=None)
    parser.add_argument("--ground-patch-manifest", default=None)

    # Ground mode
    parser.add_argument(
        "--ground-mode",
        choices=["single", "multipatch"],
        default="single",
    )
    parser.add_argument("--num-ground-patches", type=int, default=5)
    parser.add_argument("--ground-patch-top", type=float, default=0.10)
    parser.add_argument("--ground-patch-bottom", type=float, default=0.95)
    parser.add_argument("--ground-patch-aspect-ratio", type=float, default=1.6)

    # Architecture
    parser.add_argument(
        "--backbone",
        choices=["custom", "vit_b_16", "transgeo_deit_small_distilled", "resnet18"],
        default="vit_b_16",
    )
    parser.add_argument("--pretrained-imagenet", action="store_true")
    parser.add_argument(
        "--no-pretrained-transgeo",
        action="store_false",
        dest="pretrained_transgeo",
    )
    parser.set_defaults(pretrained_transgeo=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--transformer-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="mean")

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=20.0)
    parser.add_argument(
        "--hard-negative-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for extra aerial-only hard negatives loaded from "
            "hard_negative_crop_relpath or pipe-separated "
            "hard_negative_crop_relpaths. 0 disables them."
        ),
    )
    parser.add_argument(
        "--loss",
        choices=[
            "soft_triplet_cosine",
            "geo_soft_triplet_cosine",
            "local_soft_distribution",
            "distance_triplet",
        ],
        default="soft_triplet_cosine",
    )
    parser.add_argument(
        "--geo-positive-radius-m",
        type=float,
        default=10.0,
        help=(
            "For geo_soft_triplet_cosine, candidates inside this radius are "
            "ignored as near-equivalent rather than treated as hard negatives."
        ),
    )
    parser.add_argument(
        "--geo-negative-radius-m",
        type=float,
        default=25.0,
        help=(
            "For geo_soft_triplet_cosine, candidates at or beyond this radius "
            "receive full negative weight; the interval in between is ramped."
        ),
    )
    parser.add_argument(
        "--local-target-sigma-m",
        type=float,
        default=15.0,
        help=(
            "For local_soft_distribution, standard deviation of the Gaussian "
            "target distribution over local candidate distances."
        ),
    )
    parser.add_argument(
        "--local-temperature",
        type=float,
        default=0.2,
        help=(
            "For local_soft_distribution, temperature applied to local cosine "
            "similarities before softmax."
        ),
    )
    parser.add_argument(
        "--aux-geo-weight",
        type=float,
        default=0.25,
        help=(
            "For local_soft_distribution, weight of the auxiliary "
            "geo_soft_triplet_cosine branch."
        ),
    )
    parser.add_argument(
        "--local-candidate-batch-size",
        type=int,
        default=128,
        help=(
            "Chunk size used when encoding local aerial candidates so 49-crop "
            "grids do not need to fit through the encoder at once."
        ),
    )
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "asam"],
        default="adamw",
    )
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--sam-adaptive", action="store_true", default=True)
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--disable-train-augmentation", action="store_true")
    parser.add_argument(
        "--augmentation-preset",
        choices=["basic", "pds_light", "pds_strong"],
        default="basic",
        help=(
            "Training augmentation preset. 'basic' keeps the original ColorJitter-only "
            "setup; 'pds_light' adds conservative PDS/HiRISE appearance and crop "
            "jitter; 'pds_strong' is an aggressive robustness ablation."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--batch-sampler",
        choices=["random", "local", "mixed"],
        default="random",
        help=(
            "Training batch construction. 'local' builds batches within the same "
            "site; 'mixed' alternates local and global batches."
        ),
    )
    parser.add_argument(
        "--local-batch-prob",
        type=float,
        default=0.70,
        help="Probability of a local same-site batch when --batch-sampler=mixed.",
    )
    parser.add_argument("--local-group-column", default="loc_site")
    parser.add_argument("--local-min-distance-m", type=float, default=5.0)
    parser.add_argument("--local-max-distance-m", type=float, default=500.0)
    parser.add_argument(
        "--local-min-poses-per-group",
        type=int,
        default=0,
        help=(
            "Minimum distinct poses required for a group to seed local batches. "
            "Default 0 means the training batch size."
        ),
    )
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument(
        "--local-val-radii-m",
        default="100,250",
        help=(
            "Comma-separated local validation radii in meters. Each query is ranked "
            "only against unique validation crop locations inside each radius."
        ),
    )
    parser.add_argument(
        "--local-val-min-candidates",
        type=int,
        default=2,
        help=(
            "Minimum number of unique local crop candidates required for a query "
            "to contribute to local validation metrics."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--freeze-feature-extractor",
        action="store_true",
        help=(
            "Freeze most encoder parameters and train only projection/head layers, "
            "optionally unfreezing the last transformer blocks."
        ),
    )
    parser.add_argument(
        "--unfreeze-last-blocks",
        type=int,
        default=0,
        help="When freezing, unfreeze the last N timm/ViT transformer blocks.",
    )

    # Checkpointing
    parser.add_argument("--output-dir", default="log/transgeo_perseverance")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    args = parser.parse_args()

    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2")
    if args.alpha <= 0:
        raise ValueError("--alpha must be > 0")
    if args.hard_negative_weight < 0:
        raise ValueError("--hard-negative-weight must be >= 0")
    if args.geo_positive_radius_m < 0:
        raise ValueError("--geo-positive-radius-m must be >= 0")
    if args.geo_negative_radius_m <= args.geo_positive_radius_m:
        raise ValueError(
            "--geo-negative-radius-m must be > --geo-positive-radius-m"
        )
    if args.local_target_sigma_m <= 0:
        raise ValueError("--local-target-sigma-m must be > 0")
    if args.local_temperature <= 0:
        raise ValueError("--local-temperature must be > 0")
    if args.aux_geo_weight < 0:
        raise ValueError("--aux-geo-weight must be >= 0")
    if args.local_candidate_batch_size < 1:
        raise ValueError("--local-candidate-batch-size must be >= 1")
    if not 0.0 <= args.local_batch_prob <= 1.0:
        raise ValueError("--local-batch-prob must be in [0, 1]")
    if args.local_min_distance_m < 0:
        raise ValueError("--local-min-distance-m must be >= 0")
    if args.local_max_distance_m <= 0:
        raise ValueError("--local-max-distance-m must be > 0")
    if args.local_min_distance_m > args.local_max_distance_m:
        raise ValueError("--local-min-distance-m must be <= --local-max-distance-m")
    if args.local_min_poses_per_group < 0:
        raise ValueError("--local-min-poses-per-group must be >= 0")
    if args.map_resolution_meters_per_pixel <= 0:
        raise ValueError("--map-resolution-meters-per-pixel must be > 0")
    args.local_val_radii_m = parse_positive_float_list(
        args.local_val_radii_m,
        "--local-val-radii-m",
    )
    if args.local_val_min_candidates < 1:
        raise ValueError("--local-val-min-candidates must be >= 1")
    if args.unfreeze_last_blocks < 0:
        raise ValueError("--unfreeze-last-blocks must be >= 0")
    return args


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(device_arg)


def build_model(args: argparse.Namespace) -> TransGeoDualEncoder:
    return TransGeoDualEncoder(
        backbone=args.backbone,
        image_size=args.image_size,
        patch_size=args.patch_size,
        transformer_dim=args.transformer_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        pooling=args.pooling,
        pretrained_imagenet=args.pretrained_imagenet,
        pretrained_transgeo=args.pretrained_transgeo,
    )


def make_optimizer(args: argparse.Namespace, model: torch.nn.Module):
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    if not trainable_parameters:
        raise ValueError("No trainable parameters remain after freezing.")
    if args.optimizer == "asam":
        return SAM(
            trainable_parameters,
            torch.optim.AdamW,
            rho=args.sam_rho,
            adaptive=args.sam_adaptive,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def optimizer_base(optimizer):
    return optimizer.base_optimizer if isinstance(optimizer, SAM) else optimizer


def make_scheduler(args: argparse.Namespace, optimizer):
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_base(optimizer),
            T_max=args.epochs,
            eta_min=args.min_lr,
        )
    return None


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f"{path.name}.tmp")
    if temp_path.exists():
        temp_path.unlink()
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)


def apply_freezing(model: torch.nn.Module, args: argparse.Namespace) -> None:
    if not args.freeze_feature_extractor:
        return

    for parameter in model.parameters():
        parameter.requires_grad = False

    trainable_keywords = ("projector", ".head.", ".head_dist.")
    for name, parameter in model.named_parameters():
        if any(keyword in name for keyword in trainable_keywords):
            parameter.requires_grad = True

    if args.unfreeze_last_blocks > 0:
        block_indices = []
        for name, _ in model.named_parameters():
            match = re.search(r"\.blocks\.(\d+)\.", name)
            if match:
                block_indices.append(int(match.group(1)))
        if block_indices:
            first_unfrozen = max(block_indices) - args.unfreeze_last_blocks + 1
            for name, parameter in model.named_parameters():
                match = re.search(r"\.blocks\.(\d+)\.", name)
                if match and int(match.group(1)) >= first_unfrozen:
                    parameter.requires_grad = True
            return

        layer_indices = []
        for name, _ in model.named_parameters():
            match = re.search(r"\.backbone\.layer(\d+)\.", name)
            if match:
                layer_indices.append(int(match.group(1)))
        if layer_indices:
            first_unfrozen = max(layer_indices) - args.unfreeze_last_blocks + 1
            for name, parameter in model.named_parameters():
                match = re.search(r"\.backbone\.layer(\d+)\.", name)
                if match and int(match.group(1)) >= first_unfrozen:
                    parameter.requires_grad = True


# -----------------------------------------------------------------------
# Local batch sampler
# -----------------------------------------------------------------------

def finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def parse_positive_float_list(value: str, arg_name: str) -> list[float]:
    parsed = []
    for raw_item in str(value).split(","):
        raw_item = raw_item.strip()
        if not raw_item:
            continue
        number = finite_float(raw_item)
        if number is None or number <= 0:
            raise ValueError(f"{arg_name} must contain only positive numbers")
        parsed.append(number)
    if not parsed:
        raise ValueError(f"{arg_name} must contain at least one positive number")
    return parsed


def radius_metric_prefix(radius_m: float) -> str:
    if float(radius_m).is_integer():
        label = str(int(radius_m))
    else:
        label = f"{radius_m:g}".replace(".", "p")
    return f"r{label}m"


class LocalSiteBatchSampler(Sampler[list[int]]):
    """Yield batches with local hard negatives from the same rover site.

    The sampler keeps at most one row per pose/crop in each batch to avoid false
    negatives caused by multiple Navcam observations sharing the same orbital
    crop.  Local batches are built from one site and prefer pose centres that are
    at least ``min_distance_m`` apart.  If a site cannot fill the batch, it is
    padded with distinct global poses.
    """

    def __init__(
        self,
        data,
        batch_size: int,
        mode: str,
        local_batch_prob: float,
        group_column: str,
        min_distance_m: float,
        max_distance_m: float,
        min_poses_per_group: int,
        map_resolution_meters_per_pixel: float,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.data = data.reset_index(drop=True)
        self.batch_size = batch_size
        self.mode = mode
        self.local_batch_prob = 1.0 if mode == "local" else local_batch_prob
        self.group_column = group_column
        self.min_distance_m = min_distance_m
        self.max_distance_m = max_distance_m
        self.min_poses_per_group = (
            min_poses_per_group if min_poses_per_group > 0 else batch_size
        )
        self.map_resolution_meters_per_pixel = map_resolution_meters_per_pixel
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

        self.pose_entries = self._build_pose_entries()
        self.global_pose_ids = list(self.pose_entries.keys())
        self.group_to_pose_ids: dict[str, list[str]] = defaultdict(list)
        for pose_id, entry in self.pose_entries.items():
            self.group_to_pose_ids[entry["group"]].append(pose_id)
        self.local_groups = [
            group for group, pose_ids in self.group_to_pose_ids.items()
            if len(pose_ids) >= self.min_poses_per_group
        ]
        if not self.local_groups:
            self.local_groups = [
                group for group, pose_ids in self.group_to_pose_ids.items()
                if len(pose_ids) >= 2
            ]
        if not self.global_pose_ids:
            raise ValueError("LocalSiteBatchSampler found no valid pose entries.")

    def _build_pose_entries(self) -> dict[str, dict[str, object]]:
        required = {
            self.group_column,
            "center_map_pixel_line",
            "center_map_pixel_sample",
        }
        missing = required - set(self.data.columns)
        if missing:
            raise ValueError(
                "--batch-sampler local/mixed requires columns: "
                f"{sorted(missing)}"
            )

        entries: dict[str, dict[str, object]] = {}
        row_indices_by_pose: dict[str, list[int]] = defaultdict(list)
        for index, row in self.data.iterrows():
            if "crop_id" in self.data.columns and str(row.get("crop_id", "")).strip():
                pose_id = str(row["crop_id"])
            elif {"loc_site", "loc_drive"}.issubset(self.data.columns):
                pose_id = f"{row['loc_site']}|{row['loc_drive']}"
            else:
                pose_id = str(index)
            row_indices_by_pose[pose_id].append(index)

        for pose_id, indices in row_indices_by_pose.items():
            row = self.data.iloc[indices[0]]
            line = finite_float(row["center_map_pixel_line"])
            sample = finite_float(row["center_map_pixel_sample"])
            group_value = row[self.group_column]
            if line is None or sample is None or str(group_value) == "nan":
                continue
            entries[pose_id] = {
                "indices": indices,
                "group": str(group_value),
                "x_m": sample * self.map_resolution_meters_per_pixel,
                "y_m": line * self.map_resolution_meters_per_pixel,
            }
        return entries

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.data) // self.batch_size
        return math.ceil(len(self.data) / self.batch_size)

    def _distance(self, first_pose_id: str, second_pose_id: str) -> float:
        first = self.pose_entries[first_pose_id]
        second = self.pose_entries[second_pose_id]
        return math.hypot(
            float(first["x_m"]) - float(second["x_m"]),
            float(first["y_m"]) - float(second["y_m"]),
        )

    def _choose_row(self, pose_id: str, rng: random.Random) -> int:
        indices = self.pose_entries[pose_id]["indices"]
        return rng.choice(indices)

    def _make_global_batch(self, rng: random.Random) -> list[int]:
        pose_ids = self.global_pose_ids.copy()
        rng.shuffle(pose_ids)
        selected_pose_ids = pose_ids[: self.batch_size]
        return [self._choose_row(pose_id, rng) for pose_id in selected_pose_ids]

    def _make_local_batch(self, rng: random.Random) -> list[int]:
        if not self.local_groups:
            return self._make_global_batch(rng)

        group = rng.choice(self.local_groups)
        pose_ids = self.group_to_pose_ids[group].copy()
        rng.shuffle(pose_ids)

        seed_pose = pose_ids[0]
        selected = [seed_pose]

        nearby = []
        fallback = []
        for pose_id in pose_ids[1:]:
            distance_to_seed = self._distance(seed_pose, pose_id)
            if self.min_distance_m <= distance_to_seed <= self.max_distance_m:
                nearby.append(pose_id)
            else:
                fallback.append(pose_id)
        rng.shuffle(nearby)
        rng.shuffle(fallback)

        for pose_id in nearby:
            if all(
                self._distance(pose_id, selected_pose_id) >= self.min_distance_m
                for selected_pose_id in selected
            ):
                selected.append(pose_id)
            if len(selected) >= self.batch_size:
                break

        if len(selected) < self.batch_size:
            for pose_id in fallback + nearby:
                if pose_id not in selected:
                    selected.append(pose_id)
                if len(selected) >= self.batch_size:
                    break

        if len(selected) < self.batch_size:
            global_pose_ids = self.global_pose_ids.copy()
            rng.shuffle(global_pose_ids)
            for pose_id in global_pose_ids:
                if pose_id not in selected:
                    selected.append(pose_id)
                if len(selected) >= self.batch_size:
                    break

        return [self._choose_row(pose_id, rng) for pose_id in selected[: self.batch_size]]

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(len(self)):
            use_local = rng.random() < self.local_batch_prob
            if self.mode == "random" or not use_local:
                batch = self._make_global_batch(rng)
            else:
                batch = self._make_local_batch(rng)
            if len(batch) == self.batch_size or not self.drop_last:
                yield batch


# -----------------------------------------------------------------------
# Loss computation
# -----------------------------------------------------------------------

def _off_diagonal_values(matrix: torch.Tensor) -> torch.Tensor:
    mask = ~torch.eye(matrix.size(0), dtype=torch.bool, device=matrix.device)
    return matrix[mask].reshape(matrix.size(0), matrix.size(1) - 1)


def hard_negative_soft_triplet_loss(
    ground_embeddings: torch.Tensor,
    positive_aerial_embeddings: torch.Tensor,
    hard_negative_embeddings: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, float]:
    ground_embeddings = F.normalize(ground_embeddings, p=2, dim=1)
    positive_aerial_embeddings = F.normalize(positive_aerial_embeddings, p=2, dim=1)
    hard_negative_embeddings = F.normalize(hard_negative_embeddings, p=2, dim=1)

    positive_scores = ground_embeddings @ positive_aerial_embeddings.T
    hard_negative_scores = ground_embeddings @ hard_negative_embeddings.T
    positives = torch.diagonal(positive_scores).unsqueeze(1)
    negatives = torch.cat(
        [_off_diagonal_values(positive_scores), hard_negative_scores],
        dim=1,
    )
    loss = F.softplus((negatives - positives) * alpha).mean()
    return loss, negatives.mean().item()


def hard_negative_distance_triplet_loss(
    ground_embeddings: torch.Tensor,
    positive_aerial_embeddings: torch.Tensor,
    hard_negative_embeddings: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, float]:
    positive_distances = torch.cdist(
        ground_embeddings,
        positive_aerial_embeddings,
        p=2,
    ).pow(2)
    hard_negative_distances = torch.cdist(
        ground_embeddings,
        hard_negative_embeddings,
        p=2,
    ).pow(2)
    positives = torch.diagonal(positive_distances).unsqueeze(1)
    negatives = torch.cat(
        [_off_diagonal_values(positive_distances), hard_negative_distances],
        dim=1,
    )
    loss = F.softplus((positives - negatives) * alpha).mean()
    return loss, (-negatives).mean().item()


def geo_negative_weights(
    distances_m: torch.Tensor,
    positive_radius_m: float,
    negative_radius_m: float,
) -> torch.Tensor:
    weights = (distances_m - positive_radius_m) / (
        negative_radius_m - positive_radius_m
    )
    weights = weights.clamp(min=0.0, max=1.0)
    return torch.where(
        torch.isfinite(distances_m),
        weights,
        torch.ones_like(weights),
    )


def weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    total_weight = weights.sum()
    if total_weight <= 0:
        return values.sum() * 0.0
    return (values * weights).sum() / total_weight


def geo_soft_triplet_single_direction(
    scores: torch.Tensor,
    distances_m: torch.Tensor,
    alpha: float,
    positive_radius_m: float,
    negative_radius_m: float,
) -> tuple[torch.Tensor, float]:
    batch_size = scores.size(0)
    positive_scores = torch.diagonal(scores).unsqueeze(1)
    negative_scores = _off_diagonal_values(scores)
    negative_distances = _off_diagonal_values(distances_m)
    negative_weights = geo_negative_weights(
        distances_m=negative_distances,
        positive_radius_m=positive_radius_m,
        negative_radius_m=negative_radius_m,
    )
    loss = weighted_mean(
        F.softplus((negative_scores - positive_scores) * alpha),
        negative_weights,
    )
    mean_negative = weighted_mean(negative_scores, negative_weights).item()
    if batch_size < 2:
        raise ValueError("geo_soft_triplet_cosine requires batch_size >= 2")
    return loss, mean_negative


def geo_soft_triplet_cosine_loss(
    ground_embeddings: torch.Tensor,
    positive_aerial_embeddings: torch.Tensor,
    center_map_pixels: torch.Tensor,
    alpha: float,
    map_resolution_meters_per_pixel: float,
    positive_radius_m: float,
    negative_radius_m: float,
) -> tuple[torch.Tensor, float, float]:
    ground_embeddings = F.normalize(ground_embeddings, p=2, dim=1)
    positive_aerial_embeddings = F.normalize(positive_aerial_embeddings, p=2, dim=1)
    scores = ground_embeddings @ positive_aerial_embeddings.T
    distances_m = torch.cdist(center_map_pixels, center_map_pixels, p=2)
    distances_m = distances_m * map_resolution_meters_per_pixel

    loss_g2a, mean_neg_g2a = geo_soft_triplet_single_direction(
        scores=scores,
        distances_m=distances_m,
        alpha=alpha,
        positive_radius_m=positive_radius_m,
        negative_radius_m=negative_radius_m,
    )
    loss_a2g, mean_neg_a2g = geo_soft_triplet_single_direction(
        scores=scores.T,
        distances_m=distances_m.T,
        alpha=alpha,
        positive_radius_m=positive_radius_m,
        negative_radius_m=negative_radius_m,
    )
    mean_pos = torch.diagonal(scores).mean().item()
    mean_neg = 0.5 * (mean_neg_g2a + mean_neg_a2g)
    return 0.5 * (loss_g2a + loss_a2g), mean_pos, mean_neg


def geo_hard_negative_soft_triplet_loss(
    ground_embeddings: torch.Tensor,
    positive_aerial_embeddings: torch.Tensor,
    hard_negative_embeddings: torch.Tensor,
    hard_negative_mask: torch.Tensor,
    hard_negative_distances_m: torch.Tensor,
    alpha: float,
    positive_radius_m: float,
    negative_radius_m: float,
) -> tuple[torch.Tensor, float]:
    ground_embeddings = F.normalize(ground_embeddings, p=2, dim=1)
    positive_aerial_embeddings = F.normalize(positive_aerial_embeddings, p=2, dim=1)
    hard_negative_embeddings = F.normalize(hard_negative_embeddings, p=2, dim=2)

    positive_scores = torch.sum(
        ground_embeddings * positive_aerial_embeddings,
        dim=1,
    ).unsqueeze(1)
    negative_scores = torch.einsum(
        "bd,bkd->bk",
        ground_embeddings,
        hard_negative_embeddings,
    )
    weights = geo_negative_weights(
        distances_m=hard_negative_distances_m,
        positive_radius_m=positive_radius_m,
        negative_radius_m=negative_radius_m,
    )
    weights = weights * hard_negative_mask.to(dtype=weights.dtype)
    loss = weighted_mean(
        F.softplus((negative_scores - positive_scores) * alpha),
        weights,
    )
    return loss, weighted_mean(negative_scores, weights).item()


def flatten_hard_negative_batch(
    hard_negative: torch.Tensor,
    hard_negative_mask: torch.Tensor,
    device: torch.device,
) -> torch.Tensor | None:
    hard_negative = hard_negative.to(device)
    hard_negative_mask = hard_negative_mask.to(device=device, dtype=torch.bool)

    if hard_negative.dim() == 5:
        batch_size, num_negatives, channels, height, width = hard_negative.shape
        hard_negative = hard_negative.reshape(
            batch_size * num_negatives,
            channels,
            height,
            width,
        )
        hard_negative_mask = hard_negative_mask.reshape(batch_size * num_negatives)
    elif hard_negative.dim() == 4:
        hard_negative_mask = hard_negative_mask.reshape(-1)
        if hard_negative_mask.numel() != hard_negative.size(0):
            raise ValueError(
                "hard_negative_mask shape is incompatible with hard_negative_aerial"
            )
    else:
        raise ValueError(
            "hard_negative_aerial must have shape [B,C,H,W] or [B,K,C,H,W]"
        )

    if not hard_negative_mask.any():
        return None
    return hard_negative[hard_negative_mask]


def forward_local_candidate_embeddings(
    model,
    local_candidate_aerial: torch.Tensor,
    local_candidate_mask: torch.Tensor,
    device: torch.device,
    chunk_size: int,
) -> torch.Tensor:
    local_candidate_aerial = local_candidate_aerial.to(device)
    local_candidate_mask = local_candidate_mask.to(device=device, dtype=torch.bool)
    if local_candidate_aerial.dim() != 5:
        raise ValueError("local_candidate_aerial must have shape [B,K,C,H,W]")
    batch_size, candidate_count, channels, height, width = local_candidate_aerial.shape
    flat_candidates = local_candidate_aerial.reshape(
        batch_size * candidate_count,
        channels,
        height,
        width,
    )
    flat_mask = local_candidate_mask.reshape(batch_size * candidate_count)
    if not flat_mask.any():
        raise ValueError("local_soft_distribution requires at least one valid candidate.")

    valid_candidates = flat_candidates[flat_mask]
    encoded_chunks = []
    for start in range(0, valid_candidates.size(0), chunk_size):
        encoded_chunks.append(
            model.forward_aerial(valid_candidates[start : start + chunk_size])
        )
    valid_embeddings = torch.cat(encoded_chunks, dim=0)

    flat_embeddings = valid_embeddings.new_zeros(
        (flat_candidates.size(0), valid_embeddings.size(1))
    )
    flat_embeddings[flat_mask] = valid_embeddings
    return flat_embeddings.reshape(batch_size, candidate_count, -1)


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=torch.bool)
    masked_logits = logits.masked_fill(~mask, float("-inf"))
    return torch.softmax(masked_logits, dim=1)


def local_measurement_metrics_from_scores(
    scores: torch.Tensor,
    distances_m: torch.Tensor,
    candidate_mask: torch.Tensor,
    temperature: float,
    positive_radius_m: float,
    negative_radius_m: float,
) -> dict[str, float]:
    candidate_mask = candidate_mask.to(dtype=torch.bool)
    distances_m = distances_m.to(dtype=torch.float32)
    valid_rows = candidate_mask.any(dim=1)
    positive_mask = candidate_mask & (distances_m <= positive_radius_m)
    negative_mask = candidate_mask & (distances_m >= negative_radius_m)
    valid_rows = valid_rows & positive_mask.any(dim=1) & negative_mask.any(dim=1)
    if not valid_rows.any():
        return {
            "expected_error_visual_m": float("nan"),
            "expected_error_uniform_m": float("nan"),
            "positive_mass": float("nan"),
            "uniform_positive_mass": float("nan"),
            "positive_negative_margin": float("nan"),
            "normalized_entropy": float("nan"),
            "top1_within_10m": float("nan"),
            "top5_within_10m": float("nan"),
            "top1_within_25m": float("nan"),
            "top5_within_25m": float("nan"),
            "valid_queries": 0.0,
        }

    scores = scores[valid_rows]
    distances_m = distances_m[valid_rows]
    candidate_mask = candidate_mask[valid_rows]
    positive_mask = positive_mask[valid_rows]
    negative_mask = negative_mask[valid_rows]

    probabilities = masked_softmax(scores / temperature, candidate_mask)
    valid_counts = candidate_mask.sum(dim=1, keepdim=True).to(dtype=scores.dtype)
    uniform_probabilities = candidate_mask.to(dtype=scores.dtype) / valid_counts

    safe_probabilities = probabilities.clamp_min(1e-12)
    entropy = -(safe_probabilities * safe_probabilities.log()).sum(dim=1)
    normalized_entropy = entropy / valid_counts.squeeze(1).log().clamp_min(1.0)

    positive_scores = scores.masked_fill(~positive_mask, float("-inf")).max(dim=1).values
    negative_scores = scores.masked_fill(~negative_mask, float("-inf")).max(dim=1).values
    ranked_indices = torch.argsort(
        scores.masked_fill(~candidate_mask, float("-inf")),
        dim=1,
        descending=True,
    )
    top1_distances = distances_m.gather(1, ranked_indices[:, :1]).squeeze(1)
    top5_distances = distances_m.gather(
        1,
        ranked_indices[:, : min(5, scores.size(1))],
    )

    return {
        "expected_error_visual_m": (
            probabilities * distances_m
        ).sum(dim=1).mean().item(),
        "expected_error_uniform_m": (
            uniform_probabilities * distances_m
        ).sum(dim=1).mean().item(),
        "positive_mass": probabilities.masked_fill(~positive_mask, 0.0).sum(dim=1).mean().item(),
        "uniform_positive_mass": (
            uniform_probabilities.masked_fill(~positive_mask, 0.0)
        ).sum(dim=1).mean().item(),
        "positive_negative_margin": (positive_scores - negative_scores).mean().item(),
        "normalized_entropy": normalized_entropy.mean().item(),
        "top1_within_10m": (top1_distances <= 10.0).float().mean().item(),
        "top5_within_10m": (top5_distances <= 10.0).any(dim=1).float().mean().item(),
        "top1_within_25m": (top1_distances <= 25.0).float().mean().item(),
        "top5_within_25m": (top5_distances <= 25.0).any(dim=1).float().mean().item(),
        "valid_queries": float(scores.size(0)),
    }


def local_soft_distribution_loss(
    ground_embeddings: torch.Tensor,
    local_candidate_embeddings: torch.Tensor,
    local_candidate_distances_m: torch.Tensor,
    local_candidate_mask: torch.Tensor,
    target_sigma_m: float,
    temperature: float,
    positive_radius_m: float,
    negative_radius_m: float,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    local_candidate_mask = local_candidate_mask.to(dtype=torch.bool)
    local_candidate_distances_m = local_candidate_distances_m.to(dtype=torch.float32)
    if not local_candidate_mask.any(dim=1).all():
        raise ValueError("Every sample needs at least one valid local candidate.")
    if not torch.isfinite(
        local_candidate_distances_m.masked_select(local_candidate_mask)
    ).all():
        raise ValueError("local_soft_distribution requires finite candidate distances.")

    ground_embeddings = F.normalize(ground_embeddings, p=2, dim=1)
    local_candidate_embeddings = F.normalize(local_candidate_embeddings, p=2, dim=2)
    scores = torch.einsum(
        "bd,bkd->bk",
        ground_embeddings,
        local_candidate_embeddings,
    )

    target_logits = -local_candidate_distances_m.square() / (2.0 * target_sigma_m**2)
    target_probabilities = masked_softmax(target_logits, local_candidate_mask)
    log_probabilities = F.log_softmax(
        (scores / temperature).masked_fill(~local_candidate_mask, float("-inf")),
        dim=1,
    )
    safe_log_probabilities = torch.where(
        local_candidate_mask,
        log_probabilities,
        torch.zeros_like(log_probabilities),
    )
    loss = -(target_probabilities * safe_log_probabilities).sum(dim=1).mean()
    metrics = local_measurement_metrics_from_scores(
        scores=scores.detach(),
        distances_m=local_candidate_distances_m.detach(),
        candidate_mask=local_candidate_mask.detach(),
        temperature=temperature,
        positive_radius_m=positive_radius_m,
        negative_radius_m=negative_radius_m,
    )
    return loss, metrics, scores


def compute_loss(model, criterion, batch, device, args):
    ground = batch["ground"].to(device)
    aerial = batch["aerial"].to(device)
    output = model(ground, aerial)
    local_metrics = None
    local_primary_loss = None
    local_aux_loss = None
    if args.loss == "soft_triplet_cosine":
        loss, mean_pos, mean_neg = criterion(
            output["ground_embedding"],
            output["aerial_embedding"],
        )
        scores = output["similarity_matrix"]
    elif args.loss == "geo_soft_triplet_cosine":
        center_map_pixels = torch.stack(
            [
                batch["center_map_pixel_line"].to(device=device, dtype=torch.float32),
                batch["center_map_pixel_sample"].to(device=device, dtype=torch.float32),
            ],
            dim=1,
        )
        if not torch.isfinite(center_map_pixels).all():
            raise ValueError(
                "geo_soft_triplet_cosine requires finite center_map_pixel_* values."
            )
        loss, mean_pos, mean_neg = geo_soft_triplet_cosine_loss(
            ground_embeddings=output["ground_embedding"],
            positive_aerial_embeddings=output["aerial_embedding"],
            center_map_pixels=center_map_pixels,
            alpha=args.alpha,
            map_resolution_meters_per_pixel=args.map_resolution_meters_per_pixel,
            positive_radius_m=args.geo_positive_radius_m,
            negative_radius_m=args.geo_negative_radius_m,
        )
        scores = output["similarity_matrix"]
    elif args.loss == "local_soft_distribution":
        local_candidate_mask = batch["local_candidate_mask"].to(
            device=device,
            dtype=torch.bool,
        )
        if local_candidate_mask.size(1) <= 1 or not local_candidate_mask.any():
            raise ValueError(
                "local_soft_distribution requires local candidate grids in the CSV."
            )
        local_candidate_embeddings = forward_local_candidate_embeddings(
            model=model,
            local_candidate_aerial=batch["local_candidate_aerial"],
            local_candidate_mask=local_candidate_mask,
            device=device,
            chunk_size=args.local_candidate_batch_size,
        )
        local_loss, local_metrics, _ = local_soft_distribution_loss(
            ground_embeddings=output["ground_embedding"],
            local_candidate_embeddings=local_candidate_embeddings,
            local_candidate_distances_m=batch["local_candidate_distance_m"].to(
                device=device,
                dtype=torch.float32,
            ),
            local_candidate_mask=local_candidate_mask,
            target_sigma_m=args.local_target_sigma_m,
            temperature=args.local_temperature,
            positive_radius_m=args.geo_positive_radius_m,
            negative_radius_m=args.geo_negative_radius_m,
        )
        center_map_pixels = torch.stack(
            [
                batch["center_map_pixel_line"].to(device=device, dtype=torch.float32),
                batch["center_map_pixel_sample"].to(device=device, dtype=torch.float32),
            ],
            dim=1,
        )
        if not torch.isfinite(center_map_pixels).all():
            raise ValueError(
                "local_soft_distribution requires finite center_map_pixel_* values."
            )
        aux_loss, mean_pos, mean_neg = geo_soft_triplet_cosine_loss(
            ground_embeddings=output["ground_embedding"],
            positive_aerial_embeddings=output["aerial_embedding"],
            center_map_pixels=center_map_pixels,
            alpha=args.alpha,
            map_resolution_meters_per_pixel=args.map_resolution_meters_per_pixel,
            positive_radius_m=args.geo_positive_radius_m,
            negative_radius_m=args.geo_negative_radius_m,
        )
        local_primary_loss = local_loss
        local_aux_loss = aux_loss
        loss = local_primary_loss + args.aux_geo_weight * local_aux_loss
        scores = output["similarity_matrix"]
    else:
        loss = symmetric_batch_all_triplet_loss(
            distances=output["distance_matrix"],
            alpha=args.alpha,
        )
        scores = -output["distance_matrix"]
        diagonal = torch.diagonal(scores)
        mask = ~torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
        negatives = scores[mask].reshape(scores.size(0), -1)
        mean_pos = diagonal.mean().item()
        mean_neg = negatives.mean().item()

    hard_negative = batch.get("hard_negative_aerial")
    hard_negative_mask = batch.get("hard_negative_mask")
    if (
        args.hard_negative_weight > 0
        and hard_negative is not None
        and hard_negative_mask is not None
    ):
        if args.loss in {"geo_soft_triplet_cosine", "local_soft_distribution"}:
            hard_negative = hard_negative.to(device)
            hard_negative_mask = hard_negative_mask.to(
                device=device,
                dtype=torch.bool,
            )
            hard_negative_distances_m = batch["hard_negative_distance_m"].to(
                device=device,
                dtype=torch.float32,
            )
            if hard_negative_mask.any():
                batch_size, num_negatives, channels, height, width = hard_negative.shape
                hard_negative_embeddings = model.forward_aerial(
                    hard_negative.reshape(
                        batch_size * num_negatives,
                        channels,
                        height,
                        width,
                    )
                ).reshape(batch_size, num_negatives, -1)
                hard_loss, hard_mean_neg = geo_hard_negative_soft_triplet_loss(
                    ground_embeddings=output["ground_embedding"],
                    positive_aerial_embeddings=output["aerial_embedding"],
                    hard_negative_embeddings=hard_negative_embeddings,
                    hard_negative_mask=hard_negative_mask,
                    hard_negative_distances_m=hard_negative_distances_m,
                    alpha=args.alpha,
                    positive_radius_m=args.geo_positive_radius_m,
                    negative_radius_m=args.geo_negative_radius_m,
                )
                weight = args.hard_negative_weight
                if args.loss == "local_soft_distribution":
                    combined_aux_loss = (
                        local_aux_loss + weight * hard_loss
                    ) / (1.0 + weight)
                    loss = local_primary_loss + args.aux_geo_weight * combined_aux_loss
                    mean_neg = (mean_neg + weight * hard_mean_neg) / (1.0 + weight)
                else:
                    loss = (loss + weight * hard_loss) / (1.0 + weight)
                    mean_neg = (mean_neg + weight * hard_mean_neg) / (1.0 + weight)
        else:
            hard_negative = flatten_hard_negative_batch(
                hard_negative=hard_negative,
                hard_negative_mask=hard_negative_mask,
                device=device,
            )
            if hard_negative is not None:
                hard_negative_embeddings = model.forward_aerial(hard_negative)
                if args.loss == "soft_triplet_cosine":
                    hard_loss, hard_mean_neg = hard_negative_soft_triplet_loss(
                        ground_embeddings=output["ground_embedding"],
                        positive_aerial_embeddings=output["aerial_embedding"],
                        hard_negative_embeddings=hard_negative_embeddings,
                        alpha=args.alpha,
                    )
                else:
                    hard_loss, hard_mean_neg = hard_negative_distance_triplet_loss(
                        ground_embeddings=output["ground_embedding"],
                        positive_aerial_embeddings=output["aerial_embedding"],
                        hard_negative_embeddings=hard_negative_embeddings,
                        alpha=args.alpha,
                    )
                weight = args.hard_negative_weight
                loss = (loss + weight * hard_loss) / (1.0 + weight)
                mean_neg = (mean_neg + weight * hard_mean_neg) / (1.0 + weight)
    return loss, scores, mean_pos, mean_neg, local_metrics


# -----------------------------------------------------------------------
# Training and evaluation loops
# -----------------------------------------------------------------------

class MetricAccumulator:
    def __init__(self) -> None:
        self.loss = 0.0
        self.top1 = 0.0
        self.top5 = 0.0
        self.top1pct = 0.0
        self.top20pct = 0.0
        self.separation = 0.0
        self.mean_pos = 0.0
        self.mean_neg = 0.0
        self.count = 0
        self.local_sums: dict[str, float] = defaultdict(float)
        self.local_count = 0

    def update(
        self,
        loss: float,
        scores: torch.Tensor,
        mean_pos: float,
        mean_neg: float,
        local_metrics: dict[str, float] | None = None,
    ) -> None:
        metrics = retrieval_metrics_from_scores(scores, ks=(1, 5))
        self.loss += loss
        self.top1 += metrics["top1"]
        self.top5 += metrics["top5"]
        self.top1pct += metrics["top1pct"]
        self.top20pct += metrics["top20pct"]
        self.separation += mean_similarity_separation_from_scores(scores)
        self.mean_pos += mean_pos
        self.mean_neg += mean_neg
        self.count += 1
        if local_metrics is not None:
            for key, value in local_metrics.items():
                if key == "valid_queries" or not math.isfinite(value):
                    continue
                self.local_sums[key] += value
            self.local_count += 1

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("No valid batches were processed.")
        metrics = {
            "loss": self.loss / self.count,
            "top1": self.top1 / self.count,
            "top5": self.top5 / self.count,
            "top1pct": self.top1pct / self.count,
            "top20pct": self.top20pct / self.count,
            "separation": self.separation / self.count,
            "mean_pos": self.mean_pos / self.count,
            "mean_neg": self.mean_neg / self.count,
        }
        if self.local_count > 0:
            metrics.update(
                {
                    f"local_{key}": value / self.local_count
                    for key, value in self.local_sums.items()
                }
            )
        return metrics


def train_one_epoch(model, criterion, loader, optimizer, device, args):
    model.train()
    running = MetricAccumulator()

    for batch in tqdm(loader, desc="Train", leave=False):
        if len(batch["pair_id"]) < 2:
            continue
        if args.optimizer == "asam":
            optimizer.zero_grad()
            loss, _, _, _, _ = compute_loss(model, criterion, batch, device, args)
            loss.backward()
            optimizer.first_step(zero_grad=True)
            second_loss, scores, mean_pos, mean_neg, local_metrics = compute_loss(
                model, criterion, batch, device, args,
            )
            second_loss.backward()
            optimizer.second_step(zero_grad=True)
            reported_loss = second_loss
        else:
            optimizer.zero_grad(set_to_none=True)
            reported_loss, scores, mean_pos, mean_neg, local_metrics = compute_loss(
                model, criterion, batch, device, args,
            )
            reported_loss.backward()
            optimizer.step()

        running.update(
            reported_loss.item(),
            scores.detach(),
            mean_pos,
            mean_neg,
            local_metrics,
        )
    return running.compute()


@torch.no_grad()
def collect_validation_embeddings(model, loader, device):
    """Collect validation embeddings once so multiple metrics can reuse them."""
    model.eval()
    ground_embeddings = []
    aerial_embeddings = []
    for batch in tqdm(loader, desc="Eval", leave=False):
        ground = batch["ground"].to(device)
        aerial = batch["aerial"].to(device)
        ground_embeddings.append(model.forward_ground(ground))
        aerial_embeddings.append(model.forward_aerial(aerial))
    ground_embeddings = torch.cat(ground_embeddings, dim=0)
    aerial_embeddings = torch.cat(aerial_embeddings, dim=0)
    if ground_embeddings.size(0) < 2:
        raise RuntimeError("Validation set must contain at least two samples.")
    return ground_embeddings, aerial_embeddings


def score_embeddings(
    ground_embeddings: torch.Tensor,
    aerial_embeddings: torch.Tensor,
    loss_name: str,
) -> torch.Tensor:
    if loss_name in {
        "soft_triplet_cosine",
        "geo_soft_triplet_cosine",
        "local_soft_distribution",
    }:
        return ground_embeddings @ aerial_embeddings.T
    distances = torch.cdist(ground_embeddings, aerial_embeddings, p=2).pow(2)
    return -distances


def evaluate_global_retrieval(
    criterion,
    ground_embeddings: torch.Tensor,
    aerial_embeddings: torch.Tensor,
    args,
):
    """Compute the legacy global retrieval metrics over every validation row."""

    if args.loss in {
        "soft_triplet_cosine",
        "geo_soft_triplet_cosine",
        "local_soft_distribution",
    }:
        loss, mean_pos, mean_neg = criterion(ground_embeddings, aerial_embeddings)
        scores = score_embeddings(ground_embeddings, aerial_embeddings, args.loss)
    else:
        distances = torch.cdist(ground_embeddings, aerial_embeddings, p=2).pow(2)
        loss = symmetric_batch_all_triplet_loss(distances=distances, alpha=args.alpha)
        scores = -distances
        diagonal = torch.diagonal(scores)
        mask = ~torch.eye(scores.size(0), dtype=torch.bool, device=scores.device)
        negatives = scores[mask].reshape(scores.size(0), -1)
        mean_pos = diagonal.mean().item()
        mean_neg = negatives.mean().item()

    metrics = retrieval_metrics_from_scores(scores, ks=(1, 5, 10))
    return {
        "loss": loss.item(),
        "top1": metrics["top1"],
        "top5": metrics["top5"],
        "top10": metrics.get("top10", 0.0),
        "top1pct": metrics["top1pct"],
        "top20pct": metrics["top20pct"],
        "mrr": metrics["mrr"],
        "mean_rank": metrics["mean_rank"],
        "separation": mean_similarity_separation_from_scores(scores),
        "mean_pos": mean_pos,
        "mean_neg": mean_neg,
    }


def evaluate_local_validation_retrieval(
    validation_data,
    ground_embeddings: torch.Tensor,
    aerial_embeddings: torch.Tensor,
    args,
) -> dict[str, float]:
    """Rank each query only against nearby unique validation crop locations."""
    required_columns = {
        "crop_id",
        "center_map_pixel_line",
        "center_map_pixel_sample",
    }
    missing_columns = required_columns.difference(validation_data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Local validation requires columns: {missing}")
    if len(validation_data) != ground_embeddings.size(0):
        raise ValueError(
            "Validation rows and collected embeddings do not have the same length."
        )

    crop_ids = validation_data["crop_id"].astype(str).tolist()
    first_index_by_crop_id = {}
    unique_row_indices = []
    for row_index, crop_id in enumerate(crop_ids):
        if crop_id in first_index_by_crop_id:
            continue
        first_index_by_crop_id[crop_id] = len(unique_row_indices)
        unique_row_indices.append(row_index)

    device = ground_embeddings.device
    unique_row_indices_tensor = torch.tensor(
        unique_row_indices,
        dtype=torch.long,
        device=device,
    )
    unique_aerial_embeddings = aerial_embeddings.index_select(
        0,
        unique_row_indices_tensor,
    )

    centers = torch.tensor(
        validation_data[
            ["center_map_pixel_line", "center_map_pixel_sample"]
        ].to_numpy(dtype="float32"),
        dtype=torch.float32,
        device=device,
    )
    if not torch.isfinite(centers).all():
        raise ValueError("Local validation crop centers must be finite.")
    unique_centers = centers.index_select(0, unique_row_indices_tensor)
    positive_indices = torch.tensor(
        [first_index_by_crop_id[crop_id] for crop_id in crop_ids],
        dtype=torch.long,
        device=device,
    )

    scores = score_embeddings(
        ground_embeddings=ground_embeddings,
        aerial_embeddings=unique_aerial_embeddings,
        loss_name=args.loss,
    )
    distances_m = torch.linalg.vector_norm(
        centers.unsqueeze(1) - unique_centers.unsqueeze(0),
        dim=2,
    ) * args.map_resolution_meters_per_pixel
    row_indices = torch.arange(scores.size(0), device=device)

    metrics = {}
    for radius_m in args.local_val_radii_m:
        prefix = radius_metric_prefix(radius_m)
        candidate_mask = distances_m <= radius_m
        candidate_counts = candidate_mask.sum(dim=1)
        positive_present = candidate_mask[row_indices, positive_indices]
        valid_queries = (
            positive_present
            & (candidate_counts >= args.local_val_min_candidates)
        )
        valid_count = int(valid_queries.sum().item())
        metrics[f"{prefix}_queries"] = valid_count
        if valid_count == 0:
            for metric_name in (
                "top1",
                "top5",
                "top10",
                "mrr",
                "mean_rank",
                "separation",
                "mean_candidates",
                "median_candidates",
            ):
                metrics[f"{prefix}_{metric_name}"] = float("nan")
            continue

        masked_scores = scores.masked_fill(~candidate_mask, float("-inf"))
        positive_scores = masked_scores[row_indices, positive_indices]
        ranks = 1 + (masked_scores > positive_scores.unsqueeze(1)).sum(dim=1)
        valid_ranks = ranks[valid_queries].float()
        valid_candidate_counts = candidate_counts[valid_queries].float()

        negative_mask = candidate_mask.clone()
        negative_mask[row_indices, positive_indices] = False
        valid_negative_mask = negative_mask & valid_queries.unsqueeze(1)
        positive_mean = positive_scores[valid_queries].mean()
        negative_mean = (
            scores[valid_negative_mask].mean()
            if valid_negative_mask.any()
            else torch.tensor(float("nan"), device=device)
        )

        metrics.update(
            {
                f"{prefix}_top1": (valid_ranks <= 1).float().mean().item(),
                f"{prefix}_top5": (valid_ranks <= 5).float().mean().item(),
                f"{prefix}_top10": (valid_ranks <= 10).float().mean().item(),
                f"{prefix}_mrr": (1.0 / valid_ranks).mean().item(),
                f"{prefix}_mean_rank": valid_ranks.mean().item(),
                f"{prefix}_separation": (positive_mean - negative_mean).item(),
                f"{prefix}_mean_candidates": valid_candidate_counts.mean().item(),
                f"{prefix}_median_candidates": valid_candidate_counts.median().item(),
            }
        )
    return metrics


@torch.no_grad()
def evaluate_local_measurement_model(
    model,
    loader,
    device: torch.device,
    args,
) -> dict[str, float]:
    """Evaluate PF-oriented local likelihood metrics on precomputed grids."""
    model.eval()
    metric_sums: dict[str, float] = defaultdict(float)
    total_queries = 0.0

    for batch in tqdm(loader, desc="Measure", leave=False):
        local_candidate_mask = batch["local_candidate_mask"].to(
            device=device,
            dtype=torch.bool,
        )
        if local_candidate_mask.size(1) <= 1 or not local_candidate_mask.any():
            continue
        ground_embeddings = model.forward_ground(batch["ground"].to(device))
        local_candidate_embeddings = forward_local_candidate_embeddings(
            model=model,
            local_candidate_aerial=batch["local_candidate_aerial"],
            local_candidate_mask=local_candidate_mask,
            device=device,
            chunk_size=args.local_candidate_batch_size,
        )
        local_candidate_distances_m = batch["local_candidate_distance_m"].to(
            device=device,
            dtype=torch.float32,
        )
        _, metrics, _ = local_soft_distribution_loss(
            ground_embeddings=ground_embeddings,
            local_candidate_embeddings=local_candidate_embeddings,
            local_candidate_distances_m=local_candidate_distances_m,
            local_candidate_mask=local_candidate_mask,
            target_sigma_m=args.local_target_sigma_m,
            temperature=args.local_temperature,
            positive_radius_m=args.geo_positive_radius_m,
            negative_radius_m=args.geo_negative_radius_m,
        )
        valid_queries = metrics.pop("valid_queries")
        if valid_queries <= 0:
            continue
        total_queries += valid_queries
        for key, value in metrics.items():
            if math.isfinite(value):
                metric_sums[key] += value * valid_queries

    if total_queries <= 0:
        return {
            "queries": 0.0,
            "expected_error_visual_m": float("nan"),
            "expected_error_uniform_m": float("nan"),
            "positive_mass": float("nan"),
            "uniform_positive_mass": float("nan"),
            "positive_negative_margin": float("nan"),
            "normalized_entropy": float("nan"),
            "top1_within_10m": float("nan"),
            "top5_within_10m": float("nan"),
            "top1_within_25m": float("nan"),
            "top5_within_25m": float("nan"),
        }

    return {
        "queries": total_queries,
        **{
            key: value / total_queries
            for key, value in metric_sums.items()
        },
    }


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    # Save config
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"Device: {device}")
    print(f"Backbone: {args.backbone}")
    print(f"Ground mode: {args.ground_mode}")
    if args.ground_mode == "multipatch":
        print(f"  Patches: {args.num_ground_patches}")
        print(f"  Top/Bottom ratio: {args.ground_patch_top}/{args.ground_patch_bottom}")
        print(f"  Patch aspect ratio: {args.ground_patch_aspect_ratio}")
    print(f"Loss: {args.loss} (alpha={args.alpha})")
    if args.loss == "geo_soft_triplet_cosine":
        print(
            "  Geo negative weighting: "
            f"ignore <= {args.geo_positive_radius_m:g} m, "
            f"full weight >= {args.geo_negative_radius_m:g} m"
        )
    if args.loss == "local_soft_distribution":
        print(
            "  Local target: "
            f"sigma={args.local_target_sigma_m:g} m, "
            f"temperature={args.local_temperature:g}, "
            f"aux_geo_weight={args.aux_geo_weight:g}"
        )
        print(
            "  Geo auxiliary weighting: "
            f"ignore <= {args.geo_positive_radius_m:g} m, "
            f"full weight >= {args.geo_negative_radius_m:g} m"
        )
    print(f"Hard negative weight: {args.hard_negative_weight}")
    print(f"Optimizer: {args.optimizer} (lr={args.lr})")
    print(f"Scheduler: {args.scheduler}")
    print(
        "Train augmentation: "
        f"{not args.disable_train_augmentation} ({args.augmentation_preset})"
    )
    print(f"Embedding dim: {args.embedding_dim}")
    print(f"Image size: {args.image_size}")
    print(f"Batch sampler: {args.batch_sampler}")
    print(
        "Local validation radii: "
        f"{', '.join(f'{radius:g}' for radius in args.local_val_radii_m)} m "
        f"(min candidates={args.local_val_min_candidates})"
    )
    if args.batch_sampler != "random":
        print(
            "  Local batches: "
            f"group={args.local_group_column}, "
            f"prob={args.local_batch_prob:.2f}, "
            f"min_poses={args.local_min_poses_per_group or args.batch_size}, "
            f"distance={args.local_min_distance_m:g}-"
            f"{args.local_max_distance_m:g} m"
        )
    if args.freeze_feature_extractor:
        print(
            "Freeze feature extractor: True "
            f"(unfreeze_last_blocks={args.unfreeze_last_blocks})"
        )

    # Datasets
    dataset_kwargs = dict(
        root_dir=args.root_dir,
        image_size=args.image_size,
        ground_mode=args.ground_mode,
        num_ground_patches=args.num_ground_patches,
        ground_patch_top=args.ground_patch_top,
        ground_patch_bottom=args.ground_patch_bottom,
        ground_patch_aspect_ratio=args.ground_patch_aspect_ratio,
        ground_patch_manifest=args.ground_patch_manifest,
        cache_manifest=args.cache_manifest,
    )

    train_dataset = PairCsvDataset(
        csv_file=args.train_csv,
        is_train=not args.disable_train_augmentation,
        augmentation_preset=args.augmentation_preset,
        **dataset_kwargs,
    )
    val_dataset = PairCsvDataset(
        csv_file=args.val_csv,
        is_train=False,
        augmentation_preset="basic",
        **dataset_kwargs,
    )
    if args.max_train_samples is not None:
        train_dataset.data = train_dataset.data.head(args.max_train_samples)
    if args.max_val_samples is not None:
        val_dataset.data = val_dataset.data.head(args.max_val_samples)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    if args.loss == "local_soft_distribution":
        required_local_columns = {
            "local_candidate_crop_relpaths",
            "local_candidate_distances_m",
        }
        for dataset_name, dataset in (("train", train_dataset), ("val", val_dataset)):
            missing_local_columns = required_local_columns.difference(
                dataset.data.columns
            )
            if missing_local_columns:
                raise ValueError(
                    f"{dataset_name} CSV is missing local candidate columns: "
                    f"{sorted(missing_local_columns)}"
                )

    if args.batch_sampler == "random":
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            drop_last=True,
        )
    else:
        train_batch_sampler = LocalSiteBatchSampler(
            data=train_dataset.data,
            batch_size=args.batch_size,
            mode=args.batch_sampler,
            local_batch_prob=args.local_batch_prob,
            group_column=args.local_group_column,
            min_distance_m=args.local_min_distance_m,
            max_distance_m=args.local_max_distance_m,
            min_poses_per_group=args.local_min_poses_per_group,
            map_resolution_meters_per_pixel=args.map_resolution_meters_per_pixel,
            drop_last=True,
            seed=args.seed,
        )
        print(
            "Local sampler: "
            f"{len(train_batch_sampler.local_groups)} local-capable groups, "
            f"{len(train_batch_sampler.global_pose_ids)} unique poses, "
            f"{len(train_batch_sampler)} batches/epoch"
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    # Model
    model = build_model(args).to(device)
    apply_freezing(model, args)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

    criterion = SoftTripletBiLoss(alpha=args.alpha).to(device)
    optimizer = make_optimizer(args, model)
    scheduler = make_scheduler(args, optimizer)
    best_val_loss = float("inf")
    best_val_top1 = 0.0
    primary_local_prefix = radius_metric_prefix(args.local_val_radii_m[0])
    primary_local_metric_key = f"{primary_local_prefix}_top1"
    best_val_local_top1 = 0.0
    best_val_measurement_error = float("inf")
    start_epoch = 0

    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both.")
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        print(f"Initialized model from {args.init_checkpoint}")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        best_val_top1 = checkpoint.get("best_val_top1", best_val_top1)
        best_val_local_top1 = checkpoint.get(
            "best_val_local_top1",
            best_val_local_top1,
        )
        best_val_measurement_error = checkpoint.get(
            "best_val_measurement_error",
            best_val_measurement_error,
        )
        start_epoch = checkpoint["epoch"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            args=args,
        )
        ground_embeddings, aerial_embeddings = collect_validation_embeddings(
            model=model,
            loader=val_loader,
            device=device,
        )
        val_metrics = evaluate_global_retrieval(
            criterion=criterion,
            ground_embeddings=ground_embeddings,
            aerial_embeddings=aerial_embeddings,
            args=args,
        )
        val_local_metrics = evaluate_local_validation_retrieval(
            validation_data=val_dataset.data,
            ground_embeddings=ground_embeddings,
            aerial_embeddings=aerial_embeddings,
            args=args,
        )
        val_measurement_metrics = {}
        if args.loss == "local_soft_distribution":
            val_measurement_metrics = evaluate_local_measurement_model(
                model=model,
                loader=val_loader,
                device=device,
                args=args,
            )
        current_lr = optimizer_base(optimizer).param_groups[0]["lr"]

        local_validation_summary = "".join(
            f"  val_local_top1_{radius_metric_prefix(radius)}="
            f"{val_local_metrics[f'{radius_metric_prefix(radius)}_top1']:.4f}"
            for radius in args.local_val_radii_m
        )
        measurement_summary = ""
        if val_measurement_metrics:
            measurement_summary = (
                f"  val_measurement_expected_error_visual_m="
                f"{val_measurement_metrics['expected_error_visual_m']:.3f}"
                f"  val_measurement_expected_error_uniform_m="
                f"{val_measurement_metrics['expected_error_uniform_m']:.3f}"
                f"  val_measurement_positive_mass="
                f"{val_measurement_metrics['positive_mass']:.4f}"
            )
        print(
            f"Epoch {epoch + 1}/{args.epochs}"
            f"  lr={current_lr:.2e}"
            f"  train_loss={train_metrics['loss']:.4f}"
            f"  train_top1={train_metrics['top1']:.4f}"
            f"  val_loss={val_metrics['loss']:.4f}"
            f"  val_top1={val_metrics['top1']:.4f}"
            f"  val_top5={val_metrics['top5']:.4f}"
            f"  val_top10={val_metrics.get('top10', 0):.4f}"
            f"  val_mrr={val_metrics.get('mrr', 0):.4f}"
            f"  val_sep={val_metrics['separation']:.4f}"
            f"{local_validation_summary}"
            f"{measurement_summary}"
        )

        upsert_metrics_row(
            output_dir / "metrics.csv",
            {
                "epoch": epoch + 1,
                "lr": current_lr,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
                **{
                    f"val_local_{key}": value
                    for key, value in val_local_metrics.items()
                },
                **{
                    f"val_measurement_{key}": value
                    for key, value in val_measurement_metrics.items()
                },
            },
        )

        is_best_loss = val_metrics["loss"] < best_val_loss
        is_best_top1 = val_metrics["top1"] > best_val_top1
        primary_local_top1 = val_local_metrics.get(primary_local_metric_key, float("nan"))
        is_best_local_top1 = (
            math.isfinite(primary_local_top1)
            and primary_local_top1 > best_val_local_top1
        )
        expected_error_visual = val_measurement_metrics.get(
            "expected_error_visual_m",
            float("nan"),
        )
        positive_mass = val_measurement_metrics.get("positive_mass", float("nan"))
        uniform_positive_mass = val_measurement_metrics.get(
            "uniform_positive_mass",
            float("nan"),
        )
        measurement_is_sane = (
            math.isfinite(positive_mass)
            and math.isfinite(uniform_positive_mass)
            and positive_mass > uniform_positive_mass
        )
        is_best_measurement = (
            math.isfinite(expected_error_visual)
            and measurement_is_sane
            and expected_error_visual < best_val_measurement_error
        )
        if is_best_loss:
            best_val_loss = val_metrics["loss"]
        if is_best_top1:
            best_val_top1 = val_metrics["top1"]
        if is_best_local_top1:
            best_val_local_top1 = primary_local_top1
        if is_best_measurement:
            best_val_measurement_error = expected_error_visual
        if scheduler is not None:
            scheduler.step()

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "val_local_metrics": val_local_metrics,
            "val_measurement_metrics": val_measurement_metrics,
            "best_val_loss": best_val_loss,
            "best_val_top1": best_val_top1,
            "best_val_local_top1": best_val_local_top1,
            "best_val_measurement_error": best_val_measurement_error,
            "primary_local_val_radius_m": args.local_val_radii_m[0],
            "args": vars(args),
        }
        save_checkpoint(checkpoint, output_dir / "last.pt")
        if args.save_every > 0 and (
            (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs
        ):
            save_checkpoint(checkpoint, output_dir / f"epoch_{epoch + 1:03d}.pt")
        if is_best_loss:
            save_checkpoint(checkpoint, output_dir / "best.pt")
        if is_best_top1:
            save_checkpoint(checkpoint, output_dir / "best_val_top1.pt")
        if is_best_local_top1:
            save_checkpoint(checkpoint, output_dir / "best_val_local_top1.pt")
        if is_best_measurement:
            save_checkpoint(checkpoint, output_dir / "best_val_measurement.pt")

    print(
        f"\nTraining complete. Best val_top1: {best_val_top1:.4f}; "
        f"best val_local_top1_{primary_local_prefix}: {best_val_local_top1:.4f}"
    )
    if args.loss == "local_soft_distribution":
        print(
            "Best val_measurement_expected_error_visual_m: "
            f"{best_val_measurement_error:.4f}"
        )
    print(f"Checkpoints saved in: {output_dir}")


if __name__ == "__main__":
    main()
