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
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from torchvision import transforms
from tqdm import tqdm


from MarsCVFP.dataset import ORRMCVLDDataset
from MarsCVFP.losses import masked_dense_cosine
from MarsCVFP.model import MCVN, DinoDenseEncoder
from MarsCVFP.pds import PdsRgbRaster, read_hirise_crop_upsampled


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=True)


def append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def encode_negatives(model: MCVN, negatives: torch.Tensor) -> torch.Tensor:
    batch, count, channels, height, width = negatives.shape
    flat = negatives.reshape(batch * count, channels, height, width)
    dense = model.forward_features(flat)["dense"]
    return dense.reshape(batch, count, *dense.shape[1:])


def score_candidates(
    rover_dense: torch.Tensor,
    positive_dense: torch.Tensor,
    negative_dense: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    positive_score = masked_dense_cosine(rover_dense, positive_dense, mask)
    negative_scores = [
        masked_dense_cosine(rover_dense, negative_dense[:, idx], mask)
        for idx in range(negative_dense.shape[1])
    ]
    return torch.cat([positive_score[:, None], torch.stack(negative_scores, dim=1)], dim=1)


class ORRHeatmapDataset(Dataset):
    """Lightweight dataset for local-grid likelihood training.

    Candidate HiRISE crops are generated in the training loop, not in workers, so
    we avoid materializing a full [B,K,3,H,W] tensor in CPU memory.
    """

    def __init__(
        self,
        csv_path: Path | str,
        image_size: int,
        train: bool,
        augmentation_preset: str = "safe",
        max_samples: int = 0,
    ) -> None:
        self.csv_path = Path(csv_path)
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        self.root = Path(".").resolve()
        self.image_size = int(image_size)
        self.train = bool(train)
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        if train and augmentation_preset == "safe":
            self.color_jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)
        elif train and augmentation_preset == "paper":
            self.color_jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25)
        elif augmentation_preset == "none" or not train:
            self.color_jitter = None
        else:
            raise ValueError("augmentation_preset must be one of: safe, paper, none")

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, path_text: str) -> Path:
        path = Path(path_text)
        return path if path.is_absolute() else self.root / path

    def _image_tensor(self, path_text: str) -> torch.Tensor:
        image = Image.open(self._resolve(path_text)).convert("RGB").resize((self.image_size, self.image_size))
        if self.color_jitter is not None:
            image = self.color_jitter(image)
        return self.normalize(TF.to_tensor(image))

    def _mask_tensor(self, path_text: str) -> torch.Tensor:
        mask = Image.open(self._resolve(path_text)).convert("L").resize(
            (self.image_size, self.image_size),
            Image.Resampling.NEAREST,
        )
        return (TF.to_tensor(mask) > 0.5).float()

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.rows[index]
        return {
            "rover": self._image_tensor(row["rover_dom_path"]),
            "mask": self._mask_tensor(row["valid_mask_path"]),
            "center_sample": torch.tensor(float(row["map_pixel_sample"]), dtype=torch.float32),
            "center_line": torch.tensor(float(row["map_pixel_line"]), dtype=torch.float32),
            "sample_id": row["sample_id"],
            "site": row["site"],
            "drive": row["drive"],
        }


def limit_dataset(dataset: Any, max_samples: int) -> Any:
    if max_samples > 0 and hasattr(dataset, "rows"):
        dataset.rows = dataset.rows[:max_samples]
    return dataset


def make_grid_offsets(radius_m: float, step_m: float) -> list[tuple[float, float]]:
    if radius_m <= 0:
        raise ValueError("--grid-radius-m must be > 0")
    if step_m <= 0:
        raise ValueError("--grid-step-m must be > 0")
    steps = int(math.floor(radius_m / step_m + 1e-6))
    values = [idx * step_m for idx in range(-steps, steps + 1)]
    return [(float(sample), float(line)) for line in values for sample in values]


def transform_hirise_array(array: np.ndarray, image_size: int, normalize: transforms.Normalize) -> torch.Tensor:
    image = Image.fromarray(array, mode="RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return normalize(TF.to_tensor(image))


def select_train_offsets(
    offsets: list[tuple[float, float]],
    sample_count: int,
    train: bool,
) -> list[tuple[float, float]]:
    if not train or sample_count <= 0 or sample_count >= len(offsets):
        return offsets
    center = min(offsets, key=lambda item: item[0] * item[0] + item[1] * item[1])
    others = [item for item in offsets if item != center]
    chosen = [center] + [others[idx] for idx in torch.randperm(len(others))[: max(0, sample_count - 1)].tolist()]
    return chosen


def local_grid_scores(
    model: MCVN,
    orbital: PdsRgbRaster,
    rover_dense: torch.Tensor,
    mask: torch.Tensor,
    center_samples: torch.Tensor,
    center_lines: torch.Tensor,
    offsets: list[tuple[float, float]],
    image_size: int,
    target_mpp: float,
    orbital_mpp: float,
    normalize: transforms.Normalize,
    candidate_batch_size: int,
    candidate_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = rover_dense.device
    batch_size = rover_dense.shape[0]
    if not offsets:
        raise ValueError("At least one grid offset is required.")
    offsets_tensor = torch.tensor(offsets, dtype=torch.float32, device=device)
    distances = torch.linalg.norm(offsets_tensor, dim=1)[None].expand(batch_size, -1)
    scores: list[torch.Tensor] = []
    offsets_per_chunk = max(1, int(candidate_batch_size) // max(1, batch_size))
    center_samples_cpu = center_samples.detach().cpu().tolist()
    center_lines_cpu = center_lines.detach().cpu().tolist()
    for start in range(0, len(offsets), offsets_per_chunk):
        chunk_offsets = offsets[start : start + offsets_per_chunk]
        candidate_tensors: list[torch.Tensor] = []
        for sample_idx in range(batch_size):
            center_sample = float(center_samples_cpu[sample_idx])
            center_line = float(center_lines_cpu[sample_idx])
            for offset_sample_m, offset_line_m in chunk_offsets:
                try:
                    crop = read_hirise_crop_upsampled(
                        orbital,
                        center_sample=center_sample + offset_sample_m / orbital_mpp,
                        center_line=center_line + offset_line_m / orbital_mpp,
                        output_size=image_size,
                        output_mpp=target_mpp,
                        source_mpp=orbital_mpp,
                    )
                except Exception:
                    crop = np.zeros((image_size, image_size, 3), dtype=np.uint8)
                candidate_tensors.append(transform_hirise_array(crop, image_size, normalize))
        candidates = torch.stack(candidate_tensors, dim=0).to(device, non_blocking=True)
        # The full heatmap loss compares many local candidates at once. Keeping
        # the autograd graph for every candidate crop is usually too expensive,
        # so by default the local HiRISE gallery is encoded without gradients and
        # the shared model is updated through the rover/query branch.
        with torch.set_grad_enabled(candidate_grad):
            candidate_dense = model.forward_features(candidates)["dense"]
        if not candidate_grad:
            candidate_dense = candidate_dense.detach()
        chunk_count = len(chunk_offsets)
        rover_rep = rover_dense[:, None].expand(batch_size, chunk_count, *rover_dense.shape[1:]).reshape(
            batch_size * chunk_count,
            *rover_dense.shape[1:],
        )
        mask_rep = mask[:, None].expand(batch_size, chunk_count, *mask.shape[1:]).reshape(
            batch_size * chunk_count,
            *mask.shape[1:],
        )
        chunk_scores = masked_dense_cosine(rover_rep, candidate_dense, mask_rep).reshape(batch_size, chunk_count)
        scores.append(chunk_scores)
    return torch.cat(scores, dim=1), distances


def supervised_loss_and_metrics(
    scores: torch.Tensor,
    negative_distances_m: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
    logits = scores / temperature
    loss = F.cross_entropy(logits, target)
    ranks = 1 + (scores[:, 1:] > scores[:, :1]).sum(dim=1).float()
    probs = F.softmax(logits, dim=1)
    distances = torch.cat([torch.zeros((scores.shape[0], 1), device=scores.device), negative_distances_m], dim=1)
    expected_error = (probs * distances).sum(dim=1)
    uniform_error = distances.mean(dim=1)
    metrics = {
        "loss": loss.detach(),
        "top1": (ranks == 1).float().mean().detach(),
        "mean_rank": ranks.mean().detach(),
        "pos_sim": scores[:, 0].mean().detach(),
        "best_neg_sim": scores[:, 1:].max(dim=1).values.mean().detach(),
        "mean_neg_sim": scores[:, 1:].mean().detach(),
        "gap": (scores[:, 0] - scores[:, 1:].max(dim=1).values).mean().detach(),
        "expected_error_m": expected_error.mean().detach(),
        "uniform_error_m": uniform_error.mean().detach(),
        "positive_mass": probs[:, 0].mean().detach(),
        "uniform_positive_mass": scores.new_tensor(1.0 / scores.shape[1]),
    }
    return loss, metrics


def local_heatmap_loss_and_metrics(
    scores: torch.Tensor,
    distances_m: torch.Tensor,
    temperature: float,
    target_sigma_m: float,
    expected_error_weight: float,
    rank_weight: float,
    rank_margin: float,
    rank_negative_radius_m: float,
    positive_radius_m: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    logits = scores / temperature
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    target = torch.exp(-(distances_m**2) / (2.0 * target_sigma_m**2))
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    distribution_loss = F.kl_div(log_probs, target, reduction="batchmean")
    expected_error = (probs * distances_m).sum(dim=1)
    expected_error_loss = expected_error.mean()
    center_indices = distances_m.argmin(dim=1)
    center_scores = scores.gather(1, center_indices[:, None]).squeeze(1)
    predicted_indices = scores.argmax(dim=1)
    top1_error = distances_m.gather(1, predicted_indices[:, None]).squeeze(1)
    far_mask = distances_m >= rank_negative_radius_m
    fallback_mask = distances_m > positive_radius_m
    far_mask = torch.where(far_mask.any(dim=1, keepdim=True), far_mask, fallback_mask)
    hard_neg_scores = scores.masked_fill(~far_mask, -1e6).max(dim=1).values
    rank_loss = F.relu(rank_margin - center_scores + hard_neg_scores).mean()
    loss = distribution_loss + expected_error_weight * expected_error_loss + rank_weight * rank_loss
    positive_mask = distances_m <= positive_radius_m
    positive_mass = (probs * positive_mask.float()).sum(dim=1)
    uniform_positive_mass = positive_mask.float().mean(dim=1)
    uniform_error = distances_m.mean(dim=1)
    entropy = -(probs * log_probs).sum(dim=1)
    normalized_entropy = entropy / math.log(scores.shape[1])
    metrics = {
        "loss": loss.detach(),
        "distribution_loss": distribution_loss.detach(),
        "expected_error_loss": expected_error_loss.detach(),
        "rank_loss": rank_loss.detach(),
        "top1": (predicted_indices == center_indices).float().mean().detach(),
        "mean_rank": (1 + (scores > center_scores[:, None]).sum(dim=1).float()).mean().detach(),
        "pos_sim": center_scores.mean().detach(),
        "best_neg_sim": hard_neg_scores.mean().detach(),
        "mean_neg_sim": scores.masked_fill(~fallback_mask, 0.0).sum(dim=1).div(fallback_mask.sum(dim=1).clamp_min(1)).mean().detach(),
        "gap": (center_scores - hard_neg_scores).mean().detach(),
        "expected_error_m": expected_error.mean().detach(),
        "top1_error_m": top1_error.mean().detach(),
        "uniform_error_m": uniform_error.mean().detach(),
        "positive_mass": positive_mass.mean().detach(),
        "uniform_positive_mass": uniform_positive_mass.mean().detach(),
        "normalized_entropy": normalized_entropy.mean().detach(),
        "top1_within_0_5m": (top1_error <= 0.5).float().mean().detach(),
        "top1_within_1m": (top1_error <= 1.0).float().mean().detach(),
        "top1_within_2m": (top1_error <= 2.0).float().mean().detach(),
        "top1_within_5m": (top1_error <= 5.0).float().mean().detach(),
    }
    return loss, metrics


def local_grid_ce_loss_and_metrics(
    scores: torch.Tensor,
    distances_m: torch.Tensor,
    temperature: float,
    positive_radius_m: float,
    rank_negative_radius_m: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    center_indices = distances_m.argmin(dim=1)
    logits = scores / temperature
    loss = F.cross_entropy(logits, center_indices)
    log_probs = F.log_softmax(logits, dim=1)
    probs = log_probs.exp()
    predicted_indices = scores.argmax(dim=1)
    top1_error = distances_m.gather(1, predicted_indices[:, None]).squeeze(1)
    center_scores = scores.gather(1, center_indices[:, None]).squeeze(1)
    positive_mask = distances_m <= positive_radius_m
    far_mask = distances_m >= rank_negative_radius_m
    fallback_mask = distances_m > positive_radius_m
    far_mask = torch.where(far_mask.any(dim=1, keepdim=True), far_mask, fallback_mask)
    hard_neg_scores = scores.masked_fill(~far_mask, -1e6).max(dim=1).values
    expected_error = (probs * distances_m).sum(dim=1)
    uniform_error = distances_m.mean(dim=1)
    positive_mass = (probs * positive_mask.float()).sum(dim=1)
    uniform_positive_mass = positive_mask.float().mean(dim=1)
    entropy = -(probs * log_probs).sum(dim=1)
    normalized_entropy = entropy / math.log(scores.shape[1])
    metric_zero = loss.new_tensor(0.0)
    metrics = {
        "loss": loss.detach(),
        "distribution_loss": loss.detach(),
        "expected_error_loss": expected_error.mean().detach(),
        "rank_loss": metric_zero.detach(),
        "top1": (predicted_indices == center_indices).float().mean().detach(),
        "mean_rank": (1 + (scores > center_scores[:, None]).sum(dim=1).float()).mean().detach(),
        "pos_sim": center_scores.mean().detach(),
        "best_neg_sim": hard_neg_scores.mean().detach(),
        "mean_neg_sim": scores.masked_fill(~fallback_mask, 0.0).sum(dim=1).div(fallback_mask.sum(dim=1).clamp_min(1)).mean().detach(),
        "gap": (center_scores - hard_neg_scores).mean().detach(),
        "expected_error_m": expected_error.mean().detach(),
        "top1_error_m": top1_error.mean().detach(),
        "uniform_error_m": uniform_error.mean().detach(),
        "positive_mass": positive_mass.mean().detach(),
        "uniform_positive_mass": uniform_positive_mass.mean().detach(),
        "normalized_entropy": normalized_entropy.mean().detach(),
        "top1_within_0_5m": (top1_error <= 0.5).float().mean().detach(),
        "top1_within_1m": (top1_error <= 1.0).float().mean().detach(),
        "top1_within_2m": (top1_error <= 2.0).float().mean().detach(),
        "top1_within_5m": (top1_error <= 5.0).float().mean().detach(),
    }
    return loss, metrics


def run_epoch(
    model: MCVN,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    temperature: float,
    amp_enabled: bool,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    totals = {
        "loss": 0.0,
        "top1": 0.0,
        "mean_rank": 0.0,
        "pos_sim": 0.0,
        "best_neg_sim": 0.0,
        "mean_neg_sim": 0.0,
        "gap": 0.0,
        "expected_error_m": 0.0,
        "uniform_error_m": 0.0,
        "positive_mass": 0.0,
        "uniform_positive_mass": 0.0,
    }
    count = 0
    for batch in tqdm(loader, desc="Train" if train else "Eval", leave=False):
        rover = batch["rover"].to(device, non_blocking=True)
        positive = batch["positive"].to(device, non_blocking=True)
        negatives = batch["negatives"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        negative_distances_m = batch["negative_distances_m"].to(device, non_blocking=True).float()
        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                rover_dense = model.forward_features(rover)["dense"]
                positive_dense = model.forward_features(positive)["dense"]
                negative_dense = encode_negatives(model, negatives)
                scores = score_candidates(rover_dense, positive_dense, negative_dense, mask)
                loss, metrics = supervised_loss_and_metrics(scores, negative_distances_m, temperature)
            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        batch_size = rover.shape[0]
        count += batch_size
        for key in totals:
            totals[key] += float(metrics[key].detach().item()) * batch_size
    return {key: value / max(1, count) for key, value in totals.items()}


def run_epoch_grid(
    model: MCVN,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    temperature: float,
    amp_enabled: bool,
    orbital: PdsRgbRaster,
    offsets: list[tuple[float, float]],
    args: argparse.Namespace,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    train = optimizer is not None
    model.train(train)
    metric_keys = [
        "loss",
        "distribution_loss",
        "expected_error_loss",
        "rank_loss",
        "top1",
        "mean_rank",
        "pos_sim",
        "best_neg_sim",
        "mean_neg_sim",
        "gap",
        "expected_error_m",
        "top1_error_m",
        "uniform_error_m",
        "positive_mass",
        "uniform_positive_mass",
        "normalized_entropy",
        "top1_within_0_5m",
        "top1_within_1m",
        "top1_within_2m",
        "top1_within_5m",
    ]
    totals = {key: 0.0 for key in metric_keys}
    count = 0
    normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    for batch in tqdm(loader, desc="Train" if train else "Eval", leave=False):
        rover = batch["rover"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        center_samples = batch["center_sample"].float()
        center_lines = batch["center_line"].float()
        batch_offsets = select_train_offsets(offsets, args.train_grid_sample_count, train)
        candidate_grad = train and bool(args.train_candidate_grad)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                rover_dense = model.forward_features(rover)["dense"]
                scores, distances_m = local_grid_scores(
                    model,
                    orbital,
                    rover_dense,
                    mask,
                    center_samples,
                    center_lines,
                    batch_offsets,
                    args.image_size,
                    args.target_mpp,
                    args.orbital_mpp,
                    normalize,
                    args.grid_candidate_batch_size,
                    candidate_grad,
                )
                if args.loss_mode == "local_ce":
                    loss, metrics = local_grid_ce_loss_and_metrics(
                        scores,
                        distances_m,
                        temperature,
                        args.positive_radius_m,
                        args.rank_negative_radius_m,
                    )
                else:
                    loss, metrics = local_heatmap_loss_and_metrics(
                        scores,
                        distances_m,
                        temperature,
                        args.target_sigma_m,
                        args.expected_error_weight,
                        args.rank_weight,
                        args.rank_margin,
                        args.rank_negative_radius_m,
                        args.positive_radius_m,
                    )
            if train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        batch_size = rover.shape[0]
        count += batch_size
        for key in totals:
            totals[key] += float(metrics[key].detach().item()) * batch_size
    return {key: value / max(1, count) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: MCVN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    args: argparse.Namespace,
    epoch: int,
    best_val_loss: float,
    best_val_top1: float,
    best_val_error: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "student": model.state_dict(),
            "teacher": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_val_top1": best_val_top1,
            "best_val_error": best_val_error,
            "args": vars(args),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    device: torch.device,
    model: MCVN,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
) -> tuple[int, float, float, float]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("student") or checkpoint.get("teacher")
    model.load_state_dict(state)
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    return (
        int(checkpoint.get("epoch", 0)) + 1,
        float(checkpoint.get("best_val_loss", float("inf"))),
        float(checkpoint.get("best_val_top1", -float("inf"))),
        float(checkpoint.get("best_val_error", float("inf"))),
    )


def load_model_weights(path: Path, device: torch.device, model: MCVN) -> None:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("student") or checkpoint.get("teacher") or checkpoint
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"Warning: missing keys while loading init checkpoint: {len(missing)}")
    if unexpected:
        print(f"Warning: unexpected keys while loading init checkpoint: {len(unexpected)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a separate supervised ORR local positive-vs-negatives baseline.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("log/orr_local_supervised_mcvn_s"))
    parser.add_argument("--model", choices=["mcvn_b", "mcvn_s", "mcvn_tiny", "dinov2_s"], default="mcvn_s")
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--pretrained-vit", action="store_true")
    parser.add_argument("--drop-path-rate", type=float, default=0.0, help="ViT stochastic depth rate (regularizer; 0 disables).")
    parser.add_argument("--freeze-vit-blocks", type=int, default=0, help="Freeze the ViT stem and the first N transformer blocks (anti-overfit).")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--loss-mode", choices=["ce", "local_heatmap", "local_ce"], default="ce")
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--grid-radius-m", type=float, default=10.0)
    parser.add_argument("--grid-step-m", type=float, default=2.0)
    parser.add_argument("--grid-candidate-batch-size", type=int, default=128)
    parser.add_argument(
        "--train-candidate-grad",
        action="store_true",
        help="Also backpropagate through local HiRISE candidate crops. Use with local_ce and a small train grid; much heavier for full heatmaps.",
    )
    parser.add_argument("--train-grid-sample-count", type=int, default=0, help="Random candidate subset per train sample; 0 uses the full grid.")
    parser.add_argument("--target-sigma-m", type=float, default=2.0)
    parser.add_argument("--expected-error-weight", type=float, default=0.1)
    parser.add_argument("--rank-weight", type=float, default=0.25)
    parser.add_argument("--rank-margin", type=float, default=0.05)
    parser.add_argument("--rank-negative-radius-m", type=float, default=5.0)
    parser.add_argument("--positive-radius-m", type=float, default=1.0)
    parser.add_argument("--augmentation-preset", choices=["safe", "paper", "none"], default="safe")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Load only model weights from a checkpoint and start a fresh optimizer/scheduler.",
    )
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Loss mode: {args.loss_mode}")
    print(f"Temperature: {args.temperature}")
    if args.loss_mode in {"local_heatmap", "local_ce"}:
        grid_count = len(make_grid_offsets(args.grid_radius_m, args.grid_step_m))
        print(
            "Local grid: "
            f"grid={grid_count} candidates radius={args.grid_radius_m:g}m step={args.grid_step_m:g}m "
            f"sigma={args.target_sigma_m:g}m exp_w={args.expected_error_weight:g} "
            f"rank_w={args.rank_weight:g} candidate_grad={args.train_candidate_grad}"
        )
    print(f"Augmentation: {args.augmentation_preset}")
    print(f"AMP: {amp_enabled}")

    if args.loss_mode in {"local_heatmap", "local_ce"}:
        train_ds = ORRHeatmapDataset(
            args.train_csv,
            image_size=args.image_size,
            train=True,
            augmentation_preset=args.augmentation_preset,
            max_samples=args.max_train_samples,
        )
        val_ds = ORRHeatmapDataset(
            args.val_csv,
            image_size=args.image_size,
            train=False,
            max_samples=args.max_val_samples,
        )
        orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
        offsets = make_grid_offsets(args.grid_radius_m, args.grid_step_m)
    else:
        train_ds = limit_dataset(
            ORRMCVLDDataset(args.train_csv, image_size=args.image_size, train=True, augmentation_preset=args.augmentation_preset),
            args.max_train_samples,
        )
        val_ds = limit_dataset(ORRMCVLDDataset(args.val_csv, image_size=args.image_size, train=False), args.max_val_samples)
        orbital = None
        offsets = []
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    if args.model == "dinov2_s":
        if args.image_size % 14 != 0:
            raise ValueError("dinov2_s uses patch14: pass an --image-size divisible by 14 (e.g. 392).")
        model = DinoDenseEncoder(image_size=args.image_size, pretrained=args.pretrained_vit).to(device)
    else:
        model = MCVN(
            model=args.model,
            image_size=args.image_size,
            pretrained_vit=args.pretrained_vit,
            drop_path_rate=args.drop_path_rate,
        ).to(device)
        if args.freeze_vit_blocks > 0:
            model.freeze_vit_blocks(args.freeze_vit_blocks)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"Trainable params: {sum(p.numel() for p in trainable_params):,} | "
        f"Frozen: {frozen_count:,} | drop_path={args.drop_path_rate} "
        f"freeze_vit_blocks={args.freeze_vit_blocks}"
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)

    best_val_loss = float("inf")
    best_val_top1 = -float("inf")
    best_val_error = float("inf")
    start_epoch = 1
    if args.resume is not None:
        if args.init_checkpoint is not None:
            raise ValueError("--resume and --init-checkpoint are mutually exclusive.")
        start_epoch, best_val_loss, best_val_top1, best_val_error = load_checkpoint(
            args.resume, device, model, optimizer, scheduler, scaler
        )
        print(f"Resumed from {args.resume} at epoch {start_epoch - 1}")
    elif args.init_checkpoint is not None:
        load_model_weights(args.init_checkpoint, device, model)
        print(f"Initialized model weights from {args.init_checkpoint}")

    history_path = args.output_dir / "history.csv"
    write_json(
        args.output_dir / "run_config.json",
        {
            "args": vars(args),
            "device": str(device),
            "amp_enabled": amp_enabled,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "train_batches": len(train_loader),
            "val_batches": len(val_loader),
        },
    )

    for epoch in range(start_epoch, args.epochs + 1):
        if args.loss_mode in {"local_heatmap", "local_ce"}:
            assert orbital is not None
            train_metrics = run_epoch_grid(
                model, train_loader, device, optimizer, args.temperature, amp_enabled, orbital, offsets, args, scaler
            )
            val_metrics = run_epoch_grid(
                model, val_loader, device, None, args.temperature, amp_enabled, orbital, offsets, args
            )
        else:
            train_metrics = run_epoch(model, train_loader, device, optimizer, args.temperature, amp_enabled, scaler)
            val_metrics = run_epoch(model, val_loader, device, None, args.temperature, amp_enabled)
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        append_history(history_path, row)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"loss={train_metrics['loss']:.4f} top1={train_metrics['top1']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.4f} "
            f"val_rank={val_metrics['mean_rank']:.3f} val_err={val_metrics['expected_error_m']:.3f}m "
            f"val_top1_err={val_metrics.get('top1_error_m', val_metrics['expected_error_m']):.3f}m "
            f"val_gap={val_metrics['gap']:+.4f}"
        )

        is_best_loss = val_metrics["loss"] < best_val_loss
        is_best_top1 = val_metrics["top1"] > best_val_top1
        is_best_error = (
            val_metrics["expected_error_m"] < best_val_error
            and val_metrics["positive_mass"] > val_metrics["uniform_positive_mass"]
        )
        if is_best_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(args.output_dir / "best.pt", model, optimizer, scheduler, scaler, args, epoch, best_val_loss, best_val_top1, best_val_error)
        if is_best_top1:
            best_val_top1 = val_metrics["top1"]
            save_checkpoint(args.output_dir / "best_top1.pt", model, optimizer, scheduler, scaler, args, epoch, best_val_loss, best_val_top1, best_val_error)
        if is_best_error:
            best_val_error = val_metrics["expected_error_m"]
            save_checkpoint(args.output_dir / "best_measurement.pt", model, optimizer, scheduler, scaler, args, epoch, best_val_loss, best_val_top1, best_val_error)
        save_checkpoint(args.output_dir / "last.pt", model, optimizer, scheduler, scaler, args, epoch, best_val_loss, best_val_top1, best_val_error)
        write_json(
            args.output_dir / "summary.json",
            {
                "status": "running" if epoch < args.epochs else "completed",
                "epoch": epoch,
                "epochs": args.epochs,
                "best_val_loss": best_val_loss,
                "best_val_top1": best_val_top1,
                "best_val_error": best_val_error,
                "latest": row,
                "checkpoints": {
                    "last": str(args.output_dir / "last.pt"),
                    "best": str(args.output_dir / "best.pt"),
                    "best_top1": str(args.output_dir / "best_top1.pt"),
                    "best_measurement": str(args.output_dir / "best_measurement.pt"),
                },
                "history_csv": str(history_path),
            },
        )
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
