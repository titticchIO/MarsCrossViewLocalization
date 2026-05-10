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
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


from MarsCVFP.dataset import ORRMCVLDDataset
from MarsCVFP.losses import MarsCVFPLoss, masked_dense_cosine
from MarsCVFP.model import MCVN, MarsCVFPHead


def set_requires_grad(module: nn.Module, value: bool) -> None:
    for param in module.parameters():
        param.requires_grad = value


@torch.no_grad()
def ema_update(student: nn.Module, teacher: nn.Module, momentum: float) -> None:
    for student_param, teacher_param in zip(student.parameters(), teacher.parameters()):
        teacher_param.data.mul_(momentum).add_(student_param.data, alpha=1.0 - momentum)


def encode_negatives(model: MCVN, negatives: torch.Tensor) -> torch.Tensor:
    batch, count, channels, height, width = negatives.shape
    flat = negatives.reshape(batch * count, channels, height, width)
    dense = model.forward_features(flat)["dense"]
    return dense.reshape(batch, count, *dense.shape[1:])


def encode_crop_logits(model: MCVN, head: MarsCVFPHead, views: torch.Tensor) -> torch.Tensor:
    batch, count, channels, height, width = views.shape
    flat = views.reshape(batch * count, channels, height, width)
    features = model.forward_features(flat)
    logits = head(features["pooled"])
    return logits.reshape(batch, count, -1)


def make_patch_mask(
    batch: int,
    grid_hw: tuple[int, int],
    ratio: float,
    device: torch.device,
    valid_patch_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    height, width = grid_hw
    random_mask = torch.rand(batch, height, width, device=device) < ratio
    if valid_patch_mask is not None:
        valid_patch_mask = valid_patch_mask.to(device=device, dtype=torch.bool)
        random_mask &= valid_patch_mask
    mask = random_mask
    if ratio > 0 and not mask.any(dim=(1, 2)).all():
        missing_indices = torch.nonzero(~mask.any(dim=(1, 2)), as_tuple=False).flatten()
        for sample_idx in missing_indices.tolist():
            if valid_patch_mask is not None and valid_patch_mask[sample_idx].any():
                candidates = torch.nonzero(valid_patch_mask[sample_idx], as_tuple=False)
                chosen = candidates[torch.randint(0, candidates.shape[0], (1,), device=device).item()]
                mask[sample_idx, chosen[0], chosen[1]] = True
            else:
                y = torch.randint(0, height, (1,), device=device).item()
                x = torch.randint(0, width, (1,), device=device).item()
                mask[sample_idx, y, x] = True
    return mask


def apply_patch_mask(images: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
    pixel_mask = torch.nn.functional.interpolate(
        patch_mask[:, None].float(),
        size=images.shape[-2:],
        mode="nearest",
    ).bool()
    normalized_black = images.new_tensor((-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225)).view(1, 3, 1, 1)
    return torch.where(pixel_mask, normalized_black, images)


def project_masked_patches(head: MarsCVFPHead, dense: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
    patches = dense.permute(0, 2, 3, 1)[patch_mask]
    if patches.numel() == 0:
        return dense.new_zeros((0, head.net[-1].out_features))
    return head(patches)


def parse_negative_distances(batch: dict[str, Any], device: torch.device, neg_count: int) -> torch.Tensor:
    values = batch.get("negative_distances_m")
    if values is None:
        return torch.ones((int(batch["rover"].shape[0]), neg_count), device=device)
    return values.to(device=device, dtype=torch.float32)


def measurement_metrics(
    rover_dense: torch.Tensor,
    positive_dense: torch.Tensor,
    negative_dense: torch.Tensor,
    mask: torch.Tensor,
    negative_distances_m: torch.Tensor,
    temperature: float,
) -> dict[str, torch.Tensor]:
    pos_score = masked_dense_cosine(rover_dense, positive_dense, mask)
    neg_scores = [
        masked_dense_cosine(rover_dense, negative_dense[:, idx], mask)
        for idx in range(negative_dense.shape[1])
    ]
    scores = torch.cat([pos_score[:, None], torch.stack(neg_scores, dim=1)], dim=1)
    distances = torch.cat([torch.zeros_like(pos_score[:, None]), negative_distances_m], dim=1)
    probs = torch.softmax(scores / temperature, dim=1)
    expected_error = (probs * distances).sum(dim=1)
    uniform_expected = distances.mean(dim=1)
    top1 = (scores.argmax(dim=1) == 0).float()
    return {
        "measurement_expected_error_m": expected_error.mean().detach(),
        "measurement_uniform_error_m": uniform_expected.mean().detach(),
        "measurement_positive_mass": probs[:, 0].mean().detach(),
        "measurement_uniform_positive_mass": scores.new_tensor(1.0 / scores.shape[1]),
        "measurement_top1": top1.mean().detach(),
    }


def append_history(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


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


def run_epoch(
    student: MCVN,
    teacher: MCVN,
    student_head: MarsCVFPHead,
    teacher_head: MarsCVFPHead,
    criterion: MarsCVFPLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    ema_momentum: float,
    amp_enabled: bool,
    ibot_mask_ratio: float,
    measurement_temperature: float,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    train = optimizer is not None
    student.train(train)
    student_head.train(train)
    teacher.eval()
    teacher_head.eval()
    totals = {
        "loss": 0.0,
        "raw_loss": 0.0,
        "cf_loss": 0.0,
        "multicrop_loss": 0.0,
        "ibot_loss": 0.0,
        "koleo_loss": 0.0,
        "cross_view_loss": 0.0,
        "pos_sim": 0.0,
        "neg_sim": 0.0,
        "measurement_expected_error_m": 0.0,
        "measurement_uniform_error_m": 0.0,
        "measurement_positive_mass": 0.0,
        "measurement_uniform_positive_mass": 0.0,
        "measurement_top1": 0.0,
    }
    count = 0
    for batch in tqdm(loader, desc="Train" if train else "Eval", leave=False):
        rover = batch["rover"].to(device, non_blocking=True)
        positive = batch["positive"].to(device, non_blocking=True)
        negatives = batch["negatives"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                student_rover = student.forward_features(rover)
                student_positive = student.forward_features(positive)
                student_negative_dense = encode_negatives(student, negatives)
                student_rover_logits = student_head(student_rover["pooled"])
                student_positive_logits = student_head(student_positive["pooled"])
                student_crop_logits = None
                teacher_crop_logits = None
                if "rover_global_views" in batch:
                    rover_global = batch["rover_global_views"].to(device, non_blocking=True)
                    rover_local = batch["rover_local_views"].to(device, non_blocking=True)
                    positive_global = batch["positive_global_views"].to(device, non_blocking=True)
                    positive_local = batch["positive_local_views"].to(device, non_blocking=True)
                    student_views = torch.cat(
                        [
                            torch.cat([rover_global, rover_local], dim=1),
                            torch.cat([positive_global, positive_local], dim=1),
                        ],
                        dim=0,
                    )
                    teacher_views = torch.cat([rover_global, positive_global], dim=0)
                    student_crop_logits = encode_crop_logits(student, student_head, student_views)
                with torch.no_grad():
                    teacher_rover = teacher.forward_features(rover)
                    teacher_positive = teacher.forward_features(positive)
                    teacher_rover_logits = teacher_head(teacher_rover["pooled"])
                    teacher_positive_logits = teacher_head(teacher_positive["pooled"])
                    if "rover_global_views" in batch:
                        teacher_crop_logits = encode_crop_logits(teacher, teacher_head, teacher_views)
                student_patch_logits = None
                teacher_patch_logits = None
                if train and ibot_mask_ratio > 0:
                    clean_images = torch.cat([rover, positive], dim=0)
                    clean_teacher_dense = torch.cat([teacher_rover["dense"], teacher_positive["dense"]], dim=0)
                    valid_patch = torch.nn.functional.interpolate(
                        mask.float(),
                        size=(clean_teacher_dense.shape[-2], clean_teacher_dense.shape[-1]),
                        mode="area",
                    )[:, 0] > 0.25
                    valid_patch = torch.cat([valid_patch, valid_patch], dim=0)
                    patch_mask = make_patch_mask(
                        clean_images.shape[0],
                        (clean_teacher_dense.shape[-2], clean_teacher_dense.shape[-1]),
                        ibot_mask_ratio,
                        device,
                        valid_patch_mask=valid_patch,
                    )
                    masked_images = apply_patch_mask(clean_images, patch_mask)
                    masked_student = student.forward_features(masked_images)
                    student_patch_logits = project_masked_patches(student_head, masked_student["dense"], patch_mask)
                    with torch.no_grad():
                        teacher_patch_logits = project_masked_patches(teacher_head, clean_teacher_dense, patch_mask)
                loss_dict = criterion(
                    student_rover=student_rover,
                    student_positive=student_positive,
                    student_negatives_dense=student_negative_dense,
                    teacher_rover_logits=teacher_rover_logits,
                    teacher_positive_logits=teacher_positive_logits,
                    student_rover_logits=student_rover_logits,
                    student_positive_logits=student_positive_logits,
                    mask=mask,
                    student_crop_logits=student_crop_logits,
                    teacher_crop_logits=teacher_crop_logits,
                    student_patch_logits=student_patch_logits,
                    teacher_patch_logits=teacher_patch_logits,
                    teacher_rover_dense=teacher_rover["dense"],
                    teacher_positive_dense=teacher_positive["dense"],
                    update_center=train,
                )
                negative_distances_m = parse_negative_distances(batch, device, student_negative_dense.shape[1])
                measure_dict = measurement_metrics(
                    student_rover["dense"],
                    student_positive["dense"],
                    student_negative_dense,
                    mask,
                    negative_distances_m,
                    measurement_temperature,
                )
                loss = loss_dict["loss"]
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                ema_update(student, teacher, ema_momentum)
                ema_update(student_head, teacher_head, ema_momentum)
        batch_size = rover.shape[0]
        count += batch_size
        for key in totals:
            source = measure_dict if key in measure_dict else loss_dict
            totals[key] += float(source[key].detach().item()) * batch_size
    return {key: value / max(1, count) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    student: MCVN,
    teacher: MCVN,
    student_head: MarsCVFPHead,
    teacher_head: MarsCVFPHead,
    criterion: MarsCVFPLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    args: argparse.Namespace,
    epoch: int,
    best_val_loss: float,
    best_val_gap: float,
    best_measurement_error: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "student": student.state_dict(),
            "teacher": teacher.state_dict(),
            "student_head": student_head.state_dict(),
            "teacher_head": teacher_head.state_dict(),
            "criterion": criterion.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "best_val_gap": best_val_gap,
            "best_measurement_error": best_measurement_error,
            "args": vars(args),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    device: torch.device,
    student: MCVN,
    teacher: MCVN,
    student_head: MarsCVFPHead,
    teacher_head: MarsCVFPHead,
    criterion: MarsCVFPLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
) -> tuple[int, float, float, float]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    student.load_state_dict(checkpoint["student"])
    teacher.load_state_dict(checkpoint.get("teacher", checkpoint["student"]))
    student_head.load_state_dict(checkpoint["student_head"])
    teacher_head.load_state_dict(checkpoint.get("teacher_head", checkpoint["student_head"]))
    if "criterion" in checkpoint:
        criterion.load_state_dict(checkpoint["criterion"])
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    else:
        for _ in range(int(checkpoint.get("epoch", 0))):
            scheduler.step()
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
    best_val_gap = float(checkpoint.get("best_val_gap", -float("inf")))
    best_measurement_error = float(checkpoint.get("best_measurement_error", float("inf")))
    return start_epoch, best_val_loss, best_val_gap, best_measurement_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MarsCVFP/MCVN on ORR MCVLD samples.")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("log/marscvfp_mcvn_b"))
    parser.add_argument("--model", choices=["mcvn_b", "mcvn_s", "mcvn_tiny"], default="mcvn_b")
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--pretrained-vit", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--ema-momentum", type=float, default=0.996)
    parser.add_argument("--cf-weight", type=float, default=0.5)
    parser.add_argument("--cf-temperature", type=float, default=0.1)
    parser.add_argument("--cf-kl-weight", type=float, default=1.0)
    parser.add_argument("--head-out-dim", type=int, default=4096)
    parser.add_argument("--resume", type=Path, default=None, help="Resume from a last.pt/best.pt checkpoint.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision.")
    parser.add_argument("--val-every", type=int, default=1, help="Run validation every N epochs.")
    parser.add_argument("--augmentation-preset", choices=["safe", "paper", "none"], default="safe")
    parser.add_argument("--paper-preset", action="store_true", help="Use paper-style defaults for augmentation and loss weight.")
    parser.add_argument("--paper-multicrop", action="store_true", help="Use DINO/iBOT-style global and local crops during training.")
    parser.add_argument("--global-crops", type=int, default=2)
    parser.add_argument("--local-crops", type=int, default=6)
    parser.add_argument("--ibot-mask-ratio", type=float, default=0.0)
    parser.add_argument("--ibot-weight", type=float, default=1.0)
    parser.add_argument("--koleo-weight", type=float, default=0.1)
    parser.add_argument("--cross-view-weight", type=float, default=0.5)
    parser.add_argument("--measurement-temperature", type=float, default=0.1)
    args = parser.parse_args()
    if args.val_every < 1:
        raise ValueError("--val-every must be >= 1")
    if args.paper_preset:
        if args.augmentation_preset == "safe":
            args.augmentation_preset = "paper"
        if args.cf_weight == 0.5:
            args.cf_weight = 0.5
        args.paper_multicrop = True
        if args.ibot_mask_ratio == 0.0:
            args.ibot_mask_ratio = 0.4
    if not 0.0 <= args.ibot_mask_ratio < 1.0:
        raise ValueError("--ibot-mask-ratio must be in [0, 1).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(args.amp and device.type == "cuda")
    print(f"Device: {device}")
    print(f"Model: {args.model}")
    print(f"Image size: {args.image_size}")
    print(f"Loss: L_raw + {args.cf_weight} * L_CF")
    print(f"AMP: {amp_enabled}")
    print(f"Validation every: {args.val_every} epoch(s)")
    print(f"Augmentation: {args.augmentation_preset}")
    print(f"Paper multicrop: {args.paper_multicrop} (global={args.global_crops}, local={args.local_crops})")
    print(f"iBOT mask ratio: {args.ibot_mask_ratio}")
    print(f"Cross-view DINO weight: {args.cross_view_weight}")
    print(f"Measurement temperature: {args.measurement_temperature}")

    train_ds = ORRMCVLDDataset(
        args.train_csv,
        image_size=args.image_size,
        train=True,
        augmentation_preset=args.augmentation_preset,
        use_multicrop=args.paper_multicrop,
        global_crops=args.global_crops,
        local_crops=args.local_crops,
    )
    val_ds = ORRMCVLDDataset(args.val_csv, image_size=args.image_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    student = MCVN(model=args.model, image_size=args.image_size, pretrained_vit=args.pretrained_vit).to(device)
    teacher = MCVN(model=args.model, image_size=args.image_size, pretrained_vit=False).to(device)
    teacher.load_state_dict(student.state_dict())
    student_head = MarsCVFPHead(student.feature_dim, out_dim=args.head_out_dim).to(device)
    teacher_head = MarsCVFPHead(student.feature_dim, out_dim=args.head_out_dim).to(device)
    teacher_head.load_state_dict(student_head.state_dict())
    set_requires_grad(teacher, False)
    set_requires_grad(teacher_head, False)

    criterion = MarsCVFPLoss(
        cf_weight=args.cf_weight,
        cf_temperature=args.cf_temperature,
        cf_kl_weight=args.cf_kl_weight,
        out_dim=args.head_out_dim,
        ibot_weight=args.ibot_weight,
        koleo_weight=args.koleo_weight,
        cross_view_weight=args.cross_view_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(student.parameters()) + list(student_head.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)
    best_val_loss = float("inf")
    best_val_gap = -float("inf")
    best_measurement_error = float("inf")
    start_epoch = 1
    if args.resume is not None:
        start_epoch, best_val_loss, best_val_gap, best_measurement_error = load_checkpoint(
            args.resume,
            device,
            student,
            teacher,
            student_head,
            teacher_head,
            criterion,
            optimizer,
            scheduler,
            scaler,
        )
        print(f"Resumed from {args.resume} at epoch {start_epoch - 1}")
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
            "model_feature_dim": student.feature_dim,
        },
    )

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            student,
            teacher,
            student_head,
            teacher_head,
            criterion,
            train_loader,
            device,
            optimizer,
            args.ema_momentum,
            amp_enabled,
            args.ibot_mask_ratio,
            args.measurement_temperature,
            scaler,
        )
        should_validate = epoch % args.val_every == 0 or epoch == args.epochs
        val_metrics = None
        if should_validate:
            val_metrics = run_epoch(
                student,
                teacher,
                student_head,
                teacher_head,
                criterion,
                val_loader,
                device,
                None,
                args.ema_momentum,
                amp_enabled,
                0.0,
                args.measurement_temperature,
            )
        scheduler.step()
        metric_keys = (
            "loss",
            "raw_loss",
            "cf_loss",
            "multicrop_loss",
            "ibot_loss",
            "koleo_loss",
            "cross_view_loss",
            "pos_sim",
            "neg_sim",
            "measurement_expected_error_m",
            "measurement_uniform_error_m",
            "measurement_positive_mass",
            "measurement_uniform_positive_mass",
            "measurement_top1",
        )
        train_gap = train_metrics["pos_sim"] - train_metrics["neg_sim"]
        val_gap = None if val_metrics is None else val_metrics["pos_sim"] - val_metrics["neg_sim"]
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": train_metrics[key] for key in metric_keys},
            **{f"val_{key}": (val_metrics[key] if val_metrics is not None else "") for key in metric_keys},
            "train_gap": train_gap,
            "val_gap": "" if val_gap is None else val_gap,
        }
        append_history(history_path, row)
        if val_metrics is not None:
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_pos={val_metrics['pos_sim']:.4f} val_neg={val_metrics['neg_sim']:.4f} "
                f"val_gap={val_gap:+.4f} "
                f"val_measure_err={val_metrics['measurement_expected_error_m']:.3f}m"
            )
        else:
            print(f"Epoch {epoch}/{args.epochs} loss={train_metrics['loss']:.4f} val=skipped")
        is_best = val_metrics is not None and val_metrics["loss"] < best_val_loss
        is_best_gap = val_gap is not None and val_gap > best_val_gap
        is_best_measurement = (
            val_metrics is not None
            and val_metrics["measurement_expected_error_m"] < best_measurement_error
            and val_metrics["measurement_positive_mass"] > val_metrics["measurement_uniform_positive_mass"]
        )
        if is_best:
            assert val_metrics is not None
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                args.output_dir / "best.pt",
                student,
                teacher,
                student_head,
                teacher_head,
                criterion,
                optimizer,
                scheduler,
                scaler,
                args,
                epoch,
                best_val_loss,
                best_val_gap,
                best_measurement_error,
            )
        if is_best_gap:
            assert val_gap is not None
            best_val_gap = val_gap
            save_checkpoint(
                args.output_dir / "best_gap.pt",
                student,
                teacher,
                student_head,
                teacher_head,
                criterion,
                optimizer,
                scheduler,
                scaler,
                args,
                epoch,
                best_val_loss,
                best_val_gap,
                best_measurement_error,
            )
        if is_best_measurement:
            assert val_metrics is not None
            best_measurement_error = val_metrics["measurement_expected_error_m"]
            save_checkpoint(
                args.output_dir / "best_measurement.pt",
                student,
                teacher,
                student_head,
                teacher_head,
                criterion,
                optimizer,
                scheduler,
                scaler,
                args,
                epoch,
                best_val_loss,
                best_val_gap,
                best_measurement_error,
            )
        save_checkpoint(
            args.output_dir / "last.pt",
            student,
            teacher,
            student_head,
            teacher_head,
            criterion,
            optimizer,
            scheduler,
            scaler,
            args,
            epoch,
            best_val_loss,
            best_val_gap,
            best_measurement_error,
        )
        write_json(
            args.output_dir / "summary.json",
            {
                "status": "running" if epoch < args.epochs else "completed",
                "epoch": epoch,
                "epochs": args.epochs,
                "last_lr": optimizer.param_groups[0]["lr"],
                "best_val_loss": best_val_loss,
                "best_val_gap": best_val_gap,
                "best_measurement_error": best_measurement_error,
                "latest": row,
                "checkpoints": {
                    "last": str(args.output_dir / "last.pt"),
                    "best": str(args.output_dir / "best.pt"),
                    "best_gap": str(args.output_dir / "best_gap.pt"),
                    "best_measurement": str(args.output_dir / "best_measurement.pt"),
                },
                "history_csv": str(history_path),
            },
        )

    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
