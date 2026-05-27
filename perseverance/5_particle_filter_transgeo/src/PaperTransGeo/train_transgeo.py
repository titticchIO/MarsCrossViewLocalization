from __future__ import annotations

import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
SHARED_SRC = Path(__file__).resolve().parents[3] / "_shared" / "src"
for _p in (SRC_DIR, SHARED_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
from torch.utils.data import DataLoader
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the paper-faithful TransGeo dual encoder."
    )
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="log/paper_transgeo")
    parser.add_argument(
        "--paper-preset",
        action="store_true",
        help="Use paper defaults: TransGeo DeiT, ASAM, cosine loss, 500 epochs, batch 32.",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--alpha", type=float, default=20.0)
    parser.add_argument(
        "--backbone",
        choices=["custom", "vit_b_16", "transgeo_deit_small_distilled"],
        default="transgeo_deit_small_distilled",
    )
    parser.add_argument(
        "--loss",
        choices=["soft_triplet_cosine", "distance_triplet"],
        default="soft_triplet_cosine",
    )
    parser.add_argument(
        "--pretrained-imagenet",
        action="store_true",
        help="Ablation only: initialise vit_b_16 from torchvision ImageNet weights.",
    )
    parser.add_argument(
        "--no-pretrained-transgeo",
        action="store_false",
        dest="pretrained_transgeo",
        help="Disable official DeiT/TransGeo initialisation for smoke tests.",
    )
    parser.set_defaults(pretrained_transgeo=True)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--transformer-dim", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pooling", choices=["cls", "mean"], default="cls")
    parser.add_argument("--disable-train-augmentation", action="store_true")
    parser.add_argument(
        "--augmentation-preset",
        choices=["basic", "pds_light", "pds_strong"],
        default="basic",
        help="Training augmentation preset passed to PairCsvDataset.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument(
        "--optimizer",
        choices=["adamw", "asam"],
        default="asam",
        help="The paper setup uses ASAM.",
    )
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--sam-rho", "--asam-rho", dest="sam_rho", type=float, default=0.05)
    parser.add_argument("--sam-adaptive", action="store_true", default=True)
    parser.add_argument("--no-sam-adaptive", action="store_false", dest="sam_adaptive")
    parser.add_argument("--scheduler", choices=["none", "cosine"], default="cosine")
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--save-every", type=int, default=0)
    args = parser.parse_args()

    if args.paper_preset:
        args.epochs = 500
        args.batch_size = 32
        args.lr = 1e-5
        args.alpha = 20.0
        args.backbone = "transgeo_deit_small_distilled"
        args.loss = "soft_triplet_cosine"
        args.optimizer = "asam"
        args.sam_rho = 0.05
        args.sam_adaptive = True
        args.scheduler = "cosine"
        args.image_size = 256
        args.embedding_dim = 32
        args.dropout = 0.0
        args.pooling = "cls"
        args.pretrained_transgeo = True

    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2")
    if args.alpha <= 0:
        raise ValueError("--alpha must be > 0")
    if args.max_train_samples is not None and args.max_train_samples < 2:
        raise ValueError("--max-train-samples must be >= 2")
    if args.max_val_samples is not None and args.max_val_samples < 2:
        raise ValueError("--max-val-samples must be >= 2")
    if args.save_every < 0:
        raise ValueError("--save-every must be >= 0")
    return args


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
    if args.optimizer == "asam":
        return SAM(
            model.parameters(),
            torch.optim.AdamW,
            rho=args.sam_rho,
            adaptive=args.sam_adaptive,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
    return torch.optim.AdamW(
        model.parameters(),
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


def compute_loss(model, criterion, batch, device, args):
    ground = batch["ground"].to(device)
    aerial = batch["aerial"].to(device)
    output = model(ground, aerial)
    if args.loss == "soft_triplet_cosine":
        loss, mean_pos, mean_neg = criterion(
            output["ground_embedding"],
            output["aerial_embedding"],
        )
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
    return loss, scores, mean_pos, mean_neg


def train_one_epoch(model, criterion, loader, optimizer, device, args):
    model.train()
    running = MetricAccumulator()

    for batch in tqdm(loader, desc="Train", leave=False):
        if len(batch["pair_id"]) < 2:
            continue
        if args.optimizer == "asam":
            optimizer.zero_grad()
            loss, _, _, _ = compute_loss(model, criterion, batch, device, args)
            loss.backward()
            optimizer.first_step(zero_grad=True)
            second_loss, scores, mean_pos, mean_neg = compute_loss(
                model,
                criterion,
                batch,
                device,
                args,
            )
            second_loss.backward()
            optimizer.second_step(zero_grad=True)
            reported_loss = second_loss
        else:
            optimizer.zero_grad(set_to_none=True)
            reported_loss, scores, mean_pos, mean_neg = compute_loss(
                model,
                criterion,
                batch,
                device,
                args,
            )
            reported_loss.backward()
            optimizer.step()

        running.update(reported_loss.item(), scores.detach(), mean_pos, mean_neg)
    return running.compute()


@torch.no_grad()
def evaluate(model, criterion, loader, device, args):
    return evaluate_global_retrieval(model, criterion, loader, device, args)


@torch.no_grad()
def evaluate_global_retrieval(model, criterion, loader, device, args):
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

    if args.loss == "soft_triplet_cosine":
        loss, mean_pos, mean_neg = criterion(ground_embeddings, aerial_embeddings)
        scores = ground_embeddings @ aerial_embeddings.T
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
        "top1pct": metrics["top1pct"],
        "top20pct": metrics["top20pct"],
        "separation": mean_similarity_separation_from_scores(scores),
        "mean_pos": mean_pos,
        "mean_neg": mean_neg,
    }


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

    def update(
        self,
        loss: float,
        scores: torch.Tensor,
        mean_pos: float,
        mean_neg: float,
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

    def compute(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("No valid batches were processed.")
        return {
            "loss": self.loss / self.count,
            "top1": self.top1 / self.count,
            "top5": self.top5 / self.count,
            "top1pct": self.top1pct / self.count,
            "top20pct": self.top20pct / self.count,
            "separation": self.separation / self.count,
            "mean_pos": self.mean_pos / self.count,
            "mean_neg": self.mean_neg / self.count,
        }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    print(f"Device: {device}")
    print("Architecture: paper-faithful TransGeo dual encoder")
    print(f"Backbone: {args.backbone}")
    print(f"Official TransGeo/DeiT init: {args.pretrained_transgeo}")
    print(f"Loss: {args.loss}")
    print(f"Optimizer: {args.optimizer}")
    print(f"ASAM rho/adaptive: {args.sam_rho}/{args.sam_adaptive}")
    print(f"Scheduler: {args.scheduler}")
    print(f"Triplet alpha: {args.alpha}")
    print(
        "Train augmentation: "
        f"{not args.disable_train_augmentation} ({args.augmentation_preset})"
    )

    train_dataset = PairCsvDataset(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        image_size=args.image_size,
        is_train=not args.disable_train_augmentation,
        augmentation_preset=args.augmentation_preset,
    )
    val_dataset = PairCsvDataset(
        csv_file=args.val_csv,
        root_dir=args.root_dir,
        image_size=args.image_size,
        is_train=False,
        augmentation_preset="basic",
    )
    if args.max_train_samples is not None:
        train_dataset.data = train_dataset.data.head(args.max_train_samples)
    if args.max_val_samples is not None:
        val_dataset.data = val_dataset.data.head(args.max_val_samples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    model = build_model(args).to(device)
    criterion = SoftTripletBiLoss(alpha=args.alpha).to(device)
    optimizer = make_optimizer(args, model)
    scheduler = make_scheduler(args, optimizer)
    best_val_loss = float("inf")
    best_val_top1 = 0.0
    start_epoch = 0

    if args.resume and args.init_checkpoint:
        raise ValueError("Use either --resume or --init-checkpoint, not both.")
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Initialized model from {args.init_checkpoint}")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_loss = checkpoint.get("best_val_loss", best_val_loss)
        best_val_top1 = checkpoint.get("best_val_top1", best_val_top1)
        start_epoch = checkpoint["epoch"]
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(
            model=model,
            criterion=criterion,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            args=args,
        )
        val_metrics = evaluate(
            model=model,
            criterion=criterion,
            loader=val_loader,
            device=device,
            args=args,
        )
        current_lr = optimizer_base(optimizer).param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- lr: {current_lr:.6g} "
            f"- train_loss: {train_metrics['loss']:.4f} "
            f"- train_top1: {train_metrics['top1']:.4f} "
            f"- train_top5: {train_metrics['top5']:.4f} "
            f"- train_top1pct: {train_metrics['top1pct']:.4f} "
            f"- train_top20pct: {train_metrics['top20pct']:.4f} "
            f"- train_sep: {train_metrics['separation']:.4f} "
            f"- val_loss: {val_metrics['loss']:.4f} "
            f"- val_top1: {val_metrics['top1']:.4f} "
            f"- val_top5: {val_metrics['top5']:.4f} "
            f"- val_top1pct: {val_metrics['top1pct']:.4f} "
            f"- val_top20pct: {val_metrics['top20pct']:.4f} "
            f"- val_sep: {val_metrics['separation']:.4f}"
        )

        upsert_metrics_row(
            output_dir / "metrics.csv",
            {
                "epoch": epoch + 1,
                "lr": current_lr,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in val_metrics.items()},
            },
        )

        is_best_loss = val_metrics["loss"] < best_val_loss
        is_best_top1 = val_metrics["top1"] > best_val_top1
        if is_best_loss:
            best_val_loss = val_metrics["loss"]
        if is_best_top1:
            best_val_top1 = val_metrics["top1"]
        if scheduler is not None:
            scheduler.step()

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_val_loss": best_val_loss,
            "best_val_top1": best_val_top1,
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


if __name__ == "__main__":
    main()
