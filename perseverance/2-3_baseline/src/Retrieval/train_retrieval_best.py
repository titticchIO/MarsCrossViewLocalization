import argparse
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
SHARED_SRC = Path(__file__).resolve().parents[3] / "_shared" / "src"
for _p in (SRC_DIR, SHARED_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from Retrieval.dataset_best_retrieval import MarsCrossViewDataset
from Retrieval.model_best_retrieval import (
    CrossViewDualEncoderNetwork,
    CrossViewSiameseNetwork,
)
from training_history import upsert_metrics_row


def build_positive_mask(ground_crop_ids, overhead_crop_ids, device):
    mask = [
        [str(ground_id) == str(overhead_id) for overhead_id in overhead_crop_ids]
        for ground_id in ground_crop_ids
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


def multi_positive_infonce(logits, positive_mask):
    positive_logsumexp = torch.logsumexp(
        logits.masked_fill(~positive_mask, -1e9), dim=1
    )
    all_logsumexp = torch.logsumexp(logits, dim=1)
    return -(positive_logsumexp - all_logsumexp).mean()


def retrieval_accuracy(logits, positive_mask):
    predictions = logits.argmax(dim=1)
    rows = torch.arange(logits.size(0), device=logits.device)
    return positive_mask[rows, predictions].float().mean()


def compute_logits_and_positive_mask(output, batch, temperature):
    ground_embedding = output["ground_embedding"]
    overhead_embedding = output["overhead_embedding"]

    if "patch_embeddings" in output:
        patch_embeddings = output["patch_embeddings"]
        patch_logits = torch.einsum("bpd,cd->bpc", patch_embeddings, overhead_embedding)
        logits_go = patch_logits.max(dim=1).values
    else:
        logits_go = ground_embedding @ overhead_embedding.T
    logits_go = logits_go / temperature

    positive_mask_go = build_positive_mask(
        batch["crop_id"],
        batch["overhead_crop_id"],
        device=ground_embedding.device,
    )
    return logits_go, positive_mask_go


def infonce_loss_and_metrics(output, batch, temperature):
    logits_go, positive_mask_go = compute_logits_and_positive_mask(
        output=output,
        batch=batch,
        temperature=temperature,
    )

    loss_go = multi_positive_infonce(logits_go, positive_mask_go)
    acc_go = retrieval_accuracy(logits_go, positive_mask_go)

    logits_og = logits_go.T
    positive_mask_og = positive_mask_go.T
    loss_og = multi_positive_infonce(logits_og, positive_mask_og)
    acc_og = retrieval_accuracy(logits_og, positive_mask_og)

    loss = 0.5 * (loss_go + loss_og)
    acc = 0.5 * (acc_go + acc_og)
    return loss, acc, acc_go, acc_og


def batch_all_soft_margin_triplet(logits, positive_mask, alpha):
    losses = []
    for row_index in range(logits.size(0)):
        positives = logits[row_index][positive_mask[row_index]]
        negatives = logits[row_index][~positive_mask[row_index]]
        if positives.numel() == 0 or negatives.numel() == 0:
            continue

        pairwise_violations = negatives[:, None] - positives[None, :]
        losses.append(F.softplus(alpha * pairwise_violations).mean())

    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


def triplet_loss_and_metrics(output, batch, temperature, triplet_alpha):
    logits_go, positive_mask_go = compute_logits_and_positive_mask(
        output=output,
        batch=batch,
        temperature=temperature,
    )

    loss_go = batch_all_soft_margin_triplet(
        logits=logits_go,
        positive_mask=positive_mask_go,
        alpha=triplet_alpha,
    )
    acc_go = retrieval_accuracy(logits_go, positive_mask_go)

    logits_og = logits_go.T
    positive_mask_og = positive_mask_go.T
    loss_og = batch_all_soft_margin_triplet(
        logits=logits_og,
        positive_mask=positive_mask_og,
        alpha=triplet_alpha,
    )
    acc_og = retrieval_accuracy(logits_og, positive_mask_og)

    loss = 0.5 * (loss_go + loss_og)
    acc = 0.5 * (acc_go + acc_og)
    return loss, acc, acc_go, acc_og


def retrieval_loss_and_metrics(output, batch, temperature, loss_name, triplet_alpha):
    if loss_name == "infonce":
        return infonce_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
        )
    if loss_name == "batch_all_triplet":
        return triplet_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
            triplet_alpha=triplet_alpha,
        )
    raise ValueError(f"Unknown retrieval loss: {loss_name}")


def train_one_epoch(
    model, loader, optimizer, device, temperature, loss_name, triplet_alpha
):
    model.train()

    running_loss = 0.0
    running_acc = 0.0
    running_acc_go = 0.0
    running_acc_og = 0.0
    num_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        ground = batch["ground"].to(device)
        overhead = batch["overhead"].to(device)

        optimizer.zero_grad()
        output = model(ground, overhead)
        loss, acc, acc_go, acc_og = retrieval_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
            loss_name=loss_name,
            triplet_alpha=triplet_alpha,
        )
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_acc += acc.item()
        running_acc_go += acc_go.item()
        running_acc_og += acc_og.item()
        num_batches += 1

    return (
        running_loss / num_batches,
        running_acc / num_batches,
        running_acc_go / num_batches,
        running_acc_og / num_batches,
    )


@torch.no_grad()
def evaluate(model, loader, device, temperature, loss_name, triplet_alpha):
    model.eval()

    eval_loss = 0.0
    eval_acc = 0.0
    eval_acc_go = 0.0
    eval_acc_og = 0.0
    num_batches = 0

    for batch in tqdm(loader, desc="Eval", leave=False):
        ground = batch["ground"].to(device)
        overhead = batch["overhead"].to(device)

        output = model(ground, overhead)
        loss, acc, acc_go, acc_og = retrieval_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
            loss_name=loss_name,
            triplet_alpha=triplet_alpha,
        )

        eval_loss += loss.item()
        eval_acc += acc.item()
        eval_acc_go += acc_go.item()
        eval_acc_og += acc_og.item()
        num_batches += 1

    return (
        eval_loss / num_batches,
        eval_acc / num_batches,
        eval_acc_go / num_batches,
        eval_acc_og / num_batches,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the Mars cross-view model with in-batch retrieval loss."
    )
    parser.add_argument("--train-csv", default="perseverance/1_dataset/mapping/perseverance_splits/train.csv")
    parser.add_argument("--val-csv", default="perseverance/1_dataset/mapping/perseverance_splits/val.csv")
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--cache-manifest", default=None)
    parser.add_argument("--ground-patch-manifest", default=None)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument(
        "--loss",
        choices=["infonce", "batch_all_triplet"],
        default="infonce",
    )
    parser.add_argument("--triplet-alpha", type=float, default=20.0)
    parser.add_argument("--num-workers", type=int, default=0)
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
        default="mobilenet_v2",
    )
    parser.add_argument(
        "--encoder-sharing",
        choices=["shared", "separate"],
        default="shared",
    )
    parser.add_argument("--trainable-backbone-layers", type=int, default=4)
    parser.add_argument("--output-dir", default="log/retrieval")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Initialize model weights without restoring optimizer or epoch.",
    )
    args = parser.parse_args()

    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.triplet_alpha <= 0:
        raise ValueError("--triplet-alpha must be > 0")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2 for in-batch retrieval training")
    if args.num_ground_patches < 1:
        raise ValueError("--num-ground-patches must be >= 1")
    if not 0.0 <= args.ground_patch_top < args.ground_patch_bottom <= 1.0:
        raise ValueError(
            "--ground-patch-top and --ground-patch-bottom must satisfy "
            "0 <= top < bottom <= 1"
        )
    if args.ground_patch_aspect_ratio <= 0:
        raise ValueError("--ground-patch-aspect-ratio must be > 0")
    if args.trainable_backbone_layers < 0:
        raise ValueError("--trainable-backbone-layers must be >= 0")
    return args


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Ground mode: {args.ground_mode}")
    print(f"Patch aggregation: {args.patch_aggregation}")
    print(f"Backbone: {args.backbone}")
    print(f"Encoder sharing: {args.encoder_sharing}")
    print(f"Retrieval loss: {args.loss}")
    print(f"Trainable backbone layers: {args.trainable_backbone_layers}")

    train_dataset = MarsCrossViewDataset(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        is_train=True,
        include_negatives=False,
        cache_manifest=args.cache_manifest,
        ground_mode=args.ground_mode,
        num_ground_patches=args.num_ground_patches,
        ground_patch_top=args.ground_patch_top,
        ground_patch_bottom=args.ground_patch_bottom,
        ground_patch_aspect_ratio=args.ground_patch_aspect_ratio,
        ground_patch_manifest=args.ground_patch_manifest,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    val_dataset = MarsCrossViewDataset(
        csv_file=args.val_csv,
        root_dir=args.root_dir,
        is_train=False,
        include_negatives=False,
        cache_manifest=args.cache_manifest,
        ground_mode=args.ground_mode,
        num_ground_patches=args.num_ground_patches,
        ground_patch_top=args.ground_patch_top,
        ground_patch_bottom=args.ground_patch_bottom,
        ground_patch_aspect_ratio=args.ground_patch_aspect_ratio,
        ground_patch_manifest=args.ground_patch_manifest,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model_class = (
        CrossViewSiameseNetwork
        if args.encoder_sharing == "shared"
        else CrossViewDualEncoderNetwork
    )
    model = model_class(
        patch_aggregation=args.patch_aggregation,
        backbone=args.backbone,
        trainable_backbone_layers=args.trainable_backbone_layers,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    start_epoch = 0

    if args.init_checkpoint is not None and args.resume is not None:
        raise ValueError("Use either --init-checkpoint or --resume, not both.")

    if args.init_checkpoint is not None:
        init_checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(init_checkpoint["model_state_dict"])
        print(f"Initialized model weights from {args.init_checkpoint}")

    if args.resume is not None:
        resume_checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        start_epoch = resume_checkpoint["epoch"]
        best_val_loss = resume_checkpoint.get("val_loss", best_val_loss)
        best_val_acc = resume_checkpoint.get("val_acc", best_val_acc)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc, train_acc_go, train_acc_og = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            temperature=args.temperature,
            loss_name=args.loss,
            triplet_alpha=args.triplet_alpha,
        )

        val_loss, val_acc, val_acc_go, val_acc_og = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            temperature=args.temperature,
            loss_name=args.loss,
            triplet_alpha=args.triplet_alpha,
        )

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- train_loss: {train_loss:.4f} "
            f"- train_acc: {train_acc:.4f} "
            f"- train_acc_g2o: {train_acc_go:.4f} "
            f"- train_acc_o2g: {train_acc_og:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- val_acc: {val_acc:.4f} "
            f"- val_acc_g2o: {val_acc_go:.4f} "
            f"- val_acc_o2g: {val_acc_og:.4f}"
        )

        upsert_metrics_row(
            output_dir / "metrics.csv",
            {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_acc_g2o": train_acc_go,
                "train_acc_o2g": train_acc_og,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_acc_g2o": val_acc_go,
                "val_acc_o2g": val_acc_og,
            },
        )

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_acc_g2o": train_acc_go,
            "train_acc_o2g": train_acc_og,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_acc_g2o": val_acc_go,
            "val_acc_o2g": val_acc_og,
            "args": vars(args),
        }

        torch.save(checkpoint, output_dir / "last.pt")
        torch.save(checkpoint, output_dir / f"epoch_{epoch + 1:03d}.pt")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_dir / "best.pt")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, output_dir / "best_val_acc.pt")
