import argparse
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3] / "_shared" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from Siamese.dataset import MarsCrossViewDataset
from Siamese.model import CrossViewSiameseNetwork
from training_history import upsert_metrics_row


def build_positive_mask(ground_crop_ids, overhead_crop_ids, device):
    # Nel dataset Perseverance piu' immagini rover possono puntare allo stesso crop.
    # In quel caso tutti gli overhead con lo stesso crop_id sono positivi validi.
    mask = [
        [str(ground_id) == str(overhead_id) for overhead_id in overhead_crop_ids]
        for ground_id in ground_crop_ids
    ]
    return torch.tensor(mask, dtype=torch.bool, device=device)


def multi_positive_infonce(logits, positive_mask):
    # Numeratore: somma delle similarita' dei positivi validi.
    positive_logsumexp = torch.logsumexp(
        logits.masked_fill(~positive_mask, -1e9), dim=1
    )
    # Denominatore: somma delle similarita' verso tutti i candidati del batch.
    all_logsumexp = torch.logsumexp(logits, dim=1)
    return -(positive_logsumexp - all_logsumexp).mean()


def retrieval_accuracy(logits, positive_mask):
    # Predizione top-1 nel batch: corretta se il candidato migliore e' uno dei positivi.
    predictions = logits.argmax(dim=1)
    rows = torch.arange(logits.size(0), device=logits.device)
    return positive_mask[rows, predictions].float().mean()


def infonce_loss_and_metrics(output, batch, temperature):
    ground_embedding = output["ground_embedding"]
    overhead_embedding = output["overhead_embedding"]

    # Embedding L2-normalizzati: il prodotto scalare equivale alla cosine similarity.
    logits_go = ground_embedding @ overhead_embedding.T
    logits_go = logits_go / temperature

    positive_mask_go = build_positive_mask(
        batch["crop_id"],
        batch["overhead_crop_id"],
        device=ground_embedding.device,
    )

    # Loss ground->overhead: ogni immagine rover deve scegliere il crop corretto nel batch.
    loss_go = multi_positive_infonce(logits_go, positive_mask_go)
    acc_go = retrieval_accuracy(logits_go, positive_mask_go)

    # Loss overhead->ground: simmetrica, come nei training contrastivi bidirezionali.
    logits_og = logits_go.T
    positive_mask_og = positive_mask_go.T
    loss_og = multi_positive_infonce(logits_og, positive_mask_og)
    acc_og = retrieval_accuracy(logits_og, positive_mask_og)

    loss = 0.5 * (loss_go + loss_og)
    acc = 0.5 * (acc_go + acc_og)

    return loss, acc, acc_go, acc_og


def train_one_epoch(model, loader, optimizer, device, temperature):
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
        loss, acc, acc_go, acc_og = infonce_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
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
def evaluate(model, loader, device, temperature):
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
        loss, acc, acc_go, acc_og = infonce_loss_and_metrics(
            output=output,
            batch=batch,
            temperature=temperature,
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
    parser.add_argument(
        "--train-csv",
        default="perseverance/1_dataset/mapping/perseverance_splits/train.csv",
        help="Path to the training CSV.",
    )
    parser.add_argument(
        "--val-csv",
        default="perseverance/1_dataset/mapping/perseverance_splits/val.csv",
        help="Path to the validation CSV.",
    )
    parser.add_argument(
        "--root-dir",
        default=".",
        help="Root directory used to resolve image paths from the CSV.",
    )
    parser.add_argument(
        "--cache-manifest",
        default=None,
        help="Optional manifest mapping original image paths to resized cache images.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="log/retrieval",
        help="Directory where training checkpoints are saved.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint to resume training from.",
    )
    args = parser.parse_args()

    if args.temperature <= 0:
        raise ValueError("--temperature must be > 0")
    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2 for in-batch retrieval training")

    return args


if __name__ == "__main__":
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Training retrieval-oriented: usiamo solo coppie positive.
    train_dataset = MarsCrossViewDataset(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        is_train=True,
        include_negatives=False,
        cache_manifest=args.cache_manifest,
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
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = CrossViewSiameseNetwork().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    start_epoch = 0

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
        )

        val_loss, val_acc, val_acc_go, val_acc_og = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            temperature=args.temperature,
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
