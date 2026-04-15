import argparse
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[3] / "_shared" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from Siamese.dataset import MarsCrossViewDataset
from Siamese.model import CrossViewSiameseNetwork
from training_history import upsert_metrics_row


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        # Distanza minima desiderata per le coppie negative.
        self.margin = margin

    def forward(self, distance, label):
        # Per coppie positive (label=1) penalizziamo distanze alte:
        # il modello deve avvicinare embedding rover e orbitale.
        positive_loss = label * distance.pow(2)
        # Per coppie negative (label=0) penalizziamo solo se la distanza
        # e' sotto il margin: oltre il margin il negativo e' gia' abbastanza lontano.
        negative_loss = (1 - label) * F.relu(self.margin - distance).pow(2)
        loss = positive_loss + negative_loss
        # Media della loss su tutte le coppie del batch.
        return loss.mean()


def contrastive_accuracy(distance, label, threshold=0.5):
    # Se la distanza e' sotto soglia, consideriamo la coppia come positiva.
    pred_positive = distance <= threshold
    # Nel dataset label=1 indica coppia corretta, label=0 coppia negativa.
    true_positive = label == 1.0
    # Percentuale di predizioni corrette nel batch.
    return (pred_positive == true_positive).float().mean()


def find_best_threshold(
    distance, label, min_threshold=0.0, max_threshold=1.5, steps=151
):
    thresholds = torch.linspace(min_threshold, max_threshold, steps)

    best_acc = 0.0
    best_threshold = 0.5

    true_positive = label == 1.0
    for threshold in thresholds:
        pred_positive = distance <= threshold
        acc = (pred_positive == true_positive).float().mean().item()
        if acc > best_acc:
            best_acc = acc
            best_threshold = threshold.item()
    return best_threshold, best_acc


def train_one_epoch(model, loader, criterion, optimizer, device):
    # Modalita' training: attiva layer come Dropout.
    model.train()

    running_loss = 0.0
    running_acc = 0.0
    num_batches = 0

    for batch in tqdm(loader, desc="Train", leave=False):
        # Spostiamo immagini e label sullo stesso device del modello.
        ground = batch["ground"].to(device)
        overhead = batch["overhead"].to(device)
        label = batch["label"].to(device)

        # Azzera i gradienti accumulati dal batch precedente.
        optimizer.zero_grad()

        # Forward: il modello restituisce embedding e distanza tra le due immagini.
        output = model(ground, overhead)
        # Loss contrastiva calcolata sulla distanza prodotta dal modello.
        loss = criterion(output["distance"], label)
        # Backward: calcola i gradienti rispetto ai pesi trainabili.
        loss.backward()
        # Aggiorna i pesi usando i gradienti appena calcolati.
        optimizer.step()

        # Accuracy di training; detach evita di tenere traccia dei gradienti per la metrica.
        acc = contrastive_accuracy(output["distance"].detach(), label)

        # Accumula metriche batch per calcolare la media di fine epoca.
        running_loss += loss.item()
        running_acc += acc.item()
        num_batches += 1

    return running_loss / num_batches, running_acc / num_batches


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    # Modalita' valutazione: spegne Dropout e non aggiorna statistiche/layer di training.
    model.eval()

    eval_loss = 0.0
    eval_acc = 0.0
    # Accumulatori separati per controllare se i positivi sono davvero piu' vicini dei negativi.
    positive_distance_sum = 0.0
    negative_distance_sum = 0.0
    positive_count = 0
    negative_count = 0
    num_batches = 0

    all_distances = []
    all_labels = []
    for batch in tqdm(loader, desc="Eval", leave=False):
        # Anche in evaluation i tensori devono stare sullo stesso device del modello.
        ground = batch["ground"].to(device)
        overhead = batch["overhead"].to(device)
        label = batch["label"].to(device)

        # Forward senza gradienti grazie a @torch.no_grad().
        output = model(ground, overhead)
        loss = criterion(output["distance"], label)
        acc = contrastive_accuracy(output["distance"], label)

        eval_loss += loss.item()
        eval_acc += acc.item()

        all_distances.append(output["distance"].detach().cpu())
        all_labels.append(label.detach().cpu())

        # Maschere booleane per separare distanze di coppie positive e negative.
        positive_mask = label == 1.0
        negative_mask = label == 0.0
        if positive_mask.any():
            # Somma delle distanze delle sole coppie positive nel batch.
            positive_distance_sum += output["distance"][positive_mask].sum().item()
            positive_count += positive_mask.sum().item()
        if negative_mask.any():
            # Somma delle distanze delle sole coppie negative nel batch.
            negative_distance_sum += output["distance"][negative_mask].sum().item()
            negative_count += negative_mask.sum().item()

        num_batches += 1

    positive_distance_mean = (
        positive_distance_sum / positive_count if positive_count else 0.0
    )
    negative_distance_mean = (
        negative_distance_sum / negative_count if negative_count else 0.0
    )

    all_distances = torch.cat(all_distances)
    all_labels = torch.cat(all_labels)

    best_threshold, best_threshold_acc = find_best_threshold(
        all_distances,
        all_labels,
    )

    return (
        eval_loss / num_batches,
        eval_acc / num_batches,
        positive_distance_mean,
        negative_distance_mean,
        best_threshold,
        best_threshold_acc,
    )


def parse_args():
    # Argomenti configurabili da terminale.
    parser = argparse.ArgumentParser(
        description="Train the Mars cross-view Siamese network."
    )
    parser.add_argument(
        "--train-csv",
        default="perseverance/1_dataset/mapping/perseverance_splits/train_precise.csv",
        help="Path to the training CSV.",
    )
    parser.add_argument(
        "--val-csv",
        default="perseverance/1_dataset/mapping/perseverance_splits/test_precise.csv",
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
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument(
        "--min-negative-distance",
        type=float,
        default=100.0,
        help="Minimum distance in meters required for negative pairs.",
    )
    parser.add_argument(
        "--negative-sampling-attempts",
        type=int,
        default=100,
        help="Random attempts used to find a valid train-time negative pair.",
    )
    parser.add_argument(
        "--hard-negative-prob",
        type=float,
        default=1.0,
        help=(
            "Probability of using a precomputed hard negative for train negative pairs "
            "when the train CSV contains hard_negative_crop_relpath."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="log/crossview",
        help="Directory where training checkpoints are saved.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a checkpoint to resume training from (e.g., best.pt or last.pt).",
    )
    args = parser.parse_args()
    if not 0.0 <= args.hard_negative_prob <= 1.0:
        raise ValueError("--hard-negative-prob must be between 0.0 and 1.0")
    return args


if __name__ == "__main__":
    # Punto di ingresso dello script quando viene lanciato direttamente.
    args = parse_args()
    output_dir = Path(args.output_dir)
    # Crea la cartella dei checkpoint se non esiste.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Usa GPU se disponibile, altrimenti CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataset di training: genera coppie positive e negative.
    train_dataset = MarsCrossViewDataset(
        csv_file=args.train_csv,
        root_dir=args.root_dir,
        is_train=True,
        cache_manifest=args.cache_manifest,
        min_negative_distance=args.min_negative_distance,
        negative_sampling_attempts=args.negative_sampling_attempts,
        hard_negative_prob=args.hard_negative_prob,
    )

    # DataLoader di training: crea batch e mischia i sample a ogni epoca.
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Dataset di validation/test: usato solo per misurare le prestazioni.
    val_dataset = MarsCrossViewDataset(
        csv_file=args.val_csv,
        root_dir=args.root_dir,
        is_train=False,
        cache_manifest=args.cache_manifest,
        min_negative_distance=args.min_negative_distance,
        negative_sampling_attempts=args.negative_sampling_attempts,
        hard_negative_prob=0.0,
    )

    # In validation non mischiamo i sample, cosi' le metriche restano riproducibili.
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Modello siamese, loss contrastiva e optimizer.
    model = CrossViewSiameseNetwork().to(device)
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Tiene traccia della miglior validation loss per salvare best.pt.
    best_val_loss = float("inf")
    # Tiene traccia anche della miglior accuracy, che puo' scegliere un'epoca diversa.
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
        # Una epoca di training aggiorna i pesi del modello.
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        # Evaluation misura il modello senza aggiornare i pesi.
        (
            val_loss,
            val_acc,
            val_pos_dist,
            val_neg_dist,
            val_best_threshold,
            val_best_threshold_acc,
        ) = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        # Stampa metriche principali; val_pos_dist dovrebbe essere minore di val_neg_dist.
        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- train_loss: {train_loss:.4f} "
            f"- train_acc: {train_acc:.4f} "
            f"- val_loss: {val_loss:.4f} "
            f"- val_acc: {val_acc:.4f} "
            f"- val_pos_dist: {val_pos_dist:.4f} "
            f"- val_neg_dist: {val_neg_dist:.4f} "
            f"- val_best_threshold: {val_best_threshold:.4f} "
            f"- val_best_threshold_acc: {val_best_threshold_acc:.4f}"
        )

        upsert_metrics_row(
            output_dir / "metrics.csv",
            {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_pos_dist": val_pos_dist,
                "val_neg_dist": val_neg_dist,
                "val_best_threshold": val_best_threshold,
                "val_best_threshold_acc": val_best_threshold_acc,
            },
        )

        # Checkpoint completo per riprendere o analizzare il training.
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_pos_dist": val_pos_dist,
            "val_neg_dist": val_neg_dist,
            "val_best_threshold": val_best_threshold,
            "val_best_threshold_acc": val_best_threshold_acc,
            "args": vars(args),
        }
        # last.pt viene sovrascritto a ogni epoca; epoch_XXX.pt conserva la storia.
        torch.save(checkpoint, output_dir / "last.pt")
        torch.save(checkpoint, output_dir / f"epoch_{epoch + 1:03d}.pt")

        # Salva anche il miglior modello secondo la validation loss.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_dir / "best.pt")

        # Salva anche il miglior modello secondo la validation accuracy.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, output_dir / "best_val_acc.pt")
