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
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

import sys


from Siamese.dataset import get_transform
from Siamese.model import CrossViewSiameseNetwork


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate image retrieval performance."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="perseverance/1_dataset/mapping/perseverance_splits/val_precise.csv",
        help="CSV mapping rover to orbital crops for evaluation.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="log/perseverance_freeze_last4_bn_eval_20ep/best_val_acc.pt",
        help="Path to the trained model checkpoint.",
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=".",
        help="Root directory containing the image dataset.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="perseverance/2-3_baseline/mapping/results/retrieval_val_results.csv",
        help="Path where the retrieval results CSV will be saved.",
    )
    parser.add_argument(
        "--cache-manifest",
        type=str,
        default=None,
        help="Optional manifest mapping original image paths to resized cache images.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for processing images during evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run the evaluation on.",
    )
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is False.")

    return torch.device(device_arg)


def load_cache_manifest(cache_manifest):
    if cache_manifest is None:
        return {}

    # La cache contiene immagini gia' scaricate/preprocessate. Qui costruiamo
    # una mappa dal path originale nel CSV al path realmente da leggere.
    cache_paths = {}
    with open(cache_manifest, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cache_paths[row["original_relpath"]] = row["cache_relpath"]
    return cache_paths


def resolve_image_path(rel_path, root_dir, cache_paths):
    # Se l'immagine e' presente nella cache usiamo quella; altrimenti risolviamo
    # il path rispetto alla root del progetto/dataset.
    if rel_path in cache_paths:
        return Path(cache_paths[rel_path])
    else:
        return Path(root_dir) / rel_path


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Questo script valuta la baseline Siamese classica: stesso encoder per
    # immagine rover e crop orbitale, addestrato in train_crossview.py.
    model = CrossViewSiameseNetwork()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


@torch.no_grad()
def compute_embeddings(
    model, rows, path_column, root_dir, cache_paths, transform, device, batch_size
):
    # Calcola una sola volta gli embedding per tutte le immagini indicate.
    # Questo evita di ripassare gli stessi crop orbitali nel modello per ogni query.
    embeddings = []
    batch_tensors = []
    for row in tqdm(rows, desc=f"Computing embeddings for {path_column}"):
        image_path = resolve_image_path(row[path_column], root_dir, cache_paths)
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            tensor = transform(img)
        batch_tensors.append(tensor)
        if len(batch_tensors) == batch_size:
            batch = torch.stack(batch_tensors).to(device)
            # forward_once restituisce l'embedding prodotto dal ramo condiviso
            # della rete Siamese, senza calcolare la distanza con un'altra vista.
            batch_embeddings = model.forward_once(batch)
            embeddings.append(batch_embeddings.cpu())
            batch_tensors = []
    if batch_tensors:
        batch = torch.stack(batch_tensors).to(device)
        batch_embeddings = model.forward_once(batch)
        embeddings.append(batch_embeddings.cpu())
    return torch.cat(embeddings, dim=0)


if __name__ == "__main__":
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    cache_paths = load_cache_manifest(args.cache_manifest)
    model = load_model(args.checkpoint, device)
    ground_transform, overhead_transform = get_transform(is_train=False)

    df = pd.read_csv(args.csv)

    # I candidati orbitali sono i crop unici presenti nello split.
    # Se piu' immagini rover puntano allo stesso crop, quel crop viene indicizzato
    # una sola volta nella galleria dei candidati.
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
    )

    candidate_crop_ids = crop_df["crop_id"].astype(str).tolist()

    results = []
    ranks = []

    for query_index, row in enumerate(tqdm(query_rows, desc="Retrieval")):
        query_embedding = query_embeddings[query_index].unsqueeze(0)

        # Distanza tra la query rover corrente e tutti i crop orbitali candidati.
        # Poiche' gli embedding sono L2-normalizzati, distanze piu' piccole
        # indicano maggiore similarita' secondo la Siamese.
        distances = torch.cdist(query_embedding, crop_embeddings)[0]

        # Ordinamento dei candidati dal piu' vicino al piu' lontano: questo e'
        # il passaggio che trasforma la Siamese da classificatore di coppie a
        # sistema di retrieval.
        sorted_indices = torch.argsort(distances)
        true_crop_id = str(row["crop_id"])
        sorted_crop_ids = [candidate_crop_ids[i] for i in sorted_indices.tolist()]

        # Rank 1 significa che il crop corretto e' il primo della classifica.
        rank = sorted_crop_ids.index(true_crop_id) + 1
        top1_index = sorted_indices[0].item()
        top1_crop_id = candidate_crop_ids[top1_index]
        top1_distance = distances[top1_index].item()

        true_index = candidate_crop_ids.index(true_crop_id)
        true_distance = distances[true_index].item()

        top5_crop_ids = sorted_crop_ids[:5]
        results.append(
            {
                "image_relpath": row["image_relpath"],
                "true_crop_id": true_crop_id,
                "rank": rank,
                "top1_crop_id": top1_crop_id,
                "top1_distance": top1_distance,
                "true_distance": true_distance,
                "top5_crop_ids": "|".join(top5_crop_ids),
            }
        )
        ranks.append(rank)
    rank_tensor = torch.tensor(ranks, dtype=torch.float32)

    # Metriche retrieval standard:
    # Top-k indica la frazione di query in cui il crop corretto cade entro i
    # primi k risultati; MRR premia maggiormente i casi in cui il crop corretto
    # e' molto vicino alla prima posizione.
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved: {output_path}")
