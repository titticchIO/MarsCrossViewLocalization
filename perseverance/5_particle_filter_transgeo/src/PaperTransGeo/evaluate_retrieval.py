from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from PaperTransGeo.dataset import get_transgeo_transform, normalise_pair_dataframe
from PaperTransGeo.losses import (
    cosine_similarity_matrix,
    mean_similarity_separation_from_scores,
    ranks_from_scores,
    retrieval_metrics_from_scores,
)
from PaperTransGeo.model import TransGeoDualEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate paper-faithful TransGeo retrieval on paired CSV data."
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output", default="perseverance/5_particle_filter_transgeo/mapping/results/retrieval/paper_transgeo_retrieval.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--paper-metrics", action="store_true", default=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return torch.device(device_arg)


def resolve_path(path: str, root_dir: str) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return Path(root_dir) / path_obj


def load_model(checkpoint_path: str, device: torch.device) -> tuple[TransGeoDualEncoder, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_args = checkpoint.get("args", {})
    model = TransGeoDualEncoder(
        backbone=str(ckpt_args.get("backbone", "custom")),
        image_size=int(ckpt_args.get("image_size", 256)),
        patch_size=int(ckpt_args.get("patch_size", 16)),
        transformer_dim=int(ckpt_args.get("transformer_dim", 384)),
        num_layers=int(ckpt_args.get("num_layers", 12)),
        num_heads=int(ckpt_args.get("num_heads", 6)),
        embedding_dim=int(ckpt_args.get("embedding_dim", 32)),
        dropout=float(ckpt_args.get("dropout", 0.0)),
        pooling=str(ckpt_args.get("pooling", "cls")),
        pretrained_imagenet=False,
        pretrained_transgeo=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt_args


@torch.no_grad()
def compute_embeddings(
    model,
    rows,
    path_column,
    root_dir,
    transform,
    device,
    batch_size,
):
    embeddings = []
    tensors = []
    for row in tqdm(rows, desc=f"Embeddings {path_column}"):
        with Image.open(resolve_path(row[path_column], root_dir)) as img:
            tensors.append(transform(img.convert("RGB")))
        if len(tensors) == batch_size:
            batch = torch.stack(tensors).to(device)
            if path_column == "ground_relpath":
                embeddings.append(model.forward_ground(batch).cpu())
            else:
                embeddings.append(model.forward_aerial(batch).cpu())
            tensors = []
    if tensors:
        batch = torch.stack(tensors).to(device)
        if path_column == "ground_relpath":
            embeddings.append(model.forward_ground(batch).cpu())
        else:
            embeddings.append(model.forward_aerial(batch).cpu())
    return torch.cat(embeddings, dim=0)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    model, checkpoint_args = load_model(args.checkpoint, device)
    image_size = int(checkpoint_args.get("image_size", 256))
    transform = get_transgeo_transform(image_size=image_size, is_train=False)

    df = normalise_pair_dataframe(pd.read_csv(args.csv))
    if args.max_samples is not None:
        if args.max_samples < 2:
            raise ValueError("--max-samples must be >= 2")
        df = df.head(args.max_samples)
    rows = df.to_dict("records")

    ground_embeddings = compute_embeddings(
        model=model,
        rows=rows,
        path_column="ground_relpath",
        root_dir=args.root_dir,
        transform=transform,
        device=device,
        batch_size=args.batch_size,
    )
    aerial_embeddings = compute_embeddings(
        model=model,
        rows=rows,
        path_column="aerial_relpath",
        root_dir=args.root_dir,
        transform=transform,
        device=device,
        batch_size=args.batch_size,
    )

    scores = cosine_similarity_matrix(ground_embeddings, aerial_embeddings)
    sorted_indices = torch.argsort(scores, dim=1, descending=True)
    metrics = retrieval_metrics_from_scores(scores, ks=(1, 5, 10))
    separation = mean_similarity_separation_from_scores(scores)
    ranks = ranks_from_scores(scores)

    results = []
    for row_index, row in enumerate(rows):
        rank = ranks[row_index]
        top1_index = int(sorted_indices[row_index, 0].item())
        results.append(
            {
                "query_index": row_index,
                "pair_id": row["pair_id"],
                "rank": rank,
                "top1_pair_id": rows[top1_index]["pair_id"],
                "true_similarity": f"{scores[row_index, row_index].item():.6f}",
                "top1_similarity": f"{scores[row_index, top1_index].item():.6f}",
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"Queries: {len(rows)}")
    print(f"Candidates: {len(rows)}")
    print(f"Top-1: {metrics['top1']:.4f}")
    print(f"Top-5: {metrics['top5']:.4f}")
    print(f"Top-10: {metrics['top10']:.4f}")
    print(f"Top-1%: {metrics['top1pct']:.4f}")
    print(f"Top-20%: {metrics['top20pct']:.4f}")
    print(f"Mean rank: {metrics['mean_rank']:.2f}")
    print(f"MRR: {metrics['mrr']:.4f}")
    print(f"Mean similarity separation: {separation:.4f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
