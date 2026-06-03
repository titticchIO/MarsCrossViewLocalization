"""Evaluate a TransGeo checkpoint on the Perseverance retrieval task.

Produces the same metrics as perseverance/2-3_baseline/scripts/evaluate_retrieval_best.py:
  Top-1, Top-5, Top-10, Mean rank, Median rank, MRR

Usage:

  $env:PYTHONPATH = "perseverance/5_particle_filter_transgeo/src"
  python -m PaperTransGeo.evaluate_perseverance_retrieval `
    --checkpoint log/transgeo_perseverance_multipatch/best_val_top1.pt `
    --val-csv perseverance/1_dataset/mapping/perseverance_splits/val_precise.csv `
    --ground-mode multipatch
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from PaperTransGeo.dataset import PairCsvDataset
from PaperTransGeo.model import TransGeoDualEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate TransGeo on Perseverance retrieval."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--val-csv",
        default="perseverance/1_dataset/mapping/perseverance_splits/test_precise.csv",
    )
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--cache-manifest", default=None)
    parser.add_argument("--ground-patch-manifest", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")

    # These can be overridden but default to values from checkpoint
    parser.add_argument("--ground-mode", default=None)
    parser.add_argument("--num-ground-patches", type=int, default=None)
    parser.add_argument("--ground-patch-top", type=float, default=None)
    parser.add_argument("--ground-patch-bottom", type=float, default=None)
    parser.add_argument("--ground-patch-aspect-ratio", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_model_from_checkpoint(
    checkpoint: dict,
    device: torch.device,
) -> TransGeoDualEncoder:
    """Reconstruct the model from saved args and load weights."""
    args = checkpoint["args"]
    model = TransGeoDualEncoder(
        backbone=args["backbone"],
        image_size=args.get("image_size", 256),
        patch_size=args.get("patch_size", 16),
        transformer_dim=args.get("transformer_dim", 384),
        num_layers=args.get("num_layers", 12),
        num_heads=args.get("num_heads", 6),
        embedding_dim=args.get("embedding_dim", 32),
        dropout=args.get("dropout", 0.0),
        pooling=args.get("pooling", "cls"),
        pretrained_imagenet=False,
        pretrained_transgeo=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


def get_arg_with_fallback(cli_value, checkpoint_args: dict, key: str, default):
    """Use CLI value if provided, else fall back to checkpoint args."""
    if cli_value is not None:
        return cli_value
    return checkpoint_args.get(key, default)


@torch.no_grad()
def compute_all_embeddings(model, loader, device):
    """Compute ground and aerial embeddings for the entire dataset."""
    model.eval()
    ground_embs = []
    aerial_embs = []
    pair_ids = []
    ground_paths = []
    aerial_paths = []

    for batch in tqdm(loader, desc="Embedding", leave=False):
        ground = batch["ground"].to(device)
        aerial = batch["aerial"].to(device)
        ground_embs.append(model.forward_ground(ground))
        aerial_embs.append(model.forward_aerial(aerial))
        pair_ids.extend(batch["pair_id"])
        ground_paths.extend(batch["ground_relpath"])
        aerial_paths.extend(batch["aerial_relpath"])

    return {
        "ground": torch.cat(ground_embs, dim=0),
        "aerial": torch.cat(aerial_embs, dim=0),
        "pair_ids": pair_ids,
        "ground_paths": ground_paths,
        "aerial_paths": aerial_paths,
    }


def compute_retrieval_metrics(
    ground_embs: torch.Tensor,
    aerial_embs: torch.Tensor,
) -> dict:
    """Compute retrieval metrics: ground queries against all aerial candidates."""
    # Cosine similarity
    scores = F.normalize(ground_embs, p=2, dim=1) @ F.normalize(aerial_embs, p=2, dim=1).T
    num_queries = scores.size(0)

    # Rank of the correct match for each query
    # The correct match for query i is aerial i (diagonal)
    sorted_indices = torch.argsort(scores, dim=1, descending=True)
    ranks = []
    for i in range(num_queries):
        positions = torch.nonzero(sorted_indices[i] == i, as_tuple=False)
        ranks.append(int(positions[0].item()) + 1)
    ranks_tensor = torch.tensor(ranks, dtype=torch.float32)

    metrics = {
        "num_queries": num_queries,
        "num_candidates": scores.size(1),
        "top1": (ranks_tensor <= 1).float().mean().item(),
        "top5": (ranks_tensor <= 5).float().mean().item(),
        "top10": (ranks_tensor <= 10).float().mean().item(),
        "mean_rank": ranks_tensor.mean().item(),
        "median_rank": ranks_tensor.median().item(),
        "mrr": (1.0 / ranks_tensor).mean().item(),
    }
    return metrics, ranks


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    ckpt_args = checkpoint.get("args", {})

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"  Epoch: {checkpoint.get('epoch', '?')}")
    print(f"  Backbone: {ckpt_args.get('backbone', '?')}")
    if "val_metrics" in checkpoint:
        vm = checkpoint["val_metrics"]
        print(f"  Checkpoint val_top1: {vm.get('top1', '?')}")

    # Resolve args with fallback to checkpoint
    ground_mode = get_arg_with_fallback(
        args.ground_mode, ckpt_args, "ground_mode", "single"
    )
    num_ground_patches = get_arg_with_fallback(
        args.num_ground_patches, ckpt_args, "num_ground_patches", 5
    )
    ground_patch_top = get_arg_with_fallback(
        args.ground_patch_top, ckpt_args, "ground_patch_top", 0.10
    )
    ground_patch_bottom = get_arg_with_fallback(
        args.ground_patch_bottom, ckpt_args, "ground_patch_bottom", 0.95
    )
    ground_patch_aspect_ratio = get_arg_with_fallback(
        args.ground_patch_aspect_ratio, ckpt_args, "ground_patch_aspect_ratio", 1.6
    )
    image_size = get_arg_with_fallback(
        args.image_size, ckpt_args, "image_size", 256
    )

    print(f"Ground mode: {ground_mode}")
    if ground_mode == "multipatch":
        print(f"  Patches: {num_ground_patches}")

    # Build model
    model = build_model_from_checkpoint(checkpoint, device)

    # Build dataset
    dataset = PairCsvDataset(
        csv_file=args.val_csv,
        root_dir=args.root_dir,
        image_size=image_size,
        is_train=False,
        ground_mode=ground_mode,
        num_ground_patches=num_ground_patches,
        ground_patch_top=ground_patch_top,
        ground_patch_bottom=ground_patch_bottom,
        ground_patch_aspect_ratio=ground_patch_aspect_ratio,
        ground_patch_manifest=args.ground_patch_manifest,
        cache_manifest=args.cache_manifest,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    print(f"Evaluation samples: {len(dataset)}")

    # Compute
    embeddings = compute_all_embeddings(model, loader, device)
    metrics, ranks = compute_retrieval_metrics(
        embeddings["ground"],
        embeddings["aerial"],
    )

    # Print results
    print("\n" + "=" * 50)
    print("RETRIEVAL RESULTS")
    print("=" * 50)
    print(f"Queries:       {metrics['num_queries']}")
    print(f"Candidates:    {metrics['num_candidates']}")
    print(f"Top-1:         {metrics['top1']:.4f} ({metrics['top1']*100:.2f}%)")
    print(f"Top-5:         {metrics['top5']:.4f} ({metrics['top5']*100:.2f}%)")
    print(f"Top-10:        {metrics['top10']:.4f} ({metrics['top10']*100:.2f}%)")
    print(f"Mean rank:     {metrics['mean_rank']:.2f}")
    print(f"Median rank:   {metrics['median_rank']:.1f}")
    print(f"MRR:           {metrics['mrr']:.4f}")
    print("=" * 50)

    # Save per-query results
    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "pair_id", "ground_relpath", "aerial_relpath", "rank",
            ])
            writer.writeheader()
            for i, rank in enumerate(ranks):
                writer.writerow({
                    "pair_id": embeddings["pair_ids"][i],
                    "ground_relpath": embeddings["ground_paths"][i],
                    "aerial_relpath": embeddings["aerial_paths"][i],
                    "rank": rank,
                })
        print(f"\nPer-query results saved to: {output_path}")


if __name__ == "__main__":
    main()
