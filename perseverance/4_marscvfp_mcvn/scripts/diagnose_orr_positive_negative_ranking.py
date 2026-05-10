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
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from tqdm import tqdm


from MarsCVFP.matching import pyramid_feature_census_score
from MarsCVFP.model import MCVN


def image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[MCVN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    model = MCVN(
        model=str(args.get("model", "mcvn_b")),
        image_size=int(args.get("image_size", 400)),
        pretrained_vit=False,
    ).to(device)
    state = checkpoint.get("teacher") or checkpoint.get("student")
    model.load_state_dict(state)
    model.eval()
    return model, args


def load_rgb_np(path: Path, image_size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((image_size, image_size)))


def load_mask_np(path: Path, image_size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)) > 127


def load_rgb_tensor(path: Path, transform) -> torch.Tensor:
    return transform(Image.open(path).convert("RGB"))


def load_mask_tensor(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    return (transforms.ToTensor()(image) > 0.5).float()


def highpass_gray(image: np.ndarray) -> np.ndarray:
    gray = image[:, :, :3].astype(np.float32).mean(axis=2)
    blur = np.asarray(
        Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(2.0)),
        dtype=np.float32,
    )
    return gray - blur


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool)
    if valid.sum() < 64:
        return float("-inf")
    av = a[valid].astype(np.float64)
    bv = b[valid].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    denom = math.sqrt(float(np.sum(av * av) * np.sum(bv * bv)))
    if denom <= 0:
        return float("-inf")
    return float(np.sum(av * bv) / denom)


def parse_negative_distances(value: str, count: int) -> list[float]:
    distances: list[float] = []
    for item in str(value or "").split("|"):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) != 3:
            continue
        try:
            sample = float(parts[1])
            line = float(parts[2])
        except ValueError:
            continue
        distances.append(math.hypot(sample, line))
    if len(distances) < count:
        distances.extend([float("nan")] * (count - len(distances)))
    return distances[:count]


def ranking_stats(scores: list[float]) -> dict[str, float]:
    positive = float(scores[0])
    negatives = [float(score) for score in scores[1:]]
    best_negative = max(negatives) if negatives else float("nan")
    rank = 1 + sum(score > positive for score in negatives)
    return {
        "positive_score": positive,
        "best_negative_score": best_negative,
        "margin": positive - best_negative,
        "rank": float(rank),
        "top1": 1.0 if rank == 1 else 0.0,
    }


def score_rgb(rover_path: Path, mask_path: Path, candidate_paths: list[Path], image_size: int) -> list[float]:
    rover = highpass_gray(load_rgb_np(rover_path, image_size))
    mask = load_mask_np(mask_path, image_size)
    return [ncc(rover, highpass_gray(load_rgb_np(path, image_size)), mask) for path in candidate_paths]


@torch.no_grad()
def score_mcvn(
    model: MCVN,
    rover_path: Path,
    mask_path: Path,
    candidate_paths: list[Path],
    transform,
    image_size: int,
    device: torch.device,
    batch_size: int,
) -> list[float]:
    rover = load_rgb_tensor(rover_path, transform)[None].to(device)
    mask = load_mask_tensor(mask_path, image_size)[None].to(device)
    rover_features = model.forward_features(rover)["dense"]
    scores: list[torch.Tensor] = []
    for start in range(0, len(candidate_paths), batch_size):
        batch_paths = candidate_paths[start : start + batch_size]
        candidates = torch.stack([load_rgb_tensor(path, transform) for path in batch_paths], dim=0).to(device)
        candidate_features = model.forward_features(candidates)["dense"]
        rover_rep = rover_features.expand(candidate_features.shape[0], -1, -1, -1)
        mask_rep = mask.expand(candidate_features.shape[0], -1, -1, -1)
        scores.append(pyramid_feature_census_score(rover_rep, candidate_features, mask_rep).detach().cpu())
    return [float(score) for score in torch.cat(scores).tolist()]


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("No rows to write.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]], prefix: str) -> str:
    ranks = np.asarray([float(row[f"{prefix}_rank"]) for row in rows], dtype=np.float32)
    top1 = np.asarray([float(row[f"{prefix}_top1"]) for row in rows], dtype=np.float32)
    margins = np.asarray([float(row[f"{prefix}_margin"]) for row in rows], dtype=np.float32)
    pos = np.asarray([float(row[f"{prefix}_positive_score"]) for row in rows], dtype=np.float32)
    neg = np.asarray([float(row[f"{prefix}_best_negative_score"]) for row in rows], dtype=np.float32)
    return (
        f"{prefix}: top1={top1.mean():.4f} mean_rank={ranks.mean():.3f} "
        f"median_rank={float(np.median(ranks)):.1f} mean_margin={margins.mean():+.5f} "
        f"margin>0={(margins > 0).mean():.4f} pos={pos.mean():+.5f} best_neg={neg.mean():+.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose whether ORR positives are ranked above generated negatives by RGB and optionally MCVN."
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/positive_negative_ranking.csv"))
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    root = Path(".").resolve()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        input_rows = list(csv.DictReader(handle))
    if args.max_samples > 0:
        input_rows = input_rows[: args.max_samples]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    transform = image_transform(args.image_size)
    if args.checkpoint is not None:
        model, ckpt_args = load_checkpoint(args.checkpoint, device)
        args.image_size = int(ckpt_args.get("image_size", args.image_size))
        transform = image_transform(args.image_size)
        print(f"Loaded MCVN checkpoint: {args.checkpoint}")
    else:
        print("No MCVN checkpoint supplied; running RGB/high-pass only.")

    rows: list[dict[str, Any]] = []
    for row in tqdm(input_rows, desc="Rank positives"):
        rover_path = root / row["rover_dom_path"]
        mask_path = root / row["valid_mask_path"]
        negative_paths = [root / item for item in row["hirise_negative_paths"].split("|") if item]
        candidate_paths = [root / row["hirise_positive_path"], *negative_paths]
        neg_distances = parse_negative_distances(row.get("negative_offsets_ratio_sample_line_m", ""), len(negative_paths))
        out: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "stem": row.get("stem", ""),
            "site": row.get("site", ""),
            "drive": row.get("drive", ""),
            "mask_fraction": row.get("mask_fraction", ""),
            "negative_distances_m": "|".join(f"{value:.3f}" for value in neg_distances),
        }

        rgb_scores = score_rgb(rover_path, mask_path, candidate_paths, args.image_size)
        rgb_stats = ranking_stats(rgb_scores)
        out.update({f"rgb_{key}": f"{value:.6f}" for key, value in rgb_stats.items()})
        out["rgb_scores"] = "|".join(f"{score:.6f}" for score in rgb_scores)

        if model is not None:
            mcvn_scores = score_mcvn(
                model,
                rover_path,
                mask_path,
                candidate_paths,
                transform,
                args.image_size,
                device,
                args.batch_size,
            )
            mcvn_stats = ranking_stats(mcvn_scores)
            out.update({f"mcvn_{key}": f"{value:.6f}" for key, value in mcvn_stats.items()})
            out["mcvn_scores"] = "|".join(f"{score:.6f}" for score in mcvn_scores)

        rows.append(out)

    write_rows(rows, args.output)
    print(f"Saved: {args.output}")
    print(summarize(rows, "rgb"))
    if model is not None:
        print(summarize(rows, "mcvn"))


if __name__ == "__main__":
    main()
