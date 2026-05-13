from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from MarsCVFP.losses import masked_dense_cosine
from MarsCVFP.matching import pyramid_feature_census_score
from MarsCVFP.model import MCVN
from MarsCVFP.pds import PdsRgbRaster, read_hirise_crop_upsampled


def parse_configs(value: str) -> list[tuple[float, float]]:
    configs = []
    for item in value.split(","):
        if not item.strip():
            continue
        bias, search = item.split(":")
        configs.append((float(bias), float(search)))
    return configs


def direction_vector(name: str) -> tuple[float, float]:
    dirs = {
        "E": (1.0, 0.0),
        "W": (-1.0, 0.0),
        "N": (0.0, -1.0),
        "S": (0.0, 1.0),
        "NE": (math.sqrt(0.5), -math.sqrt(0.5)),
        "NW": (-math.sqrt(0.5), -math.sqrt(0.5)),
        "SE": (math.sqrt(0.5), math.sqrt(0.5)),
        "SW": (-math.sqrt(0.5), math.sqrt(0.5)),
    }
    if name not in dirs:
        raise ValueError(f"Unknown direction: {name}")
    return dirs[name]


def candidate_offsets(prior_sample_m: float, prior_line_m: float, search_m: float, step_m: float) -> list[tuple[float, float]]:
    half = search_m / 2.0
    values = np.arange(-half, half + 1e-6, step_m, dtype=np.float32)
    return [(float(prior_sample_m + ds), float(prior_line_m + dl)) for dl in values for ds in values]


def smooth_square_scores(scores: np.ndarray) -> np.ndarray:
    side = int(round(math.sqrt(len(scores))))
    if side * side != len(scores):
        return scores.copy()
    finite = np.isfinite(scores)
    if not finite.any():
        return scores.copy()
    floor = float(np.nanmin(scores[finite]) - 1.0)
    grid = np.where(finite, scores, floor).reshape(side, side)
    padded = np.pad(grid, 1, mode="edge")
    smoothed = (
        padded[:-2, :-2]
        + 2.0 * padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + 2.0 * padded[1:-1, :-2]
        + 4.0 * padded[1:-1, 1:-1]
        + 2.0 * padded[1:-1, 2:]
        + padded[2:, :-2]
        + 2.0 * padded[2:, 1:-1]
        + padded[2:, 2:]
    ) / 16.0
    return smoothed.reshape(-1)


def select_offset(
    scores: np.ndarray,
    offsets: list[tuple[float, float]],
    mode: str,
    top_k: int,
    temperature: float,
) -> tuple[float, float, int, float]:
    if mode in {"smooth_argmax", "smooth_topk_weighted"}:
        selection_scores = smooth_square_scores(scores)
    else:
        selection_scores = scores

    finite = np.isfinite(selection_scores)
    if not finite.any():
        raise ValueError("All candidate scores are invalid.")

    argmax_index = int(np.nanargmax(selection_scores))
    if mode in {"argmax", "smooth_argmax"}:
        sample_m, line_m = offsets[argmax_index]
        return float(sample_m), float(line_m), argmax_index, float(selection_scores[argmax_index])

    finite_indices = np.flatnonzero(finite)
    k = min(max(1, top_k), len(finite_indices))
    finite_scores = selection_scores[finite_indices]
    top_local = np.argpartition(finite_scores, -k)[-k:]
    top_indices = finite_indices[top_local]
    logits = selection_scores[top_indices].astype(np.float64)
    temp = max(float(temperature), 1e-6)
    logits = (logits - logits.max()) / temp
    weights = np.exp(logits)
    weights /= weights.sum()
    sample_m = float(sum(weights[i] * offsets[int(index)][0] for i, index in enumerate(top_indices)))
    line_m = float(sum(weights[i] * offsets[int(index)][1] for i, index in enumerate(top_indices)))
    return sample_m, line_m, argmax_index, float(selection_scores[argmax_index])


def image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def load_rgb(path: Path, transform) -> torch.Tensor:
    return transform(Image.open(path).convert("RGB"))


def load_mask(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    return (transforms.ToTensor()(image) > 0.5).float()


def highpass_gray(image: np.ndarray) -> np.ndarray:
    gray = image[:, :, :3].astype(np.float32).mean(axis=2)
    blur = np.asarray(Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)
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


@torch.no_grad()
def score_with_model(
    model: MCVN,
    rover_tensor: torch.Tensor,
    mask_tensor: torch.Tensor,
    candidates: list[np.ndarray],
    transform,
    device: torch.device,
    batch_size: int,
    score_mode: str,
) -> np.ndarray:
    rover_features = model.forward_features(rover_tensor[None].to(device))["dense"]
    mask_tensor = mask_tensor[None].to(device)
    scores: list[torch.Tensor] = []
    for start in range(0, len(candidates), batch_size):
        batch = torch.stack(
            [transform(Image.fromarray(candidate, mode="RGB")) for candidate in candidates[start : start + batch_size]],
            dim=0,
        ).to(device)
        cand_features = model.forward_features(batch)["dense"]
        rover_rep = rover_features.expand(cand_features.shape[0], -1, -1, -1)
        mask_rep = mask_tensor.expand(cand_features.shape[0], -1, -1, -1)
        if score_mode == "mcvn_cosine":
            batch_scores = masked_dense_cosine(rover_rep, cand_features, mask_rep)
        else:
            batch_scores = pyramid_feature_census_score(rover_rep, cand_features, mask_rep)
        scores.append(batch_scores.detach().cpu())
    return torch.cat(scores).numpy()


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_rows(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = list(rows[0].keys())
    if exists:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            existing_fieldnames = next(reader, [])
        if existing_fieldnames != fieldnames:
            raise ValueError(
                f"Output CSV schema mismatch for {path}. "
                "Use a new --output path or pass --no-resume-output."
            )
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def read_output_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def output_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str]:
    return (
        str(row["sample_id"]),
        str(row["bias_m"]),
        str(row["search_m"]),
        str(row["direction"]),
        str(row["step_m"]),
        str(row.get("selection_mode", "argmax")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MarsCVFP/MCVN localization with paper-style shifted priors.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--score-mode", choices=["mcvn_census", "mcvn_cosine", "rgb_highpass"], default="mcvn_census")
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/marscvfp_localization.csv"))
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--search-configs", default="5:25,10:30,20:40")
    parser.add_argument("--directions", default="E")
    parser.add_argument("--step-m", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument(
        "--selection-mode",
        choices=["argmax", "topk_weighted", "smooth_argmax", "smooth_topk_weighted"],
        default="argmax",
        help="How to convert the score grid into the final localization estimate.",
    )
    parser.add_argument("--selection-top-k", type=int, default=5)
    parser.add_argument("--selection-temperature", type=float, default=0.05)
    parser.add_argument(
        "--no-resume-output",
        action="store_true",
        help="Disable incremental resume and overwrite output at the end.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = image_transform(args.image_size)
    model = None
    if args.score_mode in {"mcvn_census", "mcvn_cosine"}:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for MCVN score modes")
        model, ckpt_args = load_checkpoint(args.checkpoint, device)
        args.image_size = int(ckpt_args.get("image_size", args.image_size))
        transform = image_transform(args.image_size)
        print(f"Loaded MCVN checkpoint: {args.checkpoint}")
    else:
        print("Using RGB high-pass baseline.")
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    output_rows: list[dict[str, Any]] = [] if args.no_resume_output else read_output_rows(args.output)
    completed = set() if args.no_resume_output else {output_key(row) for row in output_rows}
    if output_rows and not args.no_resume_output:
        print(f"Resuming output: {len(output_rows)} existing evaluations in {args.output}")
    root = Path(".").resolve()
    for row in tqdm(rows, desc="Localize"):
        rover_path = root / row["rover_dom_path"]
        mask_path = root / row["valid_mask_path"]
        rover_np = np.asarray(Image.open(rover_path).convert("RGB").resize((args.image_size, args.image_size)))
        mask_np = np.asarray(Image.open(mask_path).convert("L").resize((args.image_size, args.image_size), Image.Resampling.NEAREST)) > 127
        rover_tensor = load_rgb(rover_path, transform)
        mask_tensor = load_mask(mask_path, args.image_size)
        center_line = float(row["map_pixel_line"])
        center_sample = float(row["map_pixel_sample"])
        for bias_m, search_m in parse_configs(args.search_configs):
            for direction in [d.strip() for d in args.directions.split(",") if d.strip()]:
                eval_probe = {
                    "sample_id": row["sample_id"],
                    "bias_m": f"{bias_m:.3f}",
                    "search_m": f"{search_m:.3f}",
                    "direction": direction,
                    "step_m": f"{args.step_m:.3f}",
                    "selection_mode": args.selection_mode,
                }
                if output_key(eval_probe) in completed:
                    continue
                vx, vy = direction_vector(direction)
                prior_sample_m = vx * bias_m
                prior_line_m = vy * bias_m
                offsets = candidate_offsets(prior_sample_m, prior_line_m, search_m, args.step_m)
                candidates = [
                    read_hirise_crop_upsampled(
                        orbital,
                        center_sample=center_sample + off_s / args.orbital_mpp,
                        center_line=center_line + off_l / args.orbital_mpp,
                        output_size=args.image_size,
                        output_mpp=args.target_mpp,
                        source_mpp=args.orbital_mpp,
                    )
                    for off_s, off_l in offsets
                ]
                if args.score_mode in {"mcvn_census", "mcvn_cosine"}:
                    assert model is not None
                    scores = score_with_model(
                        model,
                        rover_tensor,
                        mask_tensor,
                        candidates,
                        transform,
                        device,
                        args.batch_size,
                        args.score_mode,
                    )
                else:
                    rover_hp = highpass_gray(rover_np)
                    scores = np.asarray([ncc(rover_hp, highpass_gray(candidate), mask_np) for candidate in candidates])
                best_index = int(np.nanargmax(scores))
                selected_sample_m, selected_line_m, selection_index, selected_score = select_offset(
                    scores,
                    offsets,
                    args.selection_mode,
                    args.selection_top_k,
                    args.selection_temperature,
                )
                argmax_sample_m, argmax_line_m = offsets[best_index]
                error_m = float(math.hypot(selected_sample_m, selected_line_m))
                result = {
                        "sample_id": row["sample_id"],
                        "stem": row["stem"],
                        "site": row["site"],
                        "drive": row["drive"],
                        "score_mode": args.score_mode,
                        "bias_m": f"{bias_m:.3f}",
                        "search_m": f"{search_m:.3f}",
                        "direction": direction,
                        "step_m": f"{args.step_m:.3f}",
                        "candidate_count": len(candidates),
                        "best_score": f"{float(scores[best_index]):.6f}",
                        "best_offset_sample_m": f"{selected_sample_m:.3f}",
                        "best_offset_line_m": f"{selected_line_m:.3f}",
                        "error_m": f"{error_m:.3f}",
                    }
                if args.selection_mode != "argmax":
                    result.update(
                        {
                            "selection_mode": args.selection_mode,
                            "selection_top_k": args.selection_top_k,
                            "selection_temperature": f"{args.selection_temperature:.6f}",
                            "selected_score": f"{selected_score:.6f}",
                            "selection_index": selection_index,
                            "argmax_offset_sample_m": f"{argmax_sample_m:.3f}",
                            "argmax_offset_line_m": f"{argmax_line_m:.3f}",
                        }
                    )
                output_rows.append(result)
                completed.add(output_key(result))
                if not args.no_resume_output:
                    append_rows([result], args.output)
    if not output_rows:
        raise RuntimeError("No evaluations produced.")
    if args.no_resume_output:
        write_rows(output_rows, args.output)
    print(f"Saved: {args.output}")
    for bias_m, search_m in parse_configs(args.search_configs):
        subset = [r for r in output_rows if abs(float(r["bias_m"]) - bias_m) < 1e-6 and abs(float(r["search_m"]) - search_m) < 1e-6]
        errors = np.asarray([float(r["error_m"]) for r in subset], dtype=np.float32)
        print(
            f"bias={bias_m:g}m search={search_m:g}m "
            f"mean={errors.mean():.3f} median={np.median(errors):.3f} "
            f"SR@0.5={float((errors <= 0.5).mean()):.3f} "
            f"SR@0.75={float((errors <= 0.75).mean()):.3f} "
            f"SR@1={float((errors <= 1.0).mean()):.3f}"
        )


if __name__ == "__main__":
    main()
