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

try:
    import cv2
except ImportError:  # Optional dependency: only needed for SIFT/ORB baselines.
    cv2 = None


from MarsCVFP.losses import masked_dense_cosine
from MarsCVFP.matching import pyramid_feature_census_score
from MarsCVFP.model import MCVN, DinoDenseEncoder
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


def format_float(value: float, digits: int = 6) -> str:
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.{digits}f}"


def confidence_metrics(
    scores: np.ndarray,
    offsets: list[tuple[float, float]],
    temperature: float,
    top_k: int = 5,
) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(values)
    count = int(finite.sum())
    if count == 0:
        return {
            "confidence_finite_candidates": 0.0,
            "confidence_p_max": float("nan"),
            "confidence_peakiness": float("nan"),
            "confidence_entropy_norm": float("nan"),
            "confidence_ess": float("nan"),
            "confidence_ess_fraction": float("nan"),
            "confidence_score_margin": float("nan"),
            "confidence_score_z": float("nan"),
            "confidence_top2_distance_m": float("nan"),
            "confidence_top5_spread_m": float("nan"),
        }

    finite_indices = np.flatnonzero(finite)
    finite_scores = values[finite_indices]
    order = finite_indices[np.argsort(finite_scores)[::-1]]
    best_index = int(order[0])
    best_score = float(values[best_index])
    second_score = float(values[int(order[1])]) if len(order) > 1 else float("nan")
    margin = best_score - second_score if math.isfinite(second_score) else float("nan")

    mean = float(finite_scores.mean())
    std = float(finite_scores.std())
    z_score = (best_score - mean) / std if std > 1e-12 else 0.0

    temp = max(float(temperature), 1e-6)
    logits = (finite_scores - float(finite_scores.max())) / temp
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum()
    p_max = float(probabilities[int(np.argmax(finite_scores))])
    entropy = float(-(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum())
    entropy_norm = entropy / math.log(count) if count > 1 else 0.0
    ess = float(1.0 / np.sum(probabilities * probabilities))
    ess_fraction = ess / count

    if len(order) > 1:
        best_sample, best_line = offsets[best_index]
        second_sample, second_line = offsets[int(order[1])]
        top2_distance = float(math.hypot(best_sample - second_sample, best_line - second_line))
    else:
        top2_distance = float("nan")

    k = min(max(1, int(top_k)), len(order))
    best_sample, best_line = offsets[best_index]
    top_distances = [
        math.hypot(offsets[int(index)][0] - best_sample, offsets[int(index)][1] - best_line)
        for index in order[:k]
    ]
    topk_spread = float(np.mean(top_distances)) if top_distances else float("nan")

    return {
        "confidence_finite_candidates": float(count),
        "confidence_p_max": p_max,
        "confidence_peakiness": 1.0 - entropy_norm,
        "confidence_entropy_norm": entropy_norm,
        "confidence_ess": ess,
        "confidence_ess_fraction": ess_fraction,
        "confidence_score_margin": margin,
        "confidence_score_z": z_score,
        "confidence_top2_distance_m": top2_distance,
        "confidence_top5_spread_m": topk_spread,
    }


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


def grayscale(image: np.ndarray) -> np.ndarray:
    return image[:, :, :3].astype(np.float32).mean(axis=2)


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


_BIT_COUNT = np.asarray([bin(value).count("1") for value in range(256)], dtype=np.uint8)


def census_descriptor(gray: np.ndarray) -> np.ndarray:
    center = gray[1:-1, 1:-1]
    descriptor = np.zeros(center.shape, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(
        [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    ):
        neighbor = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        descriptor |= ((neighbor >= center).astype(np.uint8) << bit)
    return descriptor


def eroded_mask(mask: np.ndarray) -> np.ndarray:
    valid = mask.astype(bool)
    result = valid[1:-1, 1:-1].copy()
    for dy, dx in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
        result &= valid[1 + dy : valid.shape[0] - 1 + dy, 1 + dx : valid.shape[1] - 1 + dx]
    return result


def census_similarity(a_gray: np.ndarray, b_gray: np.ndarray, mask: np.ndarray) -> float:
    valid = eroded_mask(mask)
    if valid.sum() < 64:
        return float("-inf")
    a_desc = census_descriptor(a_gray)
    b_desc = census_descriptor(b_gray)
    hamming = _BIT_COUNT[np.bitwise_xor(a_desc[valid], b_desc[valid])].astype(np.float32)
    return float(1.0 - hamming.mean() / 8.0)


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.sqrt(gx * gx + gy * gy)


def finite_mean_scores(score_arrays: list[np.ndarray]) -> np.ndarray:
    stacked = np.stack(score_arrays, axis=0).astype(np.float32)
    stacked[~np.isfinite(stacked)] = np.nan
    valid = np.isfinite(stacked).any(axis=0)
    means = np.full(stacked.shape[1], float("-inf"), dtype=np.float32)
    means[valid] = np.nanmean(stacked[:, valid], axis=0)
    return means


def resize_gray(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray.astype(np.float32, copy=False)
    height, width = gray.shape
    new_size = (max(4, int(round(width * scale))), max(4, int(round(height * scale))))
    image = Image.fromarray(gray.astype(np.float32), mode="F")
    return np.asarray(image.resize(new_size, Image.Resampling.BILINEAR), dtype=np.float32)


def resize_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return mask.astype(bool, copy=False)
    height, width = mask.shape
    new_size = (max(4, int(round(width * scale))), max(4, int(round(height * scale))))
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(image.resize(new_size, Image.Resampling.NEAREST)) > 127


def multiscale_census_scores(
    rover_gray: np.ndarray,
    candidates: list[np.ndarray],
    mask_np: np.ndarray,
    scales: tuple[float, ...] = (1.0, 0.5, 0.25),
    weights: tuple[float, ...] = (0.5, 0.3, 0.2),
) -> np.ndarray:
    scale_scores: list[np.ndarray] = []
    scale_valids: list[np.ndarray] = []
    for scale, weight in zip(scales, weights):
        scaled_rover = resize_gray(rover_gray, scale)
        scaled_mask = resize_mask(mask_np, scale)
        scores = np.asarray(
            [
                census_similarity(
                    scaled_rover,
                    resize_gray(grayscale(candidate), scale),
                    scaled_mask,
                )
                for candidate in candidates
            ],
            dtype=np.float32,
        )
        finite = np.isfinite(scores)
        weighted = np.zeros_like(scores, dtype=np.float32)
        weighted[finite] = scores[finite] * float(weight)
        scale_scores.append(weighted)
        scale_valids.append(finite)
    summed = np.sum(np.stack(scale_scores, axis=0), axis=0)
    valid_weight = np.zeros_like(summed, dtype=np.float32)
    for finite, weight in zip(scale_valids, weights):
        valid_weight += finite.astype(np.float32) * float(weight)
    valid = valid_weight > 0
    result = np.full_like(summed, float("-inf"), dtype=np.float32)
    result[valid] = summed[valid] / valid_weight[valid]
    return result


def score_rgb_baselines(
    rover_np: np.ndarray,
    candidates: list[np.ndarray],
    mask_np: np.ndarray,
    score_mode: str,
) -> np.ndarray:
    rover_gray = grayscale(rover_np)
    if score_mode == "rgb_ncc":
        return np.asarray([ncc(rover_gray, grayscale(candidate), mask_np) for candidate in candidates])
    if score_mode == "rgb_highpass":
        rover_hp = highpass_gray(rover_np)
        return np.asarray([ncc(rover_hp, highpass_gray(candidate), mask_np) for candidate in candidates])
    if score_mode == "rgb_census":
        return np.asarray([census_similarity(rover_gray, grayscale(candidate), mask_np) for candidate in candidates])
    if score_mode == "rgb_multiscale_census":
        return multiscale_census_scores(rover_gray, candidates, mask_np)
    if score_mode == "rgb_hybrid":
        rover_hp = highpass_gray(rover_np)
        rover_grad = gradient_magnitude(rover_gray)
        census_scores = np.asarray([census_similarity(rover_gray, grayscale(candidate), mask_np) for candidate in candidates])
        hp_scores = np.asarray([ncc(rover_hp, highpass_gray(candidate), mask_np) for candidate in candidates])
        grad_scores = np.asarray([ncc(rover_grad, gradient_magnitude(grayscale(candidate)), mask_np) for candidate in candidates])
        return finite_mean_scores([census_scores, hp_scores, grad_scores])
    raise ValueError(f"Unsupported RGB baseline: {score_mode}")


def keypoint_match_score(
    detector: Any,
    rover_keypoints: Any,
    rover_desc: np.ndarray | None,
    candidate_gray_u8: np.ndarray,
    norm_type: int,
) -> float:
    cand_keypoints, cand_desc = detector.detectAndCompute(candidate_gray_u8, None)
    if rover_desc is None or cand_desc is None or len(rover_keypoints) < 4 or len(cand_keypoints) < 4:
        return 0.0
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    matches = matcher.knnMatch(rover_desc, cand_desc, k=2)
    good = []
    for pair in matches:
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            good.append(first)
    if len(good) < 4:
        return float(len(good))
    src = np.float32([rover_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([cand_keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, inlier_mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if inlier_mask is None:
        return float(len(good))
    inliers = int(inlier_mask.sum())
    return float(inliers + 0.01 * len(good))


def score_keypoint_baseline(
    rover_np: np.ndarray,
    candidates: list[np.ndarray],
    mask_np: np.ndarray,
    score_mode: str,
    workers: int = 1,
) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError(
            f"--score-mode {score_mode} requires OpenCV. Install it with: "
            ".\\.conda\\python.exe -m pip install opencv-python-headless"
        )
    rover_gray_u8 = np.clip(grayscale(rover_np), 0, 255).astype(np.uint8)
    mask_u8 = (mask_np.astype(np.uint8) * 255)
    if score_mode == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("This OpenCV build does not provide SIFT_create; use --score-mode orb instead.")
        detector = cv2.SIFT_create(nfeatures=1000)
        norm_type = cv2.NORM_L2
    elif score_mode == "orb":
        detector = cv2.ORB_create(nfeatures=1500, fastThreshold=8)
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unsupported keypoint baseline: {score_mode}")
    # Detect rover keypoints/descriptors once; identical across all candidates of this sample.
    rover_keypoints, rover_desc = detector.detectAndCompute(rover_gray_u8, mask_u8)
    cand_grays = [np.clip(grayscale(candidate), 0, 255).astype(np.uint8) for candidate in candidates]

    def score_one(candidate_gray_u8: np.ndarray) -> float:
        return keypoint_match_score(detector, rover_keypoints, rover_desc, candidate_gray_u8, norm_type)

    if workers > 1:
        # OpenCV releases the GIL inside detectAndCompute/BFMatcher, so threads scale on CPU cores.
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            scores = list(pool.map(score_one, cand_grays))
    else:
        scores = [score_one(g) for g in cand_grays]
    return np.asarray(scores, dtype=np.float32)


def load_checkpoint(path: Path, device: torch.device) -> tuple[MCVN, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    model_name = str(args.get("model", "mcvn_b"))
    if model_name == "dinov2_s":
        model = DinoDenseEncoder(
            image_size=int(args.get("image_size", 392)),
            pretrained=False,
        ).to(device)
    else:
        model = MCVN(
            model=model_name,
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
            merged_fieldnames = list(existing_fieldnames)
            merged_fieldnames.extend(name for name in fieldnames if name not in merged_fieldnames)
            existing_rows = read_output_rows(path)
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=merged_fieldnames)
                writer.writeheader()
                writer.writerows(
                    {name: row.get(name, "") for name in merged_fieldnames}
                    for row in existing_rows
                )
            fieldnames = merged_fieldnames
    rows = [{name: row.get(name, "") for name in fieldnames} for row in rows]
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


def output_key(row: dict[str, Any]) -> tuple[str, str, str, str, str, str, str]:
    return (
        str(row["sample_id"]),
        str(row.get("score_mode", "")),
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
    parser.add_argument(
        "--score-mode",
        choices=[
            "mcvn_census",
            "mcvn_cosine",
            "rgb_ncc",
            "rgb_highpass",
            "rgb_census",
            "rgb_multiscale_census",
            "rgb_hybrid",
            "sift",
            "orb",
        ],
        default="mcvn_census",
    )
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
    parser.add_argument(
        "--keypoint-workers",
        type=int,
        default=1,
        help="Threads for SIFT/ORB candidate scoring (OpenCV releases the GIL). Try os.cpu_count().",
    )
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
        "--confidence-temperature",
        type=float,
        default=0.1,
        help="Softmax temperature used only to compute confidence metrics from the score grid.",
    )
    parser.add_argument(
        "--confidence-top-k",
        type=int,
        default=5,
        help="Number of top candidates used by confidence_top5_spread_m.",
    )
    parser.add_argument(
        "--no-resume-output",
        action="store_true",
        help="Disable incremental resume and overwrite output at the end.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = image_transform(args.image_size)
    model = None
    mcvn_modes = {"mcvn_census", "mcvn_cosine"}
    rgb_modes = {"rgb_ncc", "rgb_highpass", "rgb_census", "rgb_multiscale_census", "rgb_hybrid"}
    keypoint_modes = {"sift", "orb"}
    if args.score_mode in mcvn_modes:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for MCVN score modes")
        model, ckpt_args = load_checkpoint(args.checkpoint, device)
        args.image_size = int(ckpt_args.get("image_size", args.image_size))
        transform = image_transform(args.image_size)
        print(f"Loaded MCVN checkpoint: {args.checkpoint}")
    elif args.score_mode in rgb_modes:
        print(f"Using classical {args.score_mode} baseline.")
    elif args.score_mode in keypoint_modes:
        print(f"Using classical {args.score_mode.upper()} keypoint baseline.")
    else:
        raise ValueError(f"Unsupported score mode: {args.score_mode}")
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
                    "score_mode": args.score_mode,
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
                if args.score_mode in mcvn_modes:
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
                elif args.score_mode in rgb_modes:
                    scores = score_rgb_baselines(rover_np, candidates, mask_np, args.score_mode)
                else:
                    scores = score_keypoint_baseline(
                        rover_np, candidates, mask_np, args.score_mode, args.keypoint_workers
                    )
                best_index = int(np.nanargmax(scores))
                selected_sample_m, selected_line_m, selection_index, selected_score = select_offset(
                    scores,
                    offsets,
                    args.selection_mode,
                    args.selection_top_k,
                    args.selection_temperature,
                )
                confidence = confidence_metrics(
                    scores,
                    offsets,
                    args.confidence_temperature,
                    top_k=args.confidence_top_k,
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
                        "selection_mode": args.selection_mode,
                        "selection_top_k": args.selection_top_k,
                        "selection_temperature": f"{args.selection_temperature:.6f}",
                        "candidate_count": len(candidates),
                        "best_score": f"{float(scores[best_index]):.6f}",
                        "best_offset_sample_m": f"{selected_sample_m:.3f}",
                        "best_offset_line_m": f"{selected_line_m:.3f}",
                        "error_m": f"{error_m:.3f}",
                        "selected_score": f"{selected_score:.6f}",
                        "selection_index": selection_index,
                        "argmax_offset_sample_m": f"{argmax_sample_m:.3f}",
                        "argmax_offset_line_m": f"{argmax_line_m:.3f}",
                        "confidence_temperature": f"{args.confidence_temperature:.6f}",
                        "confidence_finite_candidates": int(confidence["confidence_finite_candidates"]),
                        "confidence_p_max": format_float(confidence["confidence_p_max"]),
                        "confidence_peakiness": format_float(confidence["confidence_peakiness"]),
                        "confidence_entropy_norm": format_float(confidence["confidence_entropy_norm"]),
                        "confidence_ess": format_float(confidence["confidence_ess"]),
                        "confidence_ess_fraction": format_float(confidence["confidence_ess_fraction"]),
                        "confidence_score_margin": format_float(confidence["confidence_score_margin"]),
                        "confidence_score_z": format_float(confidence["confidence_score_z"]),
                        "confidence_top2_distance_m": format_float(confidence["confidence_top2_distance_m"], digits=3),
                        "confidence_top5_spread_m": format_float(confidence["confidence_top5_spread_m"], digits=3),
                    }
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
        confidence_values = [float(r["confidence_p_max"]) for r in subset if "confidence_p_max" in r and r["confidence_p_max"] not in {"", "nan"}]
        entropy_values = [
            float(r["confidence_entropy_norm"])
            for r in subset
            if "confidence_entropy_norm" in r and r["confidence_entropy_norm"] not in {"", "nan"}
        ]
        margin_values = [
            float(r["confidence_score_margin"])
            for r in subset
            if "confidence_score_margin" in r and r["confidence_score_margin"] not in {"", "nan"}
        ]
        if confidence_values and entropy_values and margin_values:
            print(
                f"  confidence p_max={np.mean(confidence_values):.3f} "
                f"entropy={np.mean(entropy_values):.3f} "
                f"margin={np.mean(margin_values):+.4f}"
            )


if __name__ == "__main__":
    main()
