from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def visual_metrics(row: dict[str, str], root: Path, image_size: int) -> dict[str, float]:
    rover = Image.open(root / row["rover_dom_path"]).convert("L").resize((image_size, image_size))
    mask = Image.open(root / row["valid_mask_path"]).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    gray = np.asarray(rover, dtype=np.float32)
    valid = np.asarray(mask, dtype=np.uint8) > 127
    if valid.sum() < 64:
        return {
            "computed_mask_fraction": float(valid.mean()),
            "contrast_std": 0.0,
            "edge_density": 0.0,
            "gradient_mean": 0.0,
        }
    values = gray[valid]
    contrast_std = float(values.std())
    sx = np.zeros_like(gray)
    sy = np.zeros_like(gray)
    sx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    sy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    grad = np.sqrt(sx * sx + sy * sy)
    valid_grad = grad[valid]
    gradient_mean = float(valid_grad.mean())
    # Robust edge criterion, independent of absolute brightness scaling.
    threshold = max(8.0, float(np.percentile(valid_grad, 75)))
    edge_density = float((valid_grad > threshold).mean())
    return {
        "computed_mask_fraction": float(valid.mean()),
        "contrast_std": contrast_std,
        "edge_density": edge_density,
        "gradient_mean": gradient_mean,
    }


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float32), q))


def enrich_rows(rows: list[dict[str, str]], root: Path, image_size: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        metrics = visual_metrics(row, root, image_size)
        merged: dict[str, Any] = dict(row)
        merged.update({key: f"{value:.6f}" for key, value in metrics.items()})
        out.append(merged)
    return out


def filter_structured(
    rows: list[dict[str, Any]],
    min_mask_fraction: float,
    contrast_threshold: float,
    edge_threshold: float,
) -> list[dict[str, Any]]:
    structured: list[dict[str, Any]] = []
    for row in rows:
        mask_fraction = float(row.get("mask_fraction") or row.get("computed_mask_fraction") or 0.0)
        contrast = float(row["contrast_std"])
        edge = float(row["edge_density"])
        is_structured = (
            mask_fraction >= min_mask_fraction
            and contrast >= contrast_threshold
            and edge >= edge_threshold
        )
        row = dict(row)
        row["structured_scene"] = "1" if is_structured else "0"
        row["structured_reason"] = (
            f"mask>={min_mask_fraction:.3f};contrast>={contrast_threshold:.3f};edge>={edge_threshold:.6f}"
        )
        if is_structured:
            structured.append(row)
    return structured


def mark_structured(
    rows: list[dict[str, Any]],
    min_mask_fraction: float,
    contrast_threshold: float,
    edge_threshold: float,
) -> list[dict[str, Any]]:
    marked: list[dict[str, Any]] = []
    for row in rows:
        mask_fraction = float(row.get("mask_fraction") or row.get("computed_mask_fraction") or 0.0)
        contrast = float(row["contrast_std"])
        edge = float(row["edge_density"])
        is_structured = (
            mask_fraction >= min_mask_fraction
            and contrast >= contrast_threshold
            and edge >= edge_threshold
        )
        out = dict(row)
        out["structured_scene"] = "1" if is_structured else "0"
        out["structured_reason"] = (
            f"mask>={min_mask_fraction:.3f};contrast>={contrast_threshold:.3f};edge>={edge_threshold:.6f}"
        )
        marked.append(out)
    return marked


def main() -> None:
    parser = argparse.ArgumentParser(description="Create structured-scene ORR subsets using transparent visual-quality metrics.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--hard-output", type=Path, default=None, help="Optional output CSV with rows not selected as structured.")
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--min-mask-fraction", type=float, default=0.6)
    parser.add_argument("--contrast-percentile", type=float, default=50.0)
    parser.add_argument("--edge-percentile", type=float, default=50.0)
    parser.add_argument("--contrast-threshold", type=float, default=None)
    parser.add_argument("--edge-threshold", type=float, default=None)
    args = parser.parse_args()

    root = Path(".").resolve()
    rows = enrich_rows(read_rows(args.input), root, args.image_size)
    eligible = [
        row for row in rows
        if float(row.get("mask_fraction") or row.get("computed_mask_fraction") or 0.0) >= args.min_mask_fraction
    ]
    if not eligible:
        raise RuntimeError("No rows satisfy the minimum mask fraction.")
    contrast_threshold = (
        args.contrast_threshold
        if args.contrast_threshold is not None
        else percentile([float(row["contrast_std"]) for row in eligible], args.contrast_percentile)
    )
    edge_threshold = (
        args.edge_threshold
        if args.edge_threshold is not None
        else percentile([float(row["edge_density"]) for row in eligible], args.edge_percentile)
    )
    marked_rows = mark_structured(rows, args.min_mask_fraction, contrast_threshold, edge_threshold)
    structured = [row for row in marked_rows if row["structured_scene"] == "1"]
    hard = [row for row in marked_rows if row["structured_scene"] != "1"]
    if args.metrics_output:
        write_rows(marked_rows, args.metrics_output)
    write_rows(structured, args.output)
    if args.hard_output:
        write_rows(hard, args.hard_output)
    print(f"Input rows: {len(rows)}")
    print(f"Mask eligible: {len(eligible)}")
    print(f"Structured rows: {len(structured)}")
    if args.hard_output:
        print(f"Hard complement rows: {len(hard)}")
    print(f"Contrast threshold: {contrast_threshold:.3f}")
    print(f"Edge threshold: {edge_threshold:.6f}")
    print(f"Output: {args.output}")
    if args.metrics_output:
        print(f"Metrics output: {args.metrics_output}")
    if args.hard_output:
        print(f"Hard output: {args.hard_output}")


if __name__ == "__main__":
    main()
