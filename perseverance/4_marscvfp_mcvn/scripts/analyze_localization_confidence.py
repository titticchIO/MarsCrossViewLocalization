from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite_float(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key, "")
    if value in {"", "nan", "None"}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denom = math.sqrt(float(np.sum(x_centered * x_centered) * np.sum(y_centered * y_centered)))
    if denom <= 0:
        return float("nan")
    return float(np.sum(x_centered * y_centered) / denom)


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def summarize_subset(
    rows: list[dict[str, Any]],
    metric: str,
    error_threshold_m: float,
    top_fractions: list[float],
) -> list[dict[str, Any]]:
    pairs: list[tuple[float, float]] = []
    for row in rows:
        confidence = finite_float(row, metric)
        error = finite_float(row, "error_m")
        if confidence is None or error is None:
            continue
        pairs.append((confidence, error))
    if not pairs:
        return []

    values = np.asarray([pair[0] for pair in pairs], dtype=np.float64)
    errors = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    order = np.argsort(values)[::-1]

    summaries = [
        {
            "search_m": rows[0].get("search_m", ""),
            "subset": "all",
            "coverage": 1.0,
            "count": int(errors.size),
            "metric_mean": float(values.mean()),
            "metric_min": float(values.min()),
            "metric_max": float(values.max()),
            "mean_error_m": float(errors.mean()),
            "median_error_m": float(np.median(errors)),
            f"sr_at_{error_threshold_m:g}m": float((errors <= error_threshold_m).mean()),
            "pearson_metric_error": pearson(values, errors),
            "spearman_metric_error": spearman(values, errors),
        }
    ]
    for fraction in top_fractions:
        keep = max(1, int(math.ceil(errors.size * fraction)))
        selected = order[:keep]
        selected_values = values[selected]
        selected_errors = errors[selected]
        summaries.append(
            {
                "search_m": rows[0].get("search_m", ""),
                "subset": f"top_{fraction:.2f}",
                "coverage": float(fraction),
                "count": int(selected_errors.size),
                "metric_mean": float(selected_values.mean()),
                "metric_min": float(selected_values.min()),
                "metric_max": float(selected_values.max()),
                "mean_error_m": float(selected_errors.mean()),
                "median_error_m": float(np.median(selected_errors)),
                f"sr_at_{error_threshold_m:g}m": float((selected_errors <= error_threshold_m).mean()),
                "pearson_metric_error": float("nan"),
                "spearman_metric_error": float("nan"),
            }
        )
    return summaries


def format_row(row: dict[str, Any], error_threshold_m: float) -> str:
    sr_key = f"sr_at_{error_threshold_m:g}m"
    return (
        f"search={float(row['search_m']):g}m {row['subset']} "
        f"coverage={float(row['coverage']):.2f} n={int(row['count'])} "
        f"mean={float(row['mean_error_m']):.3f} median={float(row['median_error_m']):.3f} "
        f"SR@{error_threshold_m:g}={float(row[sr_key]):.3f} "
        f"metric={float(row['metric_mean']):.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze localization confidence against metric error.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--metric",
        default="confidence_peakiness",
        choices=[
            "confidence_peakiness",
            "confidence_p_max",
            "confidence_score_margin",
            "confidence_score_z",
        ],
    )
    parser.add_argument("--error-threshold-m", type=float, default=1.0)
    parser.add_argument("--top-fractions", default="0.75,0.5,0.25")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rows = read_rows(args.csv)
    fractions = [float(item) for item in args.top_fractions.split(",") if item.strip()]
    search_values = sorted({row.get("search_m", "") for row in rows}, key=lambda value: float(value or 0))
    output_rows: list[dict[str, Any]] = []
    print(f"Confidence metric: {args.metric}")
    for search_m in search_values:
        subset = [row for row in rows if row.get("search_m", "") == search_m]
        summaries = summarize_subset(subset, args.metric, args.error_threshold_m, fractions)
        if not summaries:
            print(f"search={search_m}: no confidence values found")
            continue
        output_rows.extend(summaries)
        all_row = summaries[0]
        print(
            format_row(all_row, args.error_threshold_m)
            + f" pearson={float(all_row['pearson_metric_error']):+.3f}"
            + f" spearman={float(all_row['spearman_metric_error']):+.3f}"
        )
        for row in summaries[1:]:
            print("  " + format_row(row, args.error_threshold_m))

    if args.output and output_rows:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(output_rows[0].keys())
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
