from __future__ import annotations

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key, "")
    if value in {"", "nan", "None"}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def per_fold_stats(rows: list[dict[str, Any]], thresholds: list[float]) -> dict[float, dict[str, float]]:
    """Returns {search_m: {metric: value}} for a single fold CSV."""
    by_search: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        search = finite(row, "search_m")
        error = finite(row, "error_m")
        if search is None or error is None:
            continue
        by_search[search].append(error)
    out: dict[float, dict[str, float]] = {}
    for search, errors in by_search.items():
        n = len(errors)
        stats = {
            "n": float(n),
            "mean_error_m": sum(errors) / n,
            "median_error_m": statistics.median(errors),
        }
        for thr in thresholds:
            stats[f"sr_{thr:g}"] = sum(1 for e in errors if e <= thr) / n
        out[search] = stats
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate per-fold localization CSVs into mean +/- std across folds."
    )
    parser.add_argument("--csv", action="append", type=Path, required=True, help="Per-fold localization CSV. Repeat for each fold.")
    parser.add_argument("--thresholds", default="0.5,0.75,1.0", help="Success-rate thresholds in metres.")
    parser.add_argument("--label", default="k-fold", help="Label printed in the header.")
    parser.add_argument("--latex", type=Path, default=None, help="Optional path to write a LaTeX table body.")
    args = parser.parse_args()

    thresholds = [float(t) for t in args.thresholds.split(",") if t.strip()]
    fold_stats = [per_fold_stats(read_rows(path), thresholds) for path in args.csv]
    searches = sorted({s for fs in fold_stats for s in fs})

    print(f"=== {args.label}: {len(args.csv)} fold ===")
    metrics = ["mean_error_m", "median_error_m"] + [f"sr_{t:g}" for t in thresholds]
    header = "search_m | " + " | ".join(f"{m}" for m in metrics)
    print(header)
    latex_lines: list[str] = []
    for search in searches:
        cells = []
        latex_cells = [f"{search:g} m"]
        for metric in metrics:
            vals = [fs[search][metric] for fs in fold_stats if search in fs and metric in fs[search]]
            mu, sd = mean_std(vals)
            if metric.endswith("_m"):
                cells.append(f"{mu:.3f}+/-{sd:.3f}")
                latex_cells.append(f"${mu:.3f} \\pm {sd:.3f}$")
            else:
                cells.append(f"{mu:.3f}+/-{sd:.3f}")
                latex_cells.append(f"${mu:.3f} \\pm {sd:.3f}$")
        n_vals = [fs[search]["n"] for fs in fold_stats if search in fs]
        print(f"{search:6g}m  | n_per_fold~{int(statistics.mean(n_vals))} | " + " | ".join(cells))
        latex_lines.append("        " + " & ".join(latex_cells) + r" \\")

    if args.latex is not None:
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        args.latex.write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
        print(f"\nLaTeX table body written to {args.latex}")


if __name__ == "__main__":
    main()
