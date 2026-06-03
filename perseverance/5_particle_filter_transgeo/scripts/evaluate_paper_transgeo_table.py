from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


DEFAULT_EXPERIMENTS = [
    (
        "synthetic_rgb_to_synthetic_rgb",
        "log/paper_transgeo_synthetic_rgb/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/synthetic_rgb_val.csv",
    ),
    (
        "synthetic_rgb_to_real_rgb",
        "log/paper_transgeo_synthetic_rgb/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/real_rgb_val.csv",
    ),
    (
        "real_rgb_to_real_rgb",
        "log/paper_transgeo_real_rgb/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/real_rgb_val.csv",
    ),
    (
        "synthetic_plus_real_rgb_to_real_rgb",
        "log/paper_transgeo_synthetic_rgb_finetune_real_rgb/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/real_rgb_val.csv",
    ),
    (
        "synthetic_mask_to_synthetic_mask",
        "log/paper_transgeo_synthetic_mask/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/synthetic_mask_val.csv",
    ),
    (
        "synthetic_mask_to_real_mask",
        "log/paper_transgeo_synthetic_mask/best_val_top1.pt",
        "zenodo_crossview_pairs/mapping/real_mask_val.csv",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the retrieval experiments needed for the paper-style table."
    )
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="perseverance/5_particle_filter_transgeo/mapping/results/retrieval/paper_transgeo_table")
    parser.add_argument("--summary-csv", default="perseverance/5_particle_filter_transgeo/mapping/results/retrieval/paper_transgeo_table_summary.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_metric_lines(stdout: str) -> dict[str, str]:
    metrics = {}
    for line in stdout.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        normalised = key.strip().lower().replace("-", "").replace("%", "pct").replace(" ", "_")
        metrics[normalised] = value.strip()
    return metrics


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, checkpoint, csv_path in DEFAULT_EXPERIMENTS:
        output_csv = output_dir / f"{name}.csv"
        command = [
            sys.executable,
            "-m",
            "PaperTransGeo.evaluate_retrieval",
            "--checkpoint",
            checkpoint,
            "--csv",
            csv_path,
            "--root-dir",
            args.root_dir,
            "--output",
            str(output_csv),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
        ]
        if args.dry_run:
            print(" ".join(command))
            continue
        phase_src = Path(__file__).resolve().parents[1] / "src"
        shared_src = Path(__file__).resolve().parents[2] / "_shared" / "src"
        existing_pp = __import__("os").environ.get("PYTHONPATH", "")
        py_path = __import__("os").pathsep.join(
            [str(phase_src), str(shared_src)] + ([existing_pp] if existing_pp else [])
        )
        completed = subprocess.run(
            command,
            check=True,
            text=True,
            capture_output=True,
            env={**__import__("os").environ, "PYTHONPATH": py_path},
        )
        print(completed.stdout)
        metrics = parse_metric_lines(completed.stdout)
        rows.append(
            {
                "experiment": name,
                "checkpoint": checkpoint,
                "csv": csv_path,
                "top1": metrics.get("top1", ""),
                "top5": metrics.get("top5", ""),
                "top1pct": metrics.get("top1pct", ""),
                "top20pct": metrics.get("top20pct", ""),
                "mean_rank": metrics.get("mean_rank", ""),
                "mrr": metrics.get("mrr", ""),
                "mean_similarity_separation": metrics.get(
                    "mean_similarity_separation",
                    "",
                ),
                "output": str(output_csv),
            }
        )

    if args.dry_run:
        return
    summary_csv = Path(args.summary_csv)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "experiment",
            "checkpoint",
            "csv",
            "top1",
            "top5",
            "top1pct",
            "top20pct",
            "mean_rank",
            "mrr",
            "mean_similarity_separation",
            "output",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary: {summary_csv}")


if __name__ == "__main__":
    main()
