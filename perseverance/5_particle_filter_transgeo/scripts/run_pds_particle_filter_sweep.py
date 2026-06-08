from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run repeated PDS particle-filter evaluations over fixed seeds."
    )
    parser.add_argument(
        "--sequence-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_pf_test_min5m.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "log/pds_transgeo_crop512_pfclean_buffer25_neartime10_geo10_25_e80/"
            "best_val_local_top1.pt"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("perseverance/5_particle_filter_transgeo/mapping"))
    parser.add_argument("--output-prefix", default="pf_stability_pftest_geo10_25")
    parser.add_argument("--seeds", default="111,123,222,456,789")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--num-particles", type=int, default=500)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k-observations", type=int, default=3)
    parser.add_argument("--measurement-fusion", default="always")
    parser.add_argument("--measurement-prior-scale-m", type=float, default=25.0)
    parser.add_argument("--measurement-min-weight", type=float, default=0.0)
    parser.add_argument("--sigma-translation-m", type=float, default=5.0)
    parser.add_argument("--sigma-heading-deg", type=float, default=15.0)
    parser.add_argument("--odometry-noise-mode", default="control")
    parser.add_argument("--process-translation-m", type=float, default=1.0)
    parser.add_argument("--ground-mode", default="single")
    parser.add_argument("--distance-thresholds-m", default="5,10,25,50,100")
    return parser.parse_args()


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def run_eval(args: argparse.Namespace, seed: int, method: str, output: Path) -> None:
    eval_script = Path(__file__).resolve().parent / "evaluate_pds_particle_filter.py"
    command = [
        str(args.python),
        str(eval_script),
        "--sequence-csv",
        str(args.sequence_csv),
        "--mode",
        "known_start",
        "--num-particles",
        str(args.num_particles),
        "--crop-size",
        str(args.crop_size),
        "--sigma-translation-m",
        str(args.sigma_translation_m),
        "--sigma-heading-deg",
        str(args.sigma_heading_deg),
        "--odometry-noise-mode",
        str(args.odometry_noise_mode),
        "--process-translation-m",
        str(args.process_translation_m),
        "--distance-thresholds-m",
        str(args.distance_thresholds_m),
        "--seed",
        str(seed),
        "--output",
        str(output),
    ]
    if method == "transgeo":
        command.extend(
            [
                "--checkpoint",
                str(args.checkpoint),
                "--batch-size",
                str(args.batch_size),
                "--temperature",
                str(args.temperature),
                "--top-k-observations",
                str(args.top_k_observations),
                "--measurement-fusion",
                str(args.measurement_fusion),
                "--measurement-prior-scale-m",
                str(args.measurement_prior_scale_m),
                "--measurement-min-weight",
                str(args.measurement_min_weight),
                "--ground-mode",
                str(args.ground_mode),
            ]
        )
    else:
        command.append("--disable-measurement")
    subprocess.run(command, check=True)


def summarize_run(path: Path, method: str, seed: int) -> dict[str, object]:
    frame = pd.read_csv(path)
    final_rows = frame.sort_values(["sequence_id", "pose_index"]).groupby("sequence_id").tail(1)
    distance = frame["distance_error_m"].astype(float)
    return {
        "method": method,
        "seed": seed,
        "poses": len(frame),
        "sequences": frame["sequence_id"].nunique(),
        "mean_error_m": float(distance.mean()),
        "median_error_m": float(distance.median()),
        "final_mean_error_m": float(final_rows["distance_error_m"].astype(float).mean()),
        "within_5m": float((distance <= 5).mean()),
        "within_10m": float((distance <= 10).mean()),
        "within_25m": float((distance <= 25).mean()),
    }


def write_summary(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for method in ("odom", "transgeo"):
            output = args.output_dir / f"{args.output_prefix}_{method}_seed{seed}.csv"
            run_eval(args, seed, method, output)
            rows.append(summarize_run(output, method, seed))
    summary = args.output_dir / f"{args.output_prefix}_summary.csv"
    write_summary(rows, summary)
    print(f"Saved summary: {summary}")


if __name__ == "__main__":
    main()
