from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Downsample PDS particle-filter sequences so consecutive kept poses "
            "are separated by at least a chosen map distance."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-step-m", type=float, default=5.0)
    parser.add_argument(
        "--min-poses",
        type=int,
        default=3,
        help="Discard downsampled sequences with fewer kept poses.",
    )
    parser.add_argument(
        "--keep-original-ids",
        action="store_true",
        help="Keep original sequence_id/pose_index instead of compact reindexing.",
    )
    return parser.parse_args()


def pose_distance_m(first: pd.Series, second: pd.Series) -> float:
    return math.hypot(
        float(first["sample_m"]) - float(second["sample_m"]),
        float(first["line_m"]) - float(second["line_m"]),
    )


def validate_columns(df: pd.DataFrame) -> None:
    required = {
        "sequence_id",
        "pose_index",
        "observation_index",
        "sample_m",
        "line_m",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing columns: {sorted(missing)}")


def downsample_sequence(
    sequence_df: pd.DataFrame,
    min_step_m: float,
) -> list[int]:
    pose_rows = (
        sequence_df.sort_values(["pose_index", "observation_index"])
        .groupby("pose_index", sort=True)
        .first()
        .reset_index()
    )
    if pose_rows.empty:
        return []

    kept_pose_indices = [int(pose_rows.iloc[0]["pose_index"])]
    last_kept = pose_rows.iloc[0]
    for _, pose in pose_rows.iloc[1:].iterrows():
        if pose_distance_m(last_kept, pose) >= min_step_m:
            kept_pose_indices.append(int(pose["pose_index"]))
            last_kept = pose
    return kept_pose_indices


def main() -> None:
    args = parse_args()
    if args.min_step_m < 0:
        raise ValueError("--min-step-m must be >= 0")
    if args.min_poses < 1:
        raise ValueError("--min-poses must be >= 1")

    df = pd.read_csv(args.input)
    validate_columns(df)

    output_groups = []
    summary_rows = []
    new_sequence_index = 0
    for sequence_id, sequence_df in df.groupby("sequence_id", sort=True):
        kept_pose_indices = downsample_sequence(sequence_df, args.min_step_m)
        if len(kept_pose_indices) < args.min_poses:
            continue

        kept = sequence_df[sequence_df["pose_index"].isin(kept_pose_indices)].copy()
        kept["source_sequence_id"] = sequence_id
        kept["source_pose_index"] = kept["pose_index"]

        if not args.keep_original_ids:
            new_sequence_id = f"ds_{new_sequence_index:04d}"
            pose_mapping = {
                pose_index: compact_index
                for compact_index, pose_index in enumerate(kept_pose_indices)
            }
            kept["sequence_id"] = new_sequence_id
            kept["pose_index"] = kept["pose_index"].map(pose_mapping)
            new_sequence_index += 1

        output_groups.append(kept)
        summary_rows.append(
            {
                "source_sequence_id": sequence_id,
                "kept_poses": len(kept_pose_indices),
                "kept_observations": len(kept),
                "first_source_pose_index": kept_pose_indices[0],
                "last_source_pose_index": kept_pose_indices[-1],
            }
        )

    if output_groups:
        output = pd.concat(output_groups, ignore_index=True)
    else:
        output = df.head(0).copy()
        output["source_sequence_id"] = []
        output["source_pose_index"] = []

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    pose_count = output[["sequence_id", "pose_index"]].drop_duplicates().shape[0]
    print(f"Input rows: {len(df)}")
    print(f"Output rows: {len(output)}")
    print(f"Output sequences: {output['sequence_id'].nunique() if len(output) else 0}")
    print(f"Output poses: {pose_count}")
    print(f"Min step: {args.min_step_m:g} m")
    print(f"Min poses kept: {args.min_poses}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
