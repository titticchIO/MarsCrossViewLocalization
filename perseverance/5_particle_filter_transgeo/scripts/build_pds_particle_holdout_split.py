from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def parse_int_list(value: str) -> set[int]:
    items = set()
    for part in value.split(","):
        part = part.strip()
        if part:
            items.add(int(part))
    if not items:
        raise ValueError("At least one site id is required.")
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build dedicated particle-filter validation/test splits and remove "
            "their spatial neighborhoods from a retrieval training CSV."
        )
    )
    parser.add_argument(
        "--sequence-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_from_xml.csv"),
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path(
            "perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_crop512_splits/"
            "train_exact_neartime10_hardneg_bands_10_25_25_50_50_100.csv"
        ),
    )
    parser.add_argument(
        "--pf-val-sites",
        default="4,33,62",
        help="Comma-separated site ids assigned to the particle-filter validation split.",
    )
    parser.add_argument("--min-step-m", type=float, default=5.0)
    parser.add_argument("--min-downsampled-poses", type=int, default=4)
    parser.add_argument("--buffer-m", type=float, default=25.0)
    parser.add_argument("--map-resolution-m-per-px", type=float, default=0.25)
    parser.add_argument(
        "--keep-hard-negative-overlap",
        action="store_true",
        help="Keep rows whose hard-negative orbital crops overlap the holdout buffer.",
    )
    parser.add_argument(
        "--pf-val-output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_pf_val.csv"),
    )
    parser.add_argument(
        "--pf-test-output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_pf_test.csv"),
    )
    parser.add_argument(
        "--pf-val-minstep-output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_pf_val_min5m.csv"),
    )
    parser.add_argument(
        "--pf-test-minstep-output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_pf_test_min5m.csv"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_pf_holdout_manifest.csv"),
    )
    parser.add_argument(
        "--filtered-train-output",
        type=Path,
        default=Path(
            "perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_crop512_splits/"
            "train_exact_neartime10_pfclean_buffer25_"
            "hardneg_bands_10_25_25_50_50_100.csv"
        ),
    )
    parser.add_argument(
        "--removed-train-output",
        type=Path,
        default=Path(
            "perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_crop512_splits/"
            "train_exact_neartime10_pfremoved_buffer25_"
            "hardneg_bands_10_25_25_50_50_100.csv"
        ),
    )
    return parser.parse_args()


def validate_sequence_columns(df: pd.DataFrame) -> None:
    required = {
        "sequence_id",
        "pose_index",
        "observation_index",
        "loc_site",
        "loc_drive",
        "sample_m",
        "line_m",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Sequence CSV missing columns: {sorted(missing)}")


def validate_train_columns(df: pd.DataFrame) -> None:
    required = {
        "loc_site",
        "loc_drive",
        "center_map_pixel_sample",
        "center_map_pixel_line",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Train CSV missing columns: {sorted(missing)}")


def downsample_pose_indices(sequence_df: pd.DataFrame, min_step_m: float) -> list[int]:
    poses = (
        sequence_df.sort_values(["pose_index", "observation_index"])
        .groupby("pose_index", sort=True)
        .first()
        .reset_index()
    )
    if poses.empty:
        return []

    kept = [int(poses.iloc[0]["pose_index"])]
    last_sample = float(poses.iloc[0]["sample_m"])
    last_line = float(poses.iloc[0]["line_m"])
    for _, pose in poses.iloc[1:].iterrows():
        distance = math.hypot(
            float(pose["sample_m"]) - last_sample,
            float(pose["line_m"]) - last_line,
        )
        if distance >= min_step_m:
            kept.append(int(pose["pose_index"]))
            last_sample = float(pose["sample_m"])
            last_line = float(pose["line_m"])
    return kept


def build_manifest(
    sequences: pd.DataFrame,
    min_step_m: float,
    min_downsampled_poses: int,
    pf_val_sites: set[int],
) -> pd.DataFrame:
    rows = []
    for sequence_id, sequence_df in sequences.groupby("sequence_id", sort=True):
        kept = downsample_pose_indices(sequence_df, min_step_m)
        pose_rows = (
            sequence_df.sort_values(["pose_index", "observation_index"])
            .groupby("pose_index", sort=True)
            .first()
            .reset_index()
        )
        site = int(pose_rows.iloc[0]["loc_site"])
        split = "discard"
        if len(kept) >= min_downsampled_poses:
            split = "pf_val" if site in pf_val_sites else "pf_test"
        rows.append(
            {
                "sequence_id": sequence_id,
                "loc_site": site,
                "original_pose_count": len(pose_rows),
                "downsampled_pose_count": len(kept),
                "holdout_split": split,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["holdout_split", "downsampled_pose_count", "sequence_id"],
        ascending=[True, False, True],
    )


def write_split(
    sequences: pd.DataFrame,
    manifest: pd.DataFrame,
    split_name: str,
    output: Path,
) -> pd.DataFrame:
    sequence_ids = set(manifest.loc[manifest["holdout_split"].eq(split_name), "sequence_id"])
    subset = sequences[sequences["sequence_id"].isin(sequence_ids)].copy()
    output.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(output, index=False)
    return subset


def write_downsampled_split(
    subset: pd.DataFrame,
    min_step_m: float,
    output: Path,
) -> pd.DataFrame:
    groups = []
    compact_sequence_index = 0
    for sequence_id, sequence_df in subset.groupby("sequence_id", sort=True):
        kept_pose_indices = downsample_pose_indices(sequence_df, min_step_m)
        kept = sequence_df[sequence_df["pose_index"].isin(kept_pose_indices)].copy()
        kept["source_sequence_id"] = sequence_id
        kept["source_pose_index"] = kept["pose_index"]
        pose_mapping = {
            pose_index: compact_index
            for compact_index, pose_index in enumerate(kept_pose_indices)
        }
        kept["sequence_id"] = f"ds_{compact_sequence_index:04d}"
        kept["pose_index"] = kept["pose_index"].map(pose_mapping)
        groups.append(kept)
        compact_sequence_index += 1

    output_df = pd.concat(groups, ignore_index=True) if groups else subset.head(0).copy()
    output.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output, index=False)
    return output_df


def minimum_distance_to_holdout(
    candidate_points_m: np.ndarray,
    holdout_points_m: np.ndarray,
) -> np.ndarray:
    if len(candidate_points_m) == 0:
        return np.empty(0, dtype=float)
    if len(holdout_points_m) == 0:
        return np.full(len(candidate_points_m), np.inf, dtype=float)
    deltas = candidate_points_m[:, None, :] - holdout_points_m[None, :, :]
    return np.sqrt(np.square(deltas).sum(axis=2)).min(axis=1)


def split_pipe_floats(value: object) -> list[float]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    values = []
    for part in str(value).split("|"):
        part = part.strip()
        if part:
            values.append(float(part))
    return values


def find_overlapping_rows(
    train_df: pd.DataFrame,
    holdout_poses: pd.DataFrame,
    buffer_m: float,
    map_resolution_m_per_px: float,
    remove_hard_negative_overlap: bool,
) -> tuple[np.ndarray, np.ndarray]:
    positive_overlap = np.zeros(len(train_df), dtype=bool)
    negative_overlap = np.zeros(len(train_df), dtype=bool)

    train_work = train_df.copy()
    train_work["_sample_m"] = train_work["center_map_pixel_sample"] * map_resolution_m_per_px
    train_work["_line_m"] = train_work["center_map_pixel_line"] * map_resolution_m_per_px

    for site, site_holdout in holdout_poses.groupby("loc_site"):
        site_train_indices = np.flatnonzero(train_work["loc_site"].to_numpy() == site)
        if len(site_train_indices) == 0:
            continue

        holdout_points = site_holdout[["sample_m", "line_m"]].to_numpy(dtype=float)
        train_points = train_work.iloc[site_train_indices][["_sample_m", "_line_m"]].to_numpy(
            dtype=float
        )
        positive_overlap[site_train_indices] = (
            minimum_distance_to_holdout(train_points, holdout_points) <= buffer_m
        )

        if not remove_hard_negative_overlap:
            continue
        if not {
            "hard_negative_center_map_pixel_samples",
            "hard_negative_center_map_pixel_lines",
        }.issubset(train_work.columns):
            continue

        for row_index in site_train_indices:
            samples = split_pipe_floats(
                train_work.iloc[row_index]["hard_negative_center_map_pixel_samples"]
            )
            lines = split_pipe_floats(
                train_work.iloc[row_index]["hard_negative_center_map_pixel_lines"]
            )
            if not samples or not lines:
                continue
            negative_points = np.column_stack(
                [
                    np.asarray(samples, dtype=float) * map_resolution_m_per_px,
                    np.asarray(lines, dtype=float) * map_resolution_m_per_px,
                ]
            )
            if minimum_distance_to_holdout(negative_points, holdout_points).min() <= buffer_m:
                negative_overlap[row_index] = True

    return positive_overlap, negative_overlap


def main() -> None:
    args = parse_args()
    if args.min_step_m < 0:
        raise ValueError("--min-step-m must be >= 0")
    if args.min_downsampled_poses < 1:
        raise ValueError("--min-downsampled-poses must be >= 1")
    if args.buffer_m < 0:
        raise ValueError("--buffer-m must be >= 0")
    if args.map_resolution_m_per_px <= 0:
        raise ValueError("--map-resolution-m-per-px must be > 0")

    sequences = pd.read_csv(args.sequence_csv)
    train_df = pd.read_csv(args.train_csv)
    validate_sequence_columns(sequences)
    validate_train_columns(train_df)

    pf_val_sites = parse_int_list(args.pf_val_sites)
    manifest = build_manifest(
        sequences=sequences,
        min_step_m=args.min_step_m,
        min_downsampled_poses=args.min_downsampled_poses,
        pf_val_sites=pf_val_sites,
    )
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest_output, index=False)

    pf_val = write_split(sequences, manifest, "pf_val", args.pf_val_output)
    pf_test = write_split(sequences, manifest, "pf_test", args.pf_test_output)
    pf_val_min = write_downsampled_split(pf_val, args.min_step_m, args.pf_val_minstep_output)
    pf_test_min = write_downsampled_split(pf_test, args.min_step_m, args.pf_test_minstep_output)

    holdout_sequence_ids = set(
        manifest.loc[manifest["holdout_split"].isin(["pf_val", "pf_test"]), "sequence_id"]
    )
    holdout_poses = (
        sequences[sequences["sequence_id"].isin(holdout_sequence_ids)]
        [["loc_site", "loc_drive", "sample_m", "line_m"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    positive_overlap, negative_overlap = find_overlapping_rows(
        train_df=train_df,
        holdout_poses=holdout_poses,
        buffer_m=args.buffer_m,
        map_resolution_m_per_px=args.map_resolution_m_per_px,
        remove_hard_negative_overlap=not args.keep_hard_negative_overlap,
    )
    remove_mask = positive_overlap | negative_overlap

    removed = train_df.loc[remove_mask].copy()
    removed["pf_holdout_positive_overlap"] = positive_overlap[remove_mask].astype(int)
    removed["pf_holdout_hard_negative_overlap"] = negative_overlap[remove_mask].astype(int)
    filtered = train_df.loc[~remove_mask].copy()

    args.filtered_train_output.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(args.filtered_train_output, index=False)
    args.removed_train_output.parent.mkdir(parents=True, exist_ok=True)
    removed.to_csv(args.removed_train_output, index=False)

    def describe_split(name: str, df: pd.DataFrame) -> None:
        pose_count = df[["sequence_id", "pose_index"]].drop_duplicates().shape[0]
        print(
            f"{name}: rows={len(df)}, sequences={df['sequence_id'].nunique()}, "
            f"poses={pose_count}, sites={df['loc_site'].nunique()}"
        )

    describe_split("PF val full", pf_val)
    describe_split("PF val downsampled", pf_val_min)
    describe_split("PF test full", pf_test)
    describe_split("PF test downsampled", pf_test_min)
    print(f"Holdout sites for PF val: {sorted(pf_val_sites)}")
    print(f"Holdout buffer: {args.buffer_m:g} m")
    print(f"Train rows before: {len(train_df)}")
    print(f"Removed by positive overlap: {int(positive_overlap.sum())}")
    print(f"Removed by hard-negative overlap: {int(negative_overlap.sum())}")
    print(f"Removed train rows total: {int(remove_mask.sum())}")
    print(f"Train rows after: {len(filtered)}")
    print(f"Saved PF val: {args.pf_val_output}")
    print(f"Saved PF val downsampled: {args.pf_val_minstep_output}")
    print(f"Saved PF test: {args.pf_test_output}")
    print(f"Saved PF test downsampled: {args.pf_test_minstep_output}")
    print(f"Saved manifest: {args.manifest_output}")
    print(f"Saved filtered train: {args.filtered_train_output}")
    print(f"Saved removed train audit: {args.removed_train_output}")


if __name__ == "__main__":
    main()
