from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create train/validation/test splits for the PDS Navcam dataset, keeping "
            "all samples from the same spatial group in the same split."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_precise_horizon_dataset.csv"),
        help="CSV produced by build_pds_navcam_rad_dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/horizon_splits/pds_navcam_horizon_splits"),
        help="Directory where train.csv, val.csv and test.csv will be written.",
    )
    parser.add_argument(
        "--group-column",
        default="loc_site",
        help=(
            "Column used to prevent leakage. The default keeps complete rover sites "
            "in only one split."
        ),
    )
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used only to break ties between groups with similar size.",
    )
    return parser.parse_args()


def normalized_group_values(series: pd.Series) -> pd.Series:
    return series.fillna("missing").astype(str)


def validate_args(args: argparse.Namespace) -> None:
    total = args.train_frac + args.val_frac + args.test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            "--train-frac + --val-frac + --test-frac must sum to 1.0 "
            f"(got {total:.6f})"
        )
    if min(args.train_frac, args.val_frac, args.test_frac) <= 0:
        raise ValueError("All split fractions must be positive.")


def assign_groups(
    df: pd.DataFrame,
    group_column: str,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> pd.DataFrame:
    work = df.copy()
    work["_split_group_id"] = normalized_group_values(work[group_column])

    groups = (
        work.groupby("_split_group_id", dropna=False)
        .agg(
            rows=("image_relpath", "size"),
            crops=("crop_id", "nunique"),
            site_drives=("loc_drive", "nunique")
            if "loc_drive" in work.columns
            else ("image_relpath", "size"),
        )
        .reset_index()
    )

    groups = groups.sample(frac=1.0, random_state=seed)
    groups = groups.sort_values(["rows", "crops"], ascending=False).reset_index(drop=True)

    roles = ["train", "val", "test"]
    target_rows = {
        "train": len(work) * train_frac,
        "val": len(work) * val_frac,
        "test": len(work) * test_frac,
    }
    target_crops = {
        "train": work["crop_id"].nunique() * train_frac,
        "val": work["crop_id"].nunique() * val_frac,
        "test": work["crop_id"].nunique() * test_frac,
    }
    loads = {role: {"rows": 0, "crops": 0, "groups": 0} for role in roles}

    assignments = []
    for _, group in groups.iterrows():
        # Greedy balancing by current fraction of each target. This keeps the split
        # site-disjoint while avoiding a tiny validation/test split.
        best_role = min(
            roles,
            key=lambda role: (
                loads[role]["rows"] / max(target_rows[role], 1.0),
                loads[role]["crops"] / max(target_crops[role], 1.0),
                loads[role]["groups"],
            ),
        )
        loads[best_role]["rows"] += int(group["rows"])
        loads[best_role]["crops"] += int(group["crops"])
        loads[best_role]["groups"] += 1

        assignments.append(
            {
                group_column: group["_split_group_id"],
                "split": best_role,
                "rows": int(group["rows"]),
                "unique_crops": int(group["crops"]),
                "unique_site_drives": int(group["site_drives"]),
            }
        )

    return pd.DataFrame(assignments)


def summarize(df: pd.DataFrame, role: str, group_column: str) -> dict:
    precise_mask = (
        df.get("position_precise", pd.Series(0, index=df.index)).fillna(0).astype(int) == 1
    )
    summary = {
        "split": role,
        "rows": len(df),
        "unique_images": df["image_relpath"].nunique(),
        "unique_crops": df["crop_id"].nunique(),
        "unique_groups": normalized_group_values(df[group_column]).nunique(),
        "precise_rows": int(precise_mask.sum()),
        "precise_crops": df.loc[precise_mask, "crop_id"].nunique(),
    }
    if {"loc_site", "loc_drive"}.issubset(df.columns):
        summary["unique_site_drive"] = (
            df["loc_site"].astype(str) + "_" + df["loc_drive"].astype(str)
        ).nunique()
    if "navcam_black_fraction" in df.columns:
        summary["mean_black_fraction"] = round(float(df["navcam_black_fraction"].mean()), 4)
    if "navcam_contrast_std" in df.columns:
        summary["mean_contrast_std"] = round(float(df["navcam_contrast_std"].mean()), 2)
    return summary


def check_no_leakage(split_frames: dict[str, pd.DataFrame], group_column: str) -> None:
    groups_by_split = {
        role: set(normalized_group_values(frame[group_column]))
        for role, frame in split_frames.items()
    }
    roles = list(groups_by_split)
    for i, left_role in enumerate(roles):
        for right_role in roles[i + 1 :]:
            overlap = groups_by_split[left_role] & groups_by_split[right_role]
            if overlap:
                examples = sorted(overlap)[:5]
                raise RuntimeError(
                    f"Group leakage between {left_role} and {right_role}: {examples}"
                )


def main() -> None:
    args = parse_args()
    validate_args(args)

    df = pd.read_csv(args.input_csv)
    required_columns = ["image_relpath", "crop_id", args.group_column]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    assignments = assign_groups(
        df=df,
        group_column=args.group_column,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    assignment_map = dict(zip(assignments[args.group_column], assignments["split"]))

    df = df.copy()
    df["split_group_column"] = args.group_column
    df["split_group_id"] = normalized_group_values(df[args.group_column])
    df["split"] = df["split_group_id"].map(assignment_map)
    if df["split"].isna().any():
        raise RuntimeError("Some rows could not be assigned to a split.")

    split_frames = {
        role: df.loc[df["split"] == role].copy()
        for role in ["train", "val", "test"]
    }
    check_no_leakage(split_frames, args.group_column)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for role, frame in split_frames.items():
        frame.to_csv(args.output_dir / f"{role}.csv", index=False)

    assignments.to_csv(args.output_dir / "group_assignments.csv", index=False)
    summary = pd.DataFrame(
        [summarize(frame, role, args.group_column) for role, frame in split_frames.items()]
    )
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    print(f"Input: {args.input_csv}")
    print(f"Rows: {len(df)}")
    print(f"Unique crops: {df['crop_id'].nunique()}")
    print(f"Group column: {args.group_column}")
    print(f"Unique groups: {df['split_group_id'].nunique()}")
    print(f"Output: {args.output_dir}")
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
