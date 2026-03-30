from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create grouped K-fold train/validation splits for the Perseverance "
            "cross-view dataset. The test split is intentionally left untouched."
        )
    )
    parser.add_argument(
        "--input-csv",
        action="append",
        default=None,
        help=(
            "CSV to include in the K-fold pool. Repeat the option for multiple "
            "files. Defaults to train.csv and val.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/perseverance_kfold/site_5fold"),
        help="Directory where fold_*/train.csv and fold_*/val.csv will be written.",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of folds.")
    parser.add_argument(
        "--group-column",
        default="split_group_id",
        help=(
            "Column used to keep related samples in the same fold. The current "
            "Perseverance split uses split_group_id=loc_site."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used only to break ties between groups with the same size.",
    )
    return parser.parse_args()


def load_inputs(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["original_split"] = frame.get("split", path.stem)
        frame["source_csv"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def assign_balanced_group_folds(
    df: pd.DataFrame, group_column: str, n_splits: int, seed: int
) -> dict[str, int]:
    groups = (
        df.groupby(group_column, dropna=False)
        .agg(rows=("image_relpath", "size"), crops=("crop_id", "nunique"))
        .reset_index()
    )
    groups[group_column] = groups[group_column].astype(str)
    groups = groups.sample(frac=1.0, random_state=seed)
    groups = groups.sort_values(["rows", "crops"], ascending=False).reset_index(drop=True)

    fold_loads = [{"rows": 0, "crops": 0, "groups": 0} for _ in range(n_splits)]
    assignments: dict[str, int] = {}

    for _, group in groups.iterrows():
        best_fold = min(
            range(n_splits),
            key=lambda fold: (
                fold_loads[fold]["rows"],
                fold_loads[fold]["crops"],
                fold_loads[fold]["groups"],
            ),
        )
        group_id = str(group[group_column])
        assignments[group_id] = best_fold
        fold_loads[best_fold]["rows"] += int(group["rows"])
        fold_loads[best_fold]["crops"] += int(group["crops"])
        fold_loads[best_fold]["groups"] += 1

    return assignments


def summarize_split(df: pd.DataFrame, fold_id: int, role: str, group_column: str) -> dict:
    precise_mask = df.get("position_precise", pd.Series(0, index=df.index)).fillna(0).astype(int) == 1
    return {
        "fold": fold_id,
        "role": role,
        "rows": len(df),
        "unique_crops": df["crop_id"].nunique(),
        "unique_groups": df[group_column].astype(str).nunique(),
        "precise_rows": int(precise_mask.sum()),
        "precise_crops": df.loc[precise_mask, "crop_id"].nunique(),
    }


def write_fold(
    df: pd.DataFrame,
    assignments: dict[str, int],
    fold_id: int,
    output_dir: Path,
    group_column: str,
) -> list[dict]:
    fold_dir = output_dir / f"fold_{fold_id}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_values = df[group_column].astype(str).map(assignments)
    val_mask = fold_values == fold_id

    train_df = df.loc[~val_mask].copy()
    val_df = df.loc[val_mask].copy()

    train_groups = set(train_df[group_column].astype(str))
    val_groups = set(val_df[group_column].astype(str))
    overlap = train_groups & val_groups
    if overlap:
        raise RuntimeError(f"Fold {fold_id} has group leakage: {sorted(overlap)[:5]}")

    train_df["split"] = "train"
    val_df["split"] = "val"
    train_df["kfold_id"] = fold_id
    val_df["kfold_id"] = fold_id
    train_df["kfold_role"] = "train"
    val_df["kfold_role"] = "val"
    train_df["kfold_group_column"] = group_column
    val_df["kfold_group_column"] = group_column
    train_df["kfold_group_id"] = train_df[group_column].astype(str)
    val_df["kfold_group_id"] = val_df[group_column].astype(str)

    train_df.to_csv(fold_dir / "train.csv", index=False)
    val_df.to_csv(fold_dir / "val.csv", index=False)

    return [
        summarize_split(train_df, fold_id, "train", group_column),
        summarize_split(val_df, fold_id, "val", group_column),
    ]


def main() -> None:
    args = parse_args()
    if args.n_splits < 2:
        raise ValueError("--n-splits must be at least 2")

    input_paths = (
        [Path(path) for path in args.input_csv]
        if args.input_csv
        else [
            Path("perseverance/1_dataset/mapping/perseverance_splits/train.csv"),
            Path("perseverance/1_dataset/mapping/perseverance_splits/val.csv"),
        ]
    )

    df = load_inputs(input_paths)
    if args.group_column not in df.columns:
        raise ValueError(f"Missing group column: {args.group_column}")
    if "crop_id" not in df.columns:
        raise ValueError("Missing required column: crop_id")
    if "image_relpath" not in df.columns:
        raise ValueError("Missing required column: image_relpath")

    df[args.group_column] = df[args.group_column].astype(str)
    assignments = assign_balanced_group_folds(
        df=df,
        group_column=args.group_column,
        n_splits=args.n_splits,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for fold_id in range(args.n_splits):
        summary_rows.extend(
            write_fold(
                df=df,
                assignments=assignments,
                fold_id=fold_id,
                output_dir=args.output_dir,
                group_column=args.group_column,
            )
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output_dir / "summary.csv", index=False)

    assignment_df = pd.DataFrame(
        [
            {args.group_column: group_id, "fold": fold_id}
            for group_id, fold_id in sorted(assignments.items(), key=lambda item: item[1])
        ]
    )
    assignment_df.to_csv(args.output_dir / "group_assignments.csv", index=False)

    print(f"Input CSV: {len(input_paths)}")
    for path in input_paths:
        print(f"  - {path}")
    print(f"Rows: {len(df)}")
    print(f"Unique crops: {df['crop_id'].nunique()}")
    print(f"Group column: {args.group_column}")
    print(f"Unique groups: {df[args.group_column].nunique()}")
    print(f"Folds: {args.n_splits}")
    print(f"Output: {args.output_dir}")
    print()
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
