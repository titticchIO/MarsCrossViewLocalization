from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def print_status(message: str) -> None:
    print(message, flush=True)


def pose_key(row: dict[str, str]) -> str:
    return f"{row.get('loc_site', '').strip()}|{row.get('loc_drive', '').strip()}|{row.get('loc_pose', '').strip()}"


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict[str, str]], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def group_rows_by_pose(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = pose_key(row)
        if "||" in key or key.startswith("||"):
            continue
        grouped[key].append(row)
    return dict(grouped)


def split_eval_pose_groups(eval_rows: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    grouped = group_rows_by_pose(eval_rows)
    pose_groups = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))

    val_pose_keys: set[str] = set()
    test_pose_keys: set[str] = set()
    val_count = 0
    test_count = 0

    for key, rows in pose_groups:
        if val_count <= test_count:
            val_pose_keys.add(key)
            val_count += len(rows)
        else:
            test_pose_keys.add(key)
            test_count += len(rows)

    return val_pose_keys, test_pose_keys


def filter_rows_by_pose_keys(
    rows: list[dict[str, str]],
    allowed_pose_keys: set[str],
) -> list[dict[str, str]]:
    return [row for row in rows if pose_key(row) in allowed_pose_keys]


def filter_rows_excluding_pose_keys(
    rows: list[dict[str, str]],
    blocked_pose_keys: set[str],
) -> list[dict[str, str]]:
    return [row for row in rows if pose_key(row) not in blocked_pose_keys]


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    mapping_root = workspace_root / "mapping"

    parser = argparse.ArgumentParser(
        description="Crea split finali train/val/test disgiunti per il task di cross-view localization."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage3_visual.csv",
        help="Manifest stage 3 con filtri geometrici e visivi.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=mapping_root / "final_splits",
        help="Cartella in cui salvare i CSV finali.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Manifest di input non trovato: {args.input}")

    rows = read_rows(args.input)
    if not rows:
        raise SystemExit("Il manifest di input e' vuoto.")

    fieldnames = list(rows[0].keys())
    print_status(f"Manifest letto: {args.input}")
    print_status(f"Righe totali: {len(rows)}")

    train_general_pool = [row for row in rows if row.get("pair_recommended_train_loose", "").strip() == "1"]
    eval_general_pool = [row for row in rows if row.get("pair_recommended_eval_strict", "").strip() == "1"]

    val_pose_keys, test_pose_keys = split_eval_pose_groups(eval_general_pool)
    eval_pose_keys = val_pose_keys | test_pose_keys

    train_general_final = filter_rows_excluding_pose_keys(train_general_pool, eval_pose_keys)
    val_general_final = filter_rows_by_pose_keys(eval_general_pool, val_pose_keys)
    test_general_final = filter_rows_by_pose_keys(eval_general_pool, test_pose_keys)

    train_horizon_loose_pool = [row for row in rows if row.get("pair_recommended_train_horizon_loose", "").strip() == "1"]
    train_horizon_strict_pool = [row for row in rows if row.get("pair_recommended_train_horizon_strict", "").strip() == "1"]
    eval_horizon_strict_pool = [row for row in rows if row.get("pair_recommended_eval_horizon_strict", "").strip() == "1"]

    train_horizon_loose_final = filter_rows_excluding_pose_keys(train_horizon_loose_pool, eval_pose_keys)
    train_horizon_strict_final = filter_rows_excluding_pose_keys(train_horizon_strict_pool, eval_pose_keys)
    val_horizon_strict_final = filter_rows_by_pose_keys(eval_horizon_strict_pool, val_pose_keys)
    test_horizon_strict_final = filter_rows_by_pose_keys(eval_horizon_strict_pool, test_pose_keys)

    split_manifest_rows: list[dict[str, str]] = []
    for row in rows:
        enriched = dict(row)
        key = pose_key(row)

        split_general = "unused"
        if row.get("pair_recommended_train_loose", "").strip() == "1" and key not in eval_pose_keys:
            split_general = "train"
        elif row.get("pair_recommended_eval_strict", "").strip() == "1" and key in val_pose_keys:
            split_general = "val"
        elif row.get("pair_recommended_eval_strict", "").strip() == "1" and key in test_pose_keys:
            split_general = "test"

        split_horizon = "unused"
        if row.get("pair_recommended_train_horizon_loose", "").strip() == "1" and key not in eval_pose_keys:
            split_horizon = "train_loose"
        if row.get("pair_recommended_train_horizon_strict", "").strip() == "1" and key not in eval_pose_keys:
            split_horizon = "train_strict"
        if row.get("pair_recommended_eval_horizon_strict", "").strip() == "1" and key in val_pose_keys:
            split_horizon = "val_strict"
        elif row.get("pair_recommended_eval_horizon_strict", "").strip() == "1" and key in test_pose_keys:
            split_horizon = "test_strict"

        enriched["split_general_final"] = split_general
        enriched["split_horizon_final"] = split_horizon
        split_manifest_rows.append(enriched)

    combined_fieldnames = fieldnames + ["split_general_final", "split_horizon_final"]

    outputs = {
        "train_general_final.csv": train_general_final,
        "val_general_final.csv": val_general_final,
        "test_general_final.csv": test_general_final,
        "train_horizon_loose_final.csv": train_horizon_loose_final,
        "train_horizon_strict_final.csv": train_horizon_strict_final,
        "val_horizon_strict_final.csv": val_horizon_strict_final,
        "test_horizon_strict_final.csv": test_horizon_strict_final,
    }

    for filename, subset_rows in outputs.items():
        write_rows(subset_rows, args.output_dir / filename, fieldnames)

    write_rows(
        split_manifest_rows,
        args.output_dir / "s5mars_manifest_final_splits.csv",
        combined_fieldnames,
    )

    print_status("Split finali creati.")
    print_status(f"Pose eval usate per val/test: {len(eval_pose_keys)}")
    print_status(f"Pose in val: {len(val_pose_keys)}")
    print_status(f"Pose in test: {len(test_pose_keys)}")
    print_status(f"train_general_final: {len(train_general_final)}")
    print_status(f"val_general_final: {len(val_general_final)}")
    print_status(f"test_general_final: {len(test_general_final)}")
    print_status(f"train_horizon_loose_final: {len(train_horizon_loose_final)}")
    print_status(f"train_horizon_strict_final: {len(train_horizon_strict_final)}")
    print_status(f"val_horizon_strict_final: {len(val_horizon_strict_final)}")
    print_status(f"test_horizon_strict_final: {len(test_horizon_strict_final)}")
    print_status(f"CSV salvati in: {args.output_dir}")


if __name__ == "__main__":
    main()
