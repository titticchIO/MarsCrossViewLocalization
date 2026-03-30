from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path


SPLIT_RATIOS = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10,
}


def print_status(message: str) -> None:
    print(message, flush=True)


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict[str, str]], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def channel(row: dict[str, str]) -> str:
    parts = row.get("image_name", "").split("_")
    return parts[1] if len(parts) > 1 else ""


def sol_bin(row: dict[str, str], bins: int = 10) -> str:
    try:
        sol = int(row.get("xml_sol", "0"))
    except ValueError:
        return "unknown"
    # The current Perseverance manifest spans sol 2..1711.
    return str(min(bins - 1, max(0, sol * bins // 1712)))


def feature_counts(rows: list[dict[str, str]]) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for row in rows:
        counts[("channel", channel(row))] += 1
        counts[("sol_bin", sol_bin(row))] += 1
        counts[("localization_precise", row.get("localization_precise", ""))] += 1
    return counts


def group_rows(rows: list[dict[str, str]], group_column: str) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = row.get(group_column, "").strip()
        if not key:
            raise ValueError(f"Riga senza valore per {group_column}: {row.get('image_name', '')}")
        grouped[key].append(row)
    return dict(grouped)


def score_assignment(
    grouped: dict[str, list[dict[str, str]]],
    assignment: dict[str, str],
    all_features: Counter[tuple[str, str]],
    total_rows: int,
) -> tuple[float, dict[str, int]]:
    split_rows: dict[str, list[dict[str, str]]] = {split: [] for split in SPLIT_RATIOS}
    for group_key, split in assignment.items():
        split_rows[split].extend(grouped[group_key])

    split_counts = {split: len(rows) for split, rows in split_rows.items()}
    score = 0.0

    for split, ratio in SPLIT_RATIOS.items():
        target = total_rows * ratio
        actual = split_counts[split]
        score += ((actual - target) / total_rows) ** 2 * 20.0

        split_features = feature_counts(split_rows[split])
        for feature, total in all_features.items():
            expected = total * ratio
            if expected <= 0:
                continue
            score += ((split_features[feature] - expected) / max(expected, 1.0)) ** 2

    return score, split_counts


def build_assignment(
    grouped: dict[str, list[dict[str, str]]],
    seed: int,
) -> dict[str, str]:
    rng = random.Random(seed)
    items = list(grouped.items())
    rng.shuffle(items)
    items.sort(key=lambda item: (-len(item[1]), item[0]))

    total_rows = sum(len(rows) for rows in grouped.values())
    targets = {split: total_rows * ratio for split, ratio in SPLIT_RATIOS.items()}
    counts = {split: 0 for split in SPLIT_RATIOS}
    assignment: dict[str, str] = {}

    for group_key, rows in items:
        group_size = len(rows)
        candidates: list[tuple[float, str]] = []
        for split in SPLIT_RATIOS:
            projected = dict(counts)
            projected[split] += group_size
            deviation = sum(((projected[name] - targets[name]) / total_rows) ** 2 for name in SPLIT_RATIOS)
            candidates.append((deviation + rng.random() * 1e-9, split))
        chosen_split = min(candidates)[1]
        assignment[group_key] = chosen_split
        counts[chosen_split] += group_size

    return assignment


def choose_best_assignment(
    grouped: dict[str, list[dict[str, str]]],
    rows: list[dict[str, str]],
    seeds: int,
) -> tuple[dict[str, str], float, dict[str, int], int]:
    all_features = feature_counts(rows)
    total_rows = len(rows)
    best_assignment: dict[str, str] | None = None
    best_score = float("inf")
    best_counts: dict[str, int] = {}
    best_seed = 0

    for seed in range(seeds):
        assignment = build_assignment(grouped, seed)
        score, counts = score_assignment(grouped, assignment, all_features, total_rows)
        if score < best_score:
            best_assignment = assignment
            best_score = score
            best_counts = counts
            best_seed = seed

    if best_assignment is None:
        raise RuntimeError("Impossibile costruire lo split")
    return best_assignment, best_score, best_counts, best_seed


def enrich_rows_with_split(
    rows: list[dict[str, str]],
    assignment: dict[str, str],
    group_column: str,
) -> list[dict[str, str]]:
    enriched_rows: list[dict[str, str]] = []
    for row in rows:
        enriched = dict(row)
        group_key = row[group_column]
        enriched["split"] = assignment[group_key]
        enriched["split_group_column"] = group_column
        enriched["split_group_id"] = group_key
        enriched_rows.append(enriched)
    return enriched_rows


def summarize(rows: list[dict[str, str]], group_column: str) -> None:
    by_split: dict[str, list[dict[str, str]]] = {split: [] for split in SPLIT_RATIOS}
    for row in rows:
        by_split[row["split"]].append(row)

    print_status("Riepilogo split:")
    for split in ("train", "val", "test"):
        split_rows = by_split[split]
        precise_counts = Counter(row.get("localization_precise", "") for row in split_rows)
        channels = Counter(channel(row) for row in split_rows)
        groups = {row[group_column] for row in split_rows}
        print_status(
            f"  {split}: {len(split_rows)} righe, {len(groups)} gruppi, "
            f"precise={dict(precise_counts)}, channels={dict(channels)}"
        )

    overlaps = []
    split_groups = {
        split: {row[group_column] for row in split_rows}
        for split, split_rows in by_split.items()
    }
    for left in SPLIT_RATIOS:
        for right in SPLIT_RATIOS:
            if left >= right:
                continue
            overlap = split_groups[left] & split_groups[right]
            if overlap:
                overlaps.append((left, right, len(overlap)))
    if overlaps:
        raise RuntimeError(f"Leakage tra gruppi split: {overlaps}")
    print_status("Leakage gruppi: 0")


def parse_args() -> argparse.Namespace:
    phase_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Crea split train/val/test per il manifest Perseverance rover-orbitale."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=phase_root / "mapping" / "manifests" / "perseverance_rover_orbital_2048_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=phase_root / "mapping" / "perseverance_splits",
    )
    parser.add_argument(
        "--group-column",
        default="loc_site",
        help="Colonna da tenere disgiunta fra train/val/test. Default: loc_site.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=5000,
        help="Numero di assegnazioni candidate da provare.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Manifest non trovato: {args.input}")

    rows = read_rows(args.input)
    if not rows:
        raise SystemExit("Manifest vuoto")
    if args.group_column not in rows[0]:
        raise SystemExit(f"Colonna gruppo non trovata: {args.group_column}")

    grouped = group_rows(rows, args.group_column)
    print_status(f"Manifest letto: {args.input}")
    print_status(f"Righe: {len(rows)}")
    print_status(f"Gruppi disgiunti ({args.group_column}): {len(grouped)}")

    assignment, score, counts, seed = choose_best_assignment(grouped, rows, args.seeds)
    print_status(f"Miglior seed: {seed}")
    print_status(f"Score: {score:.6f}")
    print_status(f"Conteggi target ottenuti: {counts}")

    enriched_rows = enrich_rows_with_split(rows, assignment, args.group_column)
    summarize(enriched_rows, args.group_column)

    fieldnames = list(rows[0].keys()) + ["split", "split_group_column", "split_group_id"]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_rows(enriched_rows, args.output_dir / "perseverance_manifest_splits.csv", fieldnames)
    for split in ("train", "val", "test"):
        split_rows = [row for row in enriched_rows if row["split"] == split]
        write_rows(split_rows, args.output_dir / f"{split}.csv", fieldnames)

        precise_rows = [row for row in split_rows if row.get("localization_precise") == "1"]
        write_rows(precise_rows, args.output_dir / f"{split}_precise.csv", fieldnames)

    print_status(f"CSV salvati in: {args.output_dir}")


if __name__ == "__main__":
    main()
