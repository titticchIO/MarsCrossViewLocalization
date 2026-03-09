from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover - depends on local env
    raise SystemExit(
        "Pillow non e' installato. Installa il pacchetto con: pip install pillow"
    ) from exc

PROGRESS_EVERY = 250

DEFAULT_CLASS_MAP = {
    0: "Background",
    1: "Bedrock",
    2: "Hole",
    3: "Ridge",
    4: "Rock",
    5: "Rover",
    6: "Sand / Soil",
    7: "Sky",
    8: "Track",
}


def print_status(message: str) -> None:
    print(message, flush=True)


def slugify_label(name: str) -> str:
    lowered = name.strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    lowered = re.sub(r"_+", "_", lowered).strip("_")
    return lowered


def load_class_map(mapping_path: Path) -> dict[int, str]:
    if not mapping_path.exists():
        return dict(DEFAULT_CLASS_MAP)

    with mapping_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    class_map: dict[int, str] = {}
    for key, value in raw.items():
        class_map[int(key)] = str(value)
    return class_map


def compute_mask_stats(mask_path: Path, class_map: dict[int, str]) -> dict[str, float]:
    with Image.open(mask_path) as image:
        grayscale = image.convert("L")
        histogram = grayscale.histogram()
        width, height = grayscale.size

    total_pixels = width * height
    if total_pixels <= 0:
        raise ValueError("mask_empty")

    stats: dict[str, float] = {}
    for class_id, class_name in class_map.items():
        slug = slugify_label(class_name)
        count = histogram[class_id] if class_id < len(histogram) else 0
        stats[f"mask_frac_{slug}"] = count / total_pixels

    return stats


def band_histogram(
    grayscale: Image.Image,
    y_start: int,
    y_end: int,
) -> tuple[list[int], int]:
    y_start = max(0, min(y_start, grayscale.height))
    y_end = max(0, min(y_end, grayscale.height))
    if y_end <= y_start:
        return [0] * 256, 0

    crop = grayscale.crop((0, y_start, grayscale.width, y_end))
    histogram = crop.histogram()
    total_pixels = crop.width * crop.height
    return histogram, total_pixels


def compute_band_fraction(
    histogram: list[int],
    total_pixels: int,
    class_id: int,
) -> float:
    if total_pixels <= 0:
        return 0.0
    count = histogram[class_id] if class_id < len(histogram) else 0
    return count / total_pixels


def compute_mask_layout_stats(mask_path: Path) -> dict[str, float]:
    with Image.open(mask_path) as image:
        grayscale = image.convert("L")
        width, height = grayscale.size

        top_hist, top_pixels = band_histogram(grayscale, 0, height // 3)
        middle_hist, middle_pixels = band_histogram(grayscale, height // 3, (2 * height) // 3)
        bottom_hist, bottom_pixels = band_histogram(grayscale, height // 2, height)

    return {
        "mask_frac_sky_top_third": compute_band_fraction(top_hist, top_pixels, 7),
        "mask_frac_ground_top_third": (
            compute_band_fraction(top_hist, top_pixels, 1)
            + compute_band_fraction(top_hist, top_pixels, 2)
            + compute_band_fraction(top_hist, top_pixels, 3)
            + compute_band_fraction(top_hist, top_pixels, 4)
            + compute_band_fraction(top_hist, top_pixels, 6)
            + compute_band_fraction(top_hist, top_pixels, 8)
        ),
        "mask_frac_sky_middle_third": compute_band_fraction(middle_hist, middle_pixels, 7),
        "mask_frac_ground_bottom_half": (
            compute_band_fraction(bottom_hist, bottom_pixels, 1)
            + compute_band_fraction(bottom_hist, bottom_pixels, 2)
            + compute_band_fraction(bottom_hist, bottom_pixels, 3)
            + compute_band_fraction(bottom_hist, bottom_pixels, 4)
            + compute_band_fraction(bottom_hist, bottom_pixels, 6)
            + compute_band_fraction(bottom_hist, bottom_pixels, 8)
        ),
        "mask_frac_rover_bottom_half": compute_band_fraction(bottom_hist, bottom_pixels, 5),
    }


def fraction(stats: dict[str, float], field: str) -> float:
    return stats.get(field, 0.0)


def classify_visual_quality(stats: dict[str, float]) -> tuple[str, str]:
    frac_background = fraction(stats, "mask_frac_background")
    frac_rover = fraction(stats, "mask_frac_rover")
    frac_sky = fraction(stats, "mask_frac_sky")
    frac_ground = (
        fraction(stats, "mask_frac_bedrock")
        + fraction(stats, "mask_frac_hole")
        + fraction(stats, "mask_frac_ridge")
        + fraction(stats, "mask_frac_rock")
        + fraction(stats, "mask_frac_sand_soil")
        + fraction(stats, "mask_frac_track")
    )
    frac_structure = (
        fraction(stats, "mask_frac_bedrock")
        + fraction(stats, "mask_frac_hole")
        + fraction(stats, "mask_frac_ridge")
        + fraction(stats, "mask_frac_rock")
        + fraction(stats, "mask_frac_track")
    )

    if frac_ground < 0.20:
        return "low", "too_little_ground"
    if frac_rover > 0.12:
        return "low", "too_much_rover"
    if frac_background > 0.30:
        return "low", "too_much_background"
    if frac_structure < 0.02:
        return "low", "too_little_structure"

    if (
        frac_ground >= 0.35
        and frac_rover <= 0.05
        and frac_background <= 0.15
        and frac_sky <= 0.60
        and frac_structure >= 0.05
    ):
        return "high", "clean_view"

    return "medium", "usable_view"


def classify_horizon_view(stats: dict[str, float]) -> tuple[str, str]:
    frac_sky = fraction(stats, "mask_frac_sky")
    frac_structure = fraction(stats, "mask_frac_structure")
    frac_sky_top = fraction(stats, "mask_frac_sky_top_third")
    frac_ground_bottom = fraction(stats, "mask_frac_ground_bottom_half")
    frac_rover = fraction(stats, "mask_frac_rover")
    frac_rover_bottom = fraction(stats, "mask_frac_rover_bottom_half")

    if frac_sky < 0.03:
        return "low", "too_little_sky_for_horizon"
    if frac_sky_top < 0.10:
        return "low", "top_band_not_sky"
    if frac_ground_bottom < 0.45:
        return "low", "bottom_not_ground"
    if frac_rover > 0.12 or frac_rover_bottom > 0.15:
        return "low", "too_much_rover"

    if (
        frac_sky >= 0.10
        and frac_sky_top >= 0.35
        and frac_ground_bottom >= 0.70
        and frac_structure >= 0.03
        and frac_rover <= 0.05
        and frac_rover_bottom <= 0.08
    ):
        return "high", "clear_horizon"

    return "medium", "partial_horizon"


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    mapping_root = workspace_root / "mapping"

    parser = argparse.ArgumentParser(
        description="Aggiunge metriche di qualita' visiva dalle mask S5Mars al manifest localizzato."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage2_localized.csv",
        help="Manifest CSV con localizzazione gia' aggiunta.",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=workspace_root / "s5mars" / "mapping.json",
        help="File JSON con mapping id-classe delle mask S5Mars.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage3_visual.csv",
        help="CSV di output arricchito con metriche visive.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[1]

    if not args.input.exists():
        raise SystemExit(f"Manifest di input non trovato: {args.input}")

    class_map = load_class_map(args.mapping)
    class_fields = [f"mask_frac_{slugify_label(name)}" for _, name in sorted(class_map.items())]

    with args.input.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    total_rows = len(rows)
    print_status(f"Manifest letto: {args.input}")
    print_status(f"Righe da elaborare: {total_rows}")

    extra_fields = class_fields + [
        "mask_frac_ground",
        "mask_frac_structure",
        "mask_frac_sky_top_third",
        "mask_frac_ground_top_third",
        "mask_frac_sky_middle_third",
        "mask_frac_ground_bottom_half",
        "mask_frac_rover_bottom_half",
        "mask_visual_tier",
        "mask_visual_reason",
        "mask_horizon_tier",
        "mask_horizon_reason",
        "mask_recommended_loose",
        "mask_recommended_strict",
        "mask_horizon_recommended_loose",
        "mask_horizon_recommended_strict",
        "pair_recommended_train_loose",
        "pair_recommended_train_strict",
        "pair_recommended_eval_strict",
        "pair_recommended_train_horizon_loose",
        "pair_recommended_train_horizon_strict",
        "pair_recommended_eval_horizon_strict",
        "mask_stats_ok",
        "mask_stats_error",
    ]

    output_rows: list[dict[str, str]] = []
    stats_ok = 0
    missing_mask = 0
    stats_error = 0
    tier_counts = {"high": 0, "medium": 0, "low": 0, "none": 0}
    horizon_counts = {"high": 0, "medium": 0, "low": 0, "none": 0}

    for index, row in enumerate(rows, start=1):
        enriched = dict(row)
        base = {field: "" for field in extra_fields}

        has_mask = row.get("has_mask", "").strip() == "1"
        mask_relpath = row.get("mask_relpath", "").strip()
        if not has_mask or not mask_relpath:
            missing_mask += 1
            tier_counts["none"] += 1
            horizon_counts["none"] += 1
            base.update(
                {
                    "mask_visual_tier": "none",
                    "mask_visual_reason": "missing_mask",
                    "mask_horizon_tier": "none",
                    "mask_horizon_reason": "missing_mask",
                    "mask_recommended_loose": "0",
                    "mask_recommended_strict": "0",
                    "mask_horizon_recommended_loose": "0",
                    "mask_horizon_recommended_strict": "0",
                    "pair_recommended_train_loose": "0",
                    "pair_recommended_train_strict": "0",
                    "pair_recommended_eval_strict": "0",
                    "pair_recommended_train_horizon_loose": "0",
                    "pair_recommended_train_horizon_strict": "0",
                    "pair_recommended_eval_horizon_strict": "0",
                    "mask_stats_ok": "0",
                    "mask_stats_error": "missing_mask",
                }
            )
            enriched.update(base)
            output_rows.append(enriched)
            if index == 1 or index % PROGRESS_EVERY == 0 or index == total_rows:
                percent = (index / total_rows) * 100 if total_rows else 100.0
                print_status(f"Scoring mask: {index}/{total_rows} ({percent:.1f}%)")
            continue

        mask_path = workspace_root / Path(mask_relpath)
        if not mask_path.exists():
            stats_error += 1
            tier_counts["none"] += 1
            horizon_counts["none"] += 1
            base.update(
                {
                    "mask_visual_tier": "none",
                    "mask_visual_reason": "mask_not_found",
                    "mask_horizon_tier": "none",
                    "mask_horizon_reason": "mask_not_found",
                    "mask_recommended_loose": "0",
                    "mask_recommended_strict": "0",
                    "mask_horizon_recommended_loose": "0",
                    "mask_horizon_recommended_strict": "0",
                    "pair_recommended_train_loose": "0",
                    "pair_recommended_train_strict": "0",
                    "pair_recommended_eval_strict": "0",
                    "pair_recommended_train_horizon_loose": "0",
                    "pair_recommended_train_horizon_strict": "0",
                    "pair_recommended_eval_horizon_strict": "0",
                    "mask_stats_ok": "0",
                    "mask_stats_error": "mask_not_found",
                }
            )
            enriched.update(base)
            output_rows.append(enriched)
            if index == 1 or index % PROGRESS_EVERY == 0 or index == total_rows:
                percent = (index / total_rows) * 100 if total_rows else 100.0
                print_status(f"Scoring mask: {index}/{total_rows} ({percent:.1f}%)")
            continue

        try:
            stats = compute_mask_stats(mask_path, class_map)
            layout_stats = compute_mask_layout_stats(mask_path)
            stats.update(layout_stats)
            frac_ground = (
                fraction(stats, "mask_frac_bedrock")
                + fraction(stats, "mask_frac_hole")
                + fraction(stats, "mask_frac_ridge")
                + fraction(stats, "mask_frac_rock")
                + fraction(stats, "mask_frac_sand_soil")
                + fraction(stats, "mask_frac_track")
            )
            frac_structure = (
                fraction(stats, "mask_frac_bedrock")
                + fraction(stats, "mask_frac_hole")
                + fraction(stats, "mask_frac_ridge")
                + fraction(stats, "mask_frac_rock")
                + fraction(stats, "mask_frac_track")
            )
            stats["mask_frac_ground"] = frac_ground
            stats["mask_frac_structure"] = frac_structure
            visual_tier, visual_reason = classify_visual_quality(stats)
            horizon_tier, horizon_reason = classify_horizon_view(stats)
            stats_ok += 1
            tier_counts[visual_tier] += 1
            horizon_counts[horizon_tier] += 1

            loc_train = row.get("loc_recommended_for_train", "").strip() == "1"
            loc_eval = row.get("loc_recommended_for_eval", "").strip() == "1"
            mask_loose = visual_tier in {"high", "medium"}
            mask_strict = visual_tier == "high"
            horizon_loose = horizon_tier in {"high", "medium"}
            horizon_strict = horizon_tier == "high"

            base.update(
                {
                    **{field: f"{stats.get(field, 0.0):.6f}" for field in class_fields},
                    "mask_frac_ground": f"{frac_ground:.6f}",
                    "mask_frac_structure": f"{frac_structure:.6f}",
                    "mask_frac_sky_top_third": f"{fraction(stats, 'mask_frac_sky_top_third'):.6f}",
                    "mask_frac_ground_top_third": f"{fraction(stats, 'mask_frac_ground_top_third'):.6f}",
                    "mask_frac_sky_middle_third": f"{fraction(stats, 'mask_frac_sky_middle_third'):.6f}",
                    "mask_frac_ground_bottom_half": f"{fraction(stats, 'mask_frac_ground_bottom_half'):.6f}",
                    "mask_frac_rover_bottom_half": f"{fraction(stats, 'mask_frac_rover_bottom_half'):.6f}",
                    "mask_visual_tier": visual_tier,
                    "mask_visual_reason": visual_reason,
                    "mask_horizon_tier": horizon_tier,
                    "mask_horizon_reason": horizon_reason,
                    "mask_recommended_loose": "1" if mask_loose else "0",
                    "mask_recommended_strict": "1" if mask_strict else "0",
                    "mask_horizon_recommended_loose": "1" if horizon_loose else "0",
                    "mask_horizon_recommended_strict": "1" if horizon_strict else "0",
                    "pair_recommended_train_loose": "1" if (loc_train and mask_loose) else "0",
                    "pair_recommended_train_strict": "1" if (loc_train and mask_strict) else "0",
                    "pair_recommended_eval_strict": "1" if (loc_eval and mask_strict) else "0",
                    "pair_recommended_train_horizon_loose": "1" if (loc_train and horizon_loose) else "0",
                    "pair_recommended_train_horizon_strict": "1" if (loc_train and horizon_strict) else "0",
                    "pair_recommended_eval_horizon_strict": "1" if (loc_eval and horizon_strict) else "0",
                    "mask_stats_ok": "1",
                    "mask_stats_error": "",
                }
            )
        except Exception as exc:
            stats_error += 1
            tier_counts["none"] += 1
            horizon_counts["none"] += 1
            base.update(
                {
                    "mask_visual_tier": "none",
                    "mask_visual_reason": "mask_stats_failed",
                    "mask_horizon_tier": "none",
                    "mask_horizon_reason": "mask_stats_failed",
                    "mask_recommended_loose": "0",
                    "mask_recommended_strict": "0",
                    "mask_horizon_recommended_loose": "0",
                    "mask_horizon_recommended_strict": "0",
                    "pair_recommended_train_loose": "0",
                    "pair_recommended_train_strict": "0",
                    "pair_recommended_eval_strict": "0",
                    "pair_recommended_train_horizon_loose": "0",
                    "pair_recommended_train_horizon_strict": "0",
                    "pair_recommended_eval_horizon_strict": "0",
                    "mask_stats_ok": "0",
                    "mask_stats_error": str(exc),
                }
            )

        enriched.update(base)
        output_rows.append(enriched)

        if index == 1 or index % PROGRESS_EVERY == 0 or index == total_rows:
            percent = (index / total_rows) * 100 if total_rows else 100.0
            print_status(f"Scoring mask: {index}/{total_rows} ({percent:.1f}%)")

    output_fieldnames = list(rows[0].keys()) + extra_fields if rows else extra_fields
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print_status("Scoring mask completato.")
    print_status(f"Mask elaborate correttamente: {stats_ok}")
    print_status(f"Mask mancanti: {missing_mask}")
    print_status(f"Errori sulle mask: {stats_error}")
    print_status(f"Tier high: {tier_counts['high']}")
    print_status(f"Tier medium: {tier_counts['medium']}")
    print_status(f"Tier low: {tier_counts['low']}")
    print_status(f"Tier none: {tier_counts['none']}")
    print_status(f"Horizon high: {horizon_counts['high']}")
    print_status(f"Horizon medium: {horizon_counts['medium']}")
    print_status(f"Horizon low: {horizon_counts['low']}")
    print_status(f"Horizon none: {horizon_counts['none']}")
    print_status(f"Manifest salvato in: {args.output}")


if __name__ == "__main__":
    main()
