from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from generate_perseverance_hard_negatives import (
    PdsRgbRaster,
    parse_float,
    read_csv_rows,
    relative_to_root,
    write_csv_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate reusable local orbital candidate grids for Perseverance "
            "measurement-model training."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Input pair CSV with crop_id and center_map_pixel_* columns.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="Output CSV extended with local candidate grid columns.",
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--raster",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"),
    )
    parser.add_argument(
        "--raster-label",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/pds_navcam_local_grid_w60_s10_512_jpg"),
    )
    parser.add_argument("--window-size-m", type=float, default=60.0)
    parser.add_argument("--candidate-step-m", type=float, default=10.0)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--crop-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def offset_values(window_size_m: float, step_m: float) -> list[float]:
    if window_size_m <= 0:
        raise ValueError("--window-size-m must be > 0")
    if step_m <= 0:
        raise ValueError("--candidate-step-m must be > 0")
    steps = window_size_m / step_m
    if not math.isclose(steps, round(steps), rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("--window-size-m must be divisible by --candidate-step-m")
    half_steps = int(round(steps)) // 2
    if int(round(steps)) % 2 != 0:
        raise ValueError(
            "--window-size-m / --candidate-step-m must be even so the grid is centered"
        )
    return [index * step_m for index in range(-half_steps, half_steps + 1)]


def candidate_id(base_crop_id: str, line_offset_m: float, sample_offset_m: float) -> str:
    def key(value: float) -> str:
        prefix = "p" if value >= 0 else "m"
        return f"{prefix}{abs(int(round(value))):03d}"

    return f"{base_crop_id}_local_l{key(line_offset_m)}_s{key(sample_offset_m)}"


def build_grid_fields(candidates: list[dict[str, str]]) -> dict[str, str]:
    return {
        "local_candidate_count": str(len(candidates)),
        "local_candidate_crop_ids": "|".join(
            candidate["local_candidate_crop_id"] for candidate in candidates
        ),
        "local_candidate_crop_relpaths": "|".join(
            candidate["local_candidate_crop_relpath"] for candidate in candidates
        ),
        "local_candidate_distances_m": "|".join(
            candidate["local_candidate_distance_m"] for candidate in candidates
        ),
        "local_candidate_offset_line_m": "|".join(
            candidate["local_candidate_offset_line_m"] for candidate in candidates
        ),
        "local_candidate_offset_sample_m": "|".join(
            candidate["local_candidate_offset_sample_m"] for candidate in candidates
        ),
        "local_candidate_center_map_pixel_lines": "|".join(
            candidate["local_candidate_center_map_pixel_line"] for candidate in candidates
        ),
        "local_candidate_center_map_pixel_samples": "|".join(
            candidate["local_candidate_center_map_pixel_sample"] for candidate in candidates
        ),
    }


def save_crop(image: Image.Image, path: Path, crop_format: str, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if crop_format == "jpg":
        image.save(path, quality=jpeg_quality)
    else:
        image.save(path, format="PNG", compress_level=6)


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    input_csv = (root_dir / args.input_csv).resolve()
    output_csv = (root_dir / args.output_csv).resolve()
    output_dir = (root_dir / args.output_dir).resolve()
    raster_path = (root_dir / args.raster).resolve()
    raster_label = (root_dir / args.raster_label).resolve()
    extension = "jpg" if args.crop_format == "jpg" else "png"

    rows, fieldnames = read_csv_rows(input_csv)
    if args.max_items is not None:
        if args.max_items < 1:
            raise ValueError("--max-items must be >= 1")
        rows = rows[: args.max_items]

    offsets_m = offset_values(args.window_size_m, args.candidate_step_m)
    raster = PdsRgbRaster(raster_path, raster_label)
    output_dir.mkdir(parents=True, exist_ok=True)

    extra_fields = [
        "local_candidate_count",
        "local_candidate_crop_ids",
        "local_candidate_crop_relpaths",
        "local_candidate_distances_m",
        "local_candidate_offset_line_m",
        "local_candidate_offset_sample_m",
        "local_candidate_center_map_pixel_lines",
        "local_candidate_center_map_pixel_samples",
    ]
    output_fieldnames = list(fieldnames)
    for field in extra_fields:
        if field not in output_fieldnames:
            output_fieldnames.append(field)

    output_rows: list[dict[str, str]] = []
    cached_fields: dict[str, dict[str, str]] = {}
    generated = 0
    reused = 0
    skipped_missing_center = 0
    skipped_outside_raster = 0

    for row_index, row in enumerate(tqdm(rows, desc="Generate local grids")):
        center_line = parse_float(row.get("center_map_pixel_line", ""))
        center_sample = parse_float(row.get("center_map_pixel_sample", ""))
        base_crop_id = row.get("crop_id") or f"row_{row_index:06d}"
        if center_line is None or center_sample is None:
            skipped_missing_center += 1
            continue

        if base_crop_id in cached_fields:
            output_row = dict(row)
            output_row.update(cached_fields[base_crop_id])
            output_rows.append(output_row)
            reused += 1
            continue

        candidates: list[dict[str, str]] = []
        failed = False
        for line_offset_m in offsets_m:
            for sample_offset_m in offsets_m:
                candidate_line = center_line + line_offset_m / args.meters_per_pixel
                candidate_sample = center_sample + sample_offset_m / args.meters_per_pixel
                local_id = candidate_id(base_crop_id, line_offset_m, sample_offset_m)
                crop_path = output_dir / f"{local_id}_crop{args.crop_size}.{extension}"

                try:
                    crop = raster.read_crop(
                        center_sample=candidate_sample,
                        center_line=candidate_line,
                        crop_size=args.crop_size,
                    )
                except ValueError:
                    failed = True
                    skipped_outside_raster += 1
                    break

                if args.overwrite or not crop_path.exists():
                    save_crop(
                        Image.fromarray(crop, mode="RGB"),
                        crop_path,
                        args.crop_format,
                        args.jpeg_quality,
                    )
                    generated += 1

                candidates.append(
                    {
                        "local_candidate_crop_id": local_id,
                        "local_candidate_crop_relpath": relative_to_root(
                            crop_path,
                            root_dir,
                        ),
                        "local_candidate_distance_m": (
                            f"{math.hypot(line_offset_m, sample_offset_m):.3f}"
                        ),
                        "local_candidate_offset_line_m": f"{line_offset_m:.3f}",
                        "local_candidate_offset_sample_m": f"{sample_offset_m:.3f}",
                        "local_candidate_center_map_pixel_line": f"{candidate_line:.3f}",
                        "local_candidate_center_map_pixel_sample": (
                            f"{candidate_sample:.3f}"
                        ),
                    }
                )
            if failed:
                break

        expected_count = len(offsets_m) * len(offsets_m)
        if failed or len(candidates) != expected_count:
            continue

        grid_fields = build_grid_fields(candidates)
        output_row = dict(row)
        output_row.update(grid_fields)
        output_rows.append(output_row)
        cached_fields[base_crop_id] = grid_fields

    write_csv_rows(output_rows, output_csv, output_fieldnames)
    print(f"Input rows: {len(rows)}")
    print(f"Output rows: {len(output_rows)}")
    print(f"Unique crop IDs with local grids: {len(cached_fields)}")
    print(f"Candidate grid: {len(offsets_m)}x{len(offsets_m)} = {len(offsets_m) ** 2}")
    print(f"Generated candidate crops: {generated}")
    print(f"Reused rows from cached crop_id grids: {reused}")
    print(f"Skipped rows without map center: {skipped_missing_center}")
    print(f"Skipped crop IDs outside raster: {skipped_outside_raster}")
    print(f"Output CSV: {output_csv}")
    print(f"Output crops: {output_dir}")


if __name__ == "__main__":
    main()
