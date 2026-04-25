from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from generate_perseverance_hard_negatives import PdsRgbRaster, relative_to_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a regular grid of Perseverance orbital crops for map "
            "localization evaluation."
        )
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/manifests/perseverance_rover_orbital_2048_manifest.csv"),
        help="CSV containing rover map centers used to define the grid extent.",
    )
    parser.add_argument(
        "--raster",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"),
        help="Full orbital PDS IMG raster.",
    )
    parser.add_argument(
        "--raster-label",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"),
        help="PDS label for the orbital raster.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/orbital_grid_2048_stride512"),
        help="Directory where grid crop PNGs are saved.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/manifests/perseverance_orbital_grid_2048_stride512_manifest.csv"),
        help="Output grid manifest used by evaluate_map_localization_best.py.",
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument(
        "--line-margin",
        type=int,
        default=512,
        help="Extra pixels added above/below the rover line extent.",
    )
    parser.add_argument(
        "--sample-margin",
        type=int,
        default=1024,
        help="Extra pixels added left/right of the rover sample extent.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite crops even if PNG files already exist.",
    )
    return parser.parse_args()


def aligned_range(min_value: float, max_value: float, margin: int, stride: int):
    start = math.floor((min_value - margin) / stride) * stride
    stop = math.ceil((max_value + margin) / stride) * stride
    return range(start, stop + stride, stride)


def main() -> None:
    args = parse_args()
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")
    if args.stride <= 0:
        raise ValueError("--stride must be > 0")
    if args.line_margin < 0 or args.sample_margin < 0:
        raise ValueError("margins must be >= 0")

    reference_df = pd.read_csv(args.reference_csv)
    required_columns = {"center_map_pixel_line", "center_map_pixel_sample"}
    missing_columns = required_columns - set(reference_df.columns)
    if missing_columns:
        raise ValueError(
            f"Reference CSV missing columns: {sorted(missing_columns)}"
        )

    line_values = reference_df["center_map_pixel_line"].dropna().astype(float)
    sample_values = reference_df["center_map_pixel_sample"].dropna().astype(float)
    if line_values.empty or sample_values.empty:
        raise ValueError("Reference CSV does not contain valid map centers.")

    line_centers = list(
        aligned_range(
            min_value=line_values.min(),
            max_value=line_values.max(),
            margin=args.line_margin,
            stride=args.stride,
        )
    )
    sample_centers = list(
        aligned_range(
            min_value=sample_values.min(),
            max_value=sample_values.max(),
            margin=args.sample_margin,
            stride=args.stride,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    raster = PdsRgbRaster(args.raster, args.raster_label)
    rows = []
    created = 0
    skipped_existing = 0
    skipped_outside = 0

    total = len(line_centers) * len(sample_centers)
    grid_index = 0
    for center_line in tqdm(line_centers, desc="Build orbital grid"):
        for center_sample in sample_centers:
            grid_crop_id = (
                f"grid_l{int(round(center_line)):06d}_"
                f"s{int(round(center_sample)):06d}_"
                f"crop{args.crop_size}_stride{args.stride}"
            )
            crop_path = args.output_dir / f"{grid_crop_id}.png"

            if crop_path.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                try:
                    crop = raster.read_crop(
                        center_sample=center_sample,
                        center_line=center_line,
                        crop_size=args.crop_size,
                    )
                except ValueError:
                    skipped_outside += 1
                    continue
                Image.fromarray(crop, mode="RGB").save(crop_path)
                created += 1

            rows.append(
                {
                    "grid_index": grid_index,
                    "grid_crop_id": grid_crop_id,
                    "cache_relpath": relative_to_root(crop_path, args.root_dir),
                    "crop_size_px": args.crop_size,
                    "stride_px": args.stride,
                    "center_map_pixel_line": f"{center_line:.3f}",
                    "center_map_pixel_sample": f"{center_sample:.3f}",
                    "source_raster": relative_to_root(args.raster, args.root_dir),
                }
            )
            grid_index += 1

    fieldnames = [
        "grid_index",
        "grid_crop_id",
        "cache_relpath",
        "crop_size_px",
        "stride_px",
        "center_map_pixel_line",
        "center_map_pixel_sample",
        "source_raster",
    ]
    with args.manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Reference rows: {len(reference_df)}")
    print(f"Line centers: {len(line_centers)}")
    print(f"Sample centers: {len(sample_centers)}")
    print(f"Planned grid candidates: {total}")
    print(f"Manifest rows: {len(rows)}")
    print(f"Created crops: {created}")
    print(f"Skipped existing crops: {skipped_existing}")
    print(f"Skipped outside raster: {skipped_outside}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
