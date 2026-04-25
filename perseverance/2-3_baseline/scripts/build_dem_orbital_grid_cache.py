from __future__ import annotations
# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in sorted(_PERS.glob('*/src')) + sorted(_PERS.glob('*/scripts')):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---


import argparse
import csv
import math
from pathlib import Path

import pandas as pd
from tqdm import tqdm


from build_dem_orbital_crops import DemRaster, relative_to_root, render_dem_crop


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a regular DEM-derived orbital grid for map localization."
    )
    parser.add_argument(
        "--reference-csv",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/manifests/perseverance_rover_orbital_2048_manifest.csv"),
    )
    parser.add_argument("--dem-raster", type=Path, required=True)
    parser.add_argument("--dem-label", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/dem_hillshade_grid_2048_stride512"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/manifests/perseverance_dem_hillshade_grid_2048_stride512_manifest.csv"),
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--line-margin", type=int, default=512)
    parser.add_argument("--sample-margin", type=int, default=1024)
    parser.add_argument(
        "--line-column",
        default="dem_pixel_line",
        help="Reference CSV center line. Falls back to center_map_pixel_line if missing.",
    )
    parser.add_argument(
        "--sample-column",
        default="dem_pixel_sample",
        help="Reference CSV center sample. Falls back to center_map_pixel_sample if missing.",
    )
    parser.add_argument(
        "--map-fallback-scale",
        type=float,
        default=1.0,
        help="Scale applied when falling back from map pixel centers to DEM pixel centers.",
    )
    parser.add_argument(
        "--output-center-scale",
        type=float,
        default=1.0,
        help="Scale applied to DEM centers written in center_map_pixel_* fields.",
    )
    parser.add_argument(
        "--mode",
        choices=["hillshade", "elevation", "slope", "hillshade_elevation"],
        default="hillshade",
    )
    parser.add_argument("--meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--azimuth", type=float, default=315.0)
    parser.add_argument("--altitude", type=float, default=45.0)
    parser.add_argument("--percentile-low", type=float, default=2.0)
    parser.add_argument("--percentile-high", type=float, default=98.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def aligned_range(min_value: float, max_value: float, margin: int, stride: int):
    start = math.floor((min_value - margin) / stride) * stride
    stop = math.ceil((max_value + margin) / stride) * stride
    return range(start, stop + stride, stride)


def valid_series(df: pd.DataFrame, preferred: str, fallback: str, fallback_scale: float) -> pd.Series:
    if preferred in df.columns:
        series = pd.to_numeric(df[preferred], errors="coerce").dropna()
        if not series.empty:
            return series
    if fallback not in df.columns:
        raise ValueError(f"Missing both {preferred} and {fallback}")
    return pd.to_numeric(df[fallback], errors="coerce").dropna() * fallback_scale


def main() -> None:
    args = parse_args()
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")
    if args.stride <= 0:
        raise ValueError("--stride must be > 0")

    root_dir = args.root_dir.resolve()
    reference_csv = (root_dir / args.reference_csv).resolve()
    dem_raster_path = (root_dir / args.dem_raster).resolve()
    dem_label_path = (root_dir / args.dem_label).resolve() if args.dem_label else None
    output_dir = (root_dir / args.output_dir).resolve()
    manifest_path = (root_dir / args.manifest).resolve()

    reference_df = pd.read_csv(reference_csv)
    line_values = valid_series(
        reference_df,
        args.line_column,
        "center_map_pixel_line",
        args.map_fallback_scale,
    )
    sample_values = valid_series(
        reference_df,
        args.sample_column,
        "center_map_pixel_sample",
        args.map_fallback_scale,
    )
    if line_values.empty or sample_values.empty:
        raise ValueError("Reference CSV does not contain valid centers.")

    line_centers = list(
        aligned_range(line_values.min(), line_values.max(), args.line_margin, args.stride)
    )
    sample_centers = list(
        aligned_range(sample_values.min(), sample_values.max(), args.sample_margin, args.stride)
    )

    dem = DemRaster(dem_raster_path, dem_label_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    created = 0
    skipped_existing = 0
    skipped_outside = 0
    grid_index = 0

    for center_line in tqdm(line_centers, desc="Build DEM grid"):
        for center_sample in sample_centers:
            grid_crop_id = (
                f"dem_grid_l{int(round(center_line)):06d}_"
                f"s{int(round(center_sample)):06d}_"
                f"{args.mode}_crop{args.crop_size}_stride{args.stride}"
            )
            crop_path = output_dir / f"{grid_crop_id}.png"
            if crop_path.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                try:
                    crop = dem.read_crop(center_sample, center_line, args.crop_size)
                    render_dem_crop(crop, args).save(crop_path)
                    created += 1
                except Exception:  # noqa: BLE001
                    skipped_outside += 1
                    continue

            rows.append(
                {
                    "grid_index": grid_index,
                    "grid_crop_id": grid_crop_id,
                    "cache_relpath": relative_to_root(crop_path, root_dir),
                    "crop_size_px": args.crop_size,
                    "stride_px": args.stride,
                    "center_map_pixel_line": f"{center_line * args.output_center_scale:.3f}",
                    "center_map_pixel_sample": f"{center_sample * args.output_center_scale:.3f}",
                    "center_dem_pixel_line": f"{center_line:.3f}",
                    "center_dem_pixel_sample": f"{center_sample:.3f}",
                    "source_raster": relative_to_root(dem_raster_path, root_dir),
                    "dem_render_mode": args.mode,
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
        "center_dem_pixel_line",
        "center_dem_pixel_sample",
        "source_raster",
        "dem_render_mode",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Reference rows: {len(reference_df)}")
    print(f"Line centers: {len(line_centers)}")
    print(f"Sample centers: {len(sample_centers)}")
    print(f"Manifest rows: {len(rows)}")
    print(f"Created crops: {created}")
    print(f"Skipped existing crops: {skipped_existing}")
    print(f"Skipped outside raster: {skipped_outside}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
