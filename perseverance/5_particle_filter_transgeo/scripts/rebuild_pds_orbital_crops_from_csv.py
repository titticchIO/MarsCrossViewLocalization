from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from build_pds_navcam_rad_dataset import PdsRgbRaster, parse_float, relative_to_root, safe_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild orbital crops for an existing PDS Navcam CSV while keeping the "
            "same rover images and ground-truth centers. Useful for changing the "
            "orbital crop footprint, for example from 2048 px to 512 px."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_precise_horizon_dataset.csv"),
        help="Existing PDS dataset CSV with center_map_pixel_line/sample columns.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_precise_horizon_crop512_dataset.csv"),
        help="Output CSV with updated crop_relpath and crop_size_px.",
    )
    parser.add_argument(
        "--orbital-img",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"),
        help="PDS IMG orbital raster.",
    )
    parser.add_argument(
        "--orbital-xml",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"),
        help="PDS XML label for the orbital raster.",
    )
    parser.add_argument(
        "--output-crop-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/pds_navcam_rad_precise_horizon_512_jpg"),
        help="Directory where rebuilt crops will be written.",
    )
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument(
        "--crop-format",
        choices=["jpg", "png"],
        default="jpg",
        help="Output image format for orbital crops.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("."),
        help="Root used to store relative crop paths in the CSV.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite crop files even if they already exist.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Optional smoke-test limit on unique crop IDs. 0 means all crops.",
    )
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def save_crop(crop, path: Path, crop_format: str, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(crop, mode="RGB")
    if crop_format == "jpg":
        image.save(path, quality=jpeg_quality)
    else:
        image.save(path)


def main() -> None:
    args = parse_args()
    if args.crop_size <= 0:
        raise ValueError("--crop-size must be > 0")

    df = pd.read_csv(args.input_csv)
    require_columns(df, ["crop_id", "center_map_pixel_line", "center_map_pixel_sample"])

    root_dir = args.root_dir.resolve()
    output_crop_dir = args.output_crop_dir
    if not output_crop_dir.is_absolute():
        output_crop_dir = (root_dir / output_crop_dir).resolve()

    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)

    crops = (
        df[["crop_id", "center_map_pixel_line", "center_map_pixel_sample"]]
        .drop_duplicates(subset=["crop_id"])
        .reset_index(drop=True)
    )
    if args.max_items and args.max_items > 0:
        crops = crops.head(args.max_items).copy()
        df = df.loc[df["crop_id"].isin(set(crops["crop_id"].astype(str)))].copy()

    crop_path_by_id: dict[str, str] = {}
    crop_exists_by_id: dict[str, int] = {}
    extension = "jpg" if args.crop_format == "jpg" else "png"

    for _, row in tqdm(crops.iterrows(), total=len(crops), desc="Orbital crops"):
        crop_id = str(row["crop_id"])
        center_line = parse_float(row["center_map_pixel_line"])
        center_sample = parse_float(row["center_map_pixel_sample"])
        if center_line is None or center_sample is None:
            crop_exists_by_id[crop_id] = 0
            continue

        crop_name = f"{safe_name(crop_id)}_crop{args.crop_size}.{extension}"
        crop_path = output_crop_dir / crop_name
        try:
            if args.overwrite or not crop_path.exists():
                crop = orbital.read_crop(center_sample, center_line, args.crop_size)
                save_crop(crop, crop_path, args.crop_format, args.jpeg_quality)
            crop_exists_by_id[crop_id] = 1
            crop_path_by_id[crop_id] = relative_to_root(crop_path, root_dir)
        except Exception as exc:
            crop_exists_by_id[crop_id] = 0
            print(f"Skipping {crop_id}: {exc}")

    out = df.copy()
    out["crop_relpath"] = out["crop_id"].astype(str).map(crop_path_by_id).fillna("")
    out["crop_exists"] = out["crop_id"].astype(str).map(crop_exists_by_id).fillna(0).astype(int)
    out["crop_size_px"] = args.crop_size
    if "overhead_source_raster" in out.columns:
        out["overhead_source_raster"] = relative_to_root(args.orbital_img.resolve(), root_dir)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)

    print(f"Input CSV: {args.input_csv}")
    print(f"Rows written: {len(out)}")
    print(f"Unique crop IDs requested: {len(crops)}")
    print(f"Crops available: {int(out['crop_exists'].sum())} rows")
    print(f"Output crops: {output_crop_dir}")
    print(f"Output CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
