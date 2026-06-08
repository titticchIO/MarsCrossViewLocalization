from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from build_pds_navcam_rad_dataset import PdsRgbRaster, read_pds_image
from generate_pds_navcam_orthophoto_test import (
    as_rgb_uint8,
    load_optional_geometry,
    parse_rover_origin_in_site,
    valid_xyz_mask,
)


def relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return path.relative_to(root_dir).as_posix()
    except ValueError:
        return path.as_posix()


def parse_offsets(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def grayscale(image: np.ndarray) -> np.ndarray:
    return image[:, :, :3].astype(np.float32).mean(axis=2)


def gaussian_highpass(image: np.ndarray, radius: float = 3.0) -> np.ndarray:
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L")
    blurred = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    return image.astype(np.float32) - blurred


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32)
    gx = np.zeros_like(image)
    gy = np.zeros_like(image)
    gx[:, 1:-1] = 0.5 * (image[:, 2:] - image[:, :-2])
    gy[1:-1, :] = 0.5 * (image[2:, :] - image[:-2, :])
    return np.sqrt(gx * gx + gy * gy)


def normalized_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool) & np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 10:
        return float("nan")
    av = a[valid].astype(np.float64)
    bv = b[valid].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    denom = math.sqrt(float(np.sum(av * av) * np.sum(bv * bv)))
    if denom <= 0:
        return float("nan")
    return float(np.sum(av * bv) / denom)


def make_direction_offsets(radii_m: list[float]) -> list[tuple[str, float, float]]:
    offsets: list[tuple[str, float, float]] = [("true", 0.0, 0.0)]
    directions = [
        ("N", 0.0, -1.0),
        ("NE", 1.0, -1.0),
        ("E", 1.0, 0.0),
        ("SE", 1.0, 1.0),
        ("S", 0.0, 1.0),
        ("SW", -1.0, 1.0),
        ("W", -1.0, 0.0),
        ("NW", -1.0, -1.0),
    ]
    for radius in radii_m:
        for label, sample_sign, line_sign in directions:
            offsets.append((f"{label}_{radius:g}m", sample_sign * radius, line_sign * radius))
    return offsets


def save_rows(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def resize_panel(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    panel = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    panel.paste(image, (x, y))
    return panel


def make_contact_sheet(
    orthomosaic: np.ndarray,
    mask: np.ndarray,
    candidates: list[tuple[dict[str, Any], np.ndarray]],
    output_path: Path,
) -> None:
    panel_size = (256, 256)
    label_h = 28
    panels: list[tuple[str, Image.Image]] = [
        ("Orthomosaic", Image.fromarray(orthomosaic, mode="RGB")),
        ("Mask", Image.fromarray(mask.astype(np.uint8) * 255, mode="L").convert("RGB")),
    ]
    for row, crop in candidates:
        label = f"{row['label']}  ncc={row['ncc_highpass']:.3f}"
        panels.append((label, Image.fromarray(crop, mode="RGB")))

    cols = 5
    rows = int(math.ceil(len(panels) / cols))
    sheet = Image.new("RGB", (cols * panel_size[0], rows * (panel_size[1] + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (label, image) in enumerate(panels):
        row = idx // cols
        col = idx % cols
        x = col * panel_size[0]
        y = row * (panel_size[1] + label_h)
        draw.text((x + 8, y + 8), label, fill="black")
        sheet.paste(resize_panel(image, panel_size), (x, y + label_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def make_overlay_contact_sheet(
    candidates: list[tuple[dict[str, Any], np.ndarray]],
    orthomosaic: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
) -> None:
    panel_size = (256, 256)
    label_h = 28
    cols = 5
    rows = int(math.ceil(len(candidates) / cols))
    sheet = Image.new("RGB", (cols * panel_size[0], rows * (panel_size[1] + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (row, crop) in enumerate(candidates):
        overlay = overlay_mosaic_on_hirise(crop, orthomosaic, mask)
        label = f"{row['label']}  ncc={row['ncc_highpass']:.3f}"
        grid_row = idx // cols
        grid_col = idx % cols
        x = grid_col * panel_size[0]
        y = grid_row * (panel_size[1] + label_h)
        draw.text((x + 8, y + 8), label, fill="black")
        sheet.paste(resize_panel(Image.fromarray(overlay, mode="RGB"), panel_size), (x, y + label_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def build_orthomosaic(
    df: pd.DataFrame,
    root_dir: Path,
    rad_dir: Path,
    geometry_dir: Path,
    crop_size: int,
    meters_per_pixel: float,
    min_valid_fraction: float,
    min_range_m: float,
    max_range_m: float,
    max_abs_z_m: float,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    center_line = float(df.iloc[0]["center_map_pixel_line"])
    center_sample = float(df.iloc[0]["center_map_pixel_sample"])
    half = crop_size // 2

    sums = np.zeros((crop_size, crop_size, 3), dtype=np.float64)
    counts = np.zeros((crop_size, crop_size), dtype=np.float64)
    used_views: list[dict[str, Any]] = []

    for record in df.itertuples(index=False):
        rad_stem = Path(str(record.xml_name)).stem
        rad_img = rad_dir / f"{rad_stem}.IMG"
        rad_xml = rad_dir / f"{rad_stem}.xml"
        xyz, _, xyz_img = load_optional_geometry(geometry_dir, rad_stem, "XYZ")
        mxy, _, _ = load_optional_geometry(geometry_dir, rad_stem, "MXY")
        if xyz is None or xyz_img is None or not rad_img.exists() or not rad_xml.exists():
            continue

        origin = parse_rover_origin_in_site(xyz_img.with_suffix(".xml"))
        if origin is None:
            continue
        origin_x, origin_y, _ = origin

        rad_array, _ = read_pds_image(rad_img, rad_xml)
        rad_rgb = as_rgb_uint8(rad_array)
        valid = valid_xyz_mask(
            xyz,
            mxy,
            min_range_m=min_range_m,
            max_range_m=max_range_m,
            max_abs_z_m=max_abs_z_m,
            ignore_mxy=True,
            relative_z=True,
        )
        valid_fraction = float(valid.mean())
        if valid_fraction < min_valid_fraction:
            continue

        coords = xyz[:, :, :3]
        x = coords[:, :, 0][valid]
        y = coords[:, :, 1][valid]
        colors = rad_rgb[:, :, :3][valid].astype(np.float64)

        samples = center_sample + (y - origin_y) / meters_per_pixel
        lines = center_line - (x - origin_x) / meters_per_pixel
        cols = np.rint(samples - (center_sample - half)).astype(np.int64)
        rows = np.rint(lines - (center_line - half)).astype(np.int64)
        inside = (cols >= 0) & (cols < crop_size) & (rows >= 0) & (rows < crop_size)
        if not inside.any():
            continue

        np.add.at(sums, (rows[inside], cols[inside]), colors[inside])
        np.add.at(counts, (rows[inside], cols[inside]), 1.0)
        used_views.append(
            {
                "rad_stem": rad_stem,
                "valid_fraction": valid_fraction,
                "points_projected": int(x.size),
                "points_in_crop": int(inside.sum()),
                "fraction_in_crop": float(inside.mean()),
            }
        )

    mask = counts > 0
    mosaic = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
    mosaic[mask] = np.clip(sums[mask] / counts[mask, None], 0, 255).astype(np.uint8)
    return mosaic, mask, used_views


def overlay_mosaic_on_hirise(hirise: np.ndarray, mosaic: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = hirise.astype(np.float32).copy()
    overlay[mask] = 0.45 * overlay[mask] + 0.55 * mosaic[mask].astype(np.float32)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a local Navcam orthomosaic and compare it with true/shifted HiRISE candidate crops."
    )
    parser.add_argument("--dataset-csv", type=Path, required=True)
    parser.add_argument("--rad-dir", type=Path, default=Path("pdsimg-atlas-wget_2026-05-11T22_39_09_312"))
    parser.add_argument("--geometry-dir", type=Path, required=True)
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--map-meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--candidate-offsets-m", default="25,50")
    parser.add_argument("--min-valid-fraction", type=float, default=0.02)
    parser.add_argument("--min-range-m", type=float, default=0.5)
    parser.add_argument("--max-range-m", type=float, default=60.0)
    parser.add_argument("--max-abs-z-m", type=float, default=8.0)
    args = parser.parse_args()

    root_dir = Path(".").resolve()
    df = pd.read_csv(args.dataset_csv)
    if df.empty:
        raise ValueError("dataset CSV vuoto")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    orthomosaic, mask, used_views = build_orthomosaic(
        df=df,
        root_dir=root_dir,
        rad_dir=args.rad_dir,
        geometry_dir=args.geometry_dir,
        crop_size=args.crop_size,
        meters_per_pixel=args.map_meters_per_pixel,
        min_valid_fraction=args.min_valid_fraction,
        min_range_m=args.min_range_m,
        max_range_m=args.max_range_m,
        max_abs_z_m=args.max_abs_z_m,
    )
    if not used_views:
        raise ValueError("nessuna vista valida per costruire la mosaic")

    Image.fromarray(orthomosaic, mode="RGB").save(output_dir / "orthomosaic.png")
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(output_dir / "orthomosaic_mask.png")
    save_rows(used_views, output_dir / "used_views.csv")

    center_line = float(df.iloc[0]["center_map_pixel_line"])
    center_sample = float(df.iloc[0]["center_map_pixel_sample"])
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    true_crop = orbital.read_crop(center_sample, center_line, args.crop_size)
    overlay = overlay_mosaic_on_hirise(true_crop, orthomosaic, mask)
    Image.fromarray(true_crop, mode="RGB").save(output_dir / "hirise_true.png")
    Image.fromarray(overlay, mode="RGB").save(output_dir / "orthomosaic_on_hirise_true.png")

    mosaic_gray = grayscale(orthomosaic)
    mosaic_highpass = gaussian_highpass(mosaic_gray)
    mosaic_grad = gradient_magnitude(mosaic_highpass)

    candidate_rows: list[dict[str, Any]] = []
    candidate_images: list[tuple[dict[str, Any], np.ndarray]] = []
    candidate_dir = output_dir / "candidates"
    candidate_dir.mkdir(exist_ok=True)
    for label, offset_sample_m, offset_line_m in make_direction_offsets(parse_offsets(args.candidate_offsets_m)):
        sample = center_sample + offset_sample_m / args.map_meters_per_pixel
        line = center_line + offset_line_m / args.map_meters_per_pixel
        crop = orbital.read_crop(sample, line, args.crop_size)
        crop_gray = grayscale(crop)
        crop_highpass = gaussian_highpass(crop_gray)
        crop_grad = gradient_magnitude(crop_highpass)
        row = {
            "label": label,
            "offset_sample_m": offset_sample_m,
            "offset_line_m": offset_line_m,
            "offset_distance_m": float(math.hypot(offset_sample_m, offset_line_m)),
            "ncc_gray": normalized_correlation(mosaic_gray, crop_gray, mask),
            "ncc_highpass": normalized_correlation(mosaic_highpass, crop_highpass, mask),
            "ncc_gradient": normalized_correlation(mosaic_grad, crop_grad, mask),
            "candidate_path": relative_to_root(candidate_dir / f"{label}.png", root_dir),
        }
        Image.fromarray(crop, mode="RGB").save(candidate_dir / f"{label}.png")
        candidate_rows.append(row)
        candidate_images.append((row, crop))

    candidate_rows.sort(key=lambda row: row["ncc_highpass"], reverse=True)
    save_rows(candidate_rows, output_dir / "candidate_scores.csv")
    make_contact_sheet(orthomosaic, mask, candidate_images, output_dir / "candidate_contact_sheet.png")
    make_overlay_contact_sheet(
        candidates=candidate_images,
        orthomosaic=orthomosaic,
        mask=mask,
        output_path=output_dir / "candidate_overlay_contact_sheet.png",
    )

    true_rank = next(idx for idx, row in enumerate(candidate_rows, start=1) if row["label"] == "true")
    print(f"Views used: {len(used_views)}")
    print(f"Occupied mosaic pixels: {int(mask.sum())}")
    print(f"Mask fraction: {float(mask.mean()):.4f}")
    print(f"True crop rank by high-pass NCC: {true_rank}/{len(candidate_rows)}")
    for row in candidate_rows[:5]:
        print(
            f"{row['label']}: highpass={row['ncc_highpass']:.4f} "
            f"gray={row['ncc_gray']:.4f} grad={row['ncc_gradient']:.4f}"
        )
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
