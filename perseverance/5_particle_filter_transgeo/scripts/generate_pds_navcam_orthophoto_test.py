from __future__ import annotations

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

from build_pds_navcam_rad_dataset import (
    PdsRgbRaster,
    child_named,
    child_text,
    local_name,
    normalize_to_uint8,
    parse_float,
    read_pds_image,
)


def product_stem(rad_stem: str, product: str) -> str:
    return rad_stem.replace("RAD", product.upper(), 1)


def resolve_path(path_text: str, root_dir: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else root_dir / path


def as_rgb_uint8(array: np.ndarray) -> np.ndarray:
    image = normalize_to_uint8(array, 1.0, 99.0)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    if image.shape[2] > 3:
        image = image[:, :, :3]
    return image


def load_optional_geometry(geometry_dir: Path, rad_stem: str, product: str) -> tuple[np.ndarray | None, dict[str, Any] | None, Path | None]:
    stem = product_stem(rad_stem, product)
    xml_path = geometry_dir / f"{stem}.xml"
    img_path = geometry_dir / f"{stem}.IMG"
    if not img_path.exists():
        img_path = geometry_dir / f"{stem}.img"
    if not xml_path.exists() or not img_path.exists():
        return None, None, None
    array, meta = read_pds_image(img_path, xml_path)
    return array, meta, img_path


def parse_rover_origin_in_site(xml_path: Path) -> tuple[float, float, float] | None:
    root = ET.parse(xml_path).getroot()
    for definition in root.iter():
        if local_name(definition.tag) != "Coordinate_Space_Definition":
            continue

        identifiers = [
            child.text.strip()
            for child in list(definition)
            if local_name(child.tag) == "local_identifier" and child.text
        ]
        if not any(identifier.startswith("ROVER_NAV_FRAME") for identifier in identifiers):
            continue

        reference_text = " ".join(
            node.text.strip().upper()
            for node in definition.iter()
            if local_name(node.tag) == "local_identifier_reference" and node.text
        )
        if "SITE_FRAME" not in reference_text:
            continue

        offset = child_named(definition, "Vector_Origin_Offset")
        if offset is None:
            continue
        x = parse_float(child_text(offset, "x_position"))
        y = parse_float(child_text(offset, "y_position"))
        z = parse_float(child_text(offset, "z_position"))
        if x is not None and y is not None and z is not None:
            return x, y, z
    return None


def valid_xyz_mask(
    xyz: np.ndarray,
    mxy: np.ndarray | None,
    min_range_m: float,
    max_range_m: float,
    max_abs_z_m: float,
    ignore_mxy: bool,
    relative_z: bool,
) -> np.ndarray:
    if xyz.ndim != 3 or xyz.shape[2] < 3:
        raise ValueError(f"XYZ array must be [H,W,3], got {xyz.shape}")
    coords = xyz[:, :, :3]
    valid = np.all(np.isfinite(coords), axis=2)
    valid &= np.all(np.abs(coords) < 1.0e5, axis=2)

    if mxy is not None and not ignore_mxy:
        mask = mxy[:, :, 0] if mxy.ndim == 3 else mxy
        valid &= np.isfinite(mask) & (mask > 0)

    x = coords[:, :, 0]
    y = coords[:, :, 1]
    z = coords[:, :, 2]
    radius = np.sqrt(x * x + y * y)
    valid &= radius >= min_range_m
    valid &= radius <= max_range_m
    if max_abs_z_m > 0:
        z_for_filter = z
        if relative_z and valid.any():
            z_for_filter = z - float(np.nanmedian(z[valid]))
        valid &= np.abs(z_for_filter) <= max_abs_z_m
    return valid


def rasterize_orthophoto(
    rgb: np.ndarray,
    xyz: np.ndarray,
    valid: np.ndarray,
    resolution_m: float,
    max_output_px: int,
    coordinate_mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    coords = xyz[:, :, :3]
    x = coords[:, :, 0][valid]
    y = coords[:, :, 1][valid]
    colors = rgb[:, :, :3][valid].astype(np.float32)
    if x.size == 0:
        raise ValueError("no_valid_xyz_points_after_filters")

    min_x = float(np.nanmin(x))
    max_x = float(np.nanmax(x))
    min_y = float(np.nanmin(y))
    max_y = float(np.nanmax(y))
    span_x = max(max_x - min_x, resolution_m)
    span_y = max(max_y - min_y, resolution_m)
    used_resolution = float(resolution_m)
    largest_span = max(span_x, span_y)
    if largest_span / used_resolution > max_output_px:
        used_resolution = largest_span / max_output_px

    if coordinate_mode == "map_north_up":
        width = int(math.ceil(span_y / used_resolution)) + 1
        height = int(math.ceil(span_x / used_resolution)) + 1
    else:
        width = int(math.ceil(span_x / used_resolution)) + 1
        height = int(math.ceil(span_y / used_resolution)) + 1
    width = max(1, min(width, max_output_px + 1))
    height = max(1, min(height, max_output_px + 1))

    if coordinate_mode == "map_north_up":
        # In the Perseverance traverse table, map sample follows local/site Y
        # and map line decreases as local/site X increases. This keeps the
        # generated orthophoto in the same north-up convention as the HiRISE crop.
        col = np.floor((y - min_y) / used_resolution).astype(np.int64)
        row = np.floor((max_x - x) / used_resolution).astype(np.int64)
    else:
        col = np.floor((x - min_x) / used_resolution).astype(np.int64)
        row = np.floor((max_y - y) / used_resolution).astype(np.int64)
    col = np.clip(col, 0, width - 1)
    row = np.clip(row, 0, height - 1)

    sums = np.zeros((height, width, 3), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    np.add.at(sums, (row, col), colors)
    np.add.at(counts, (row, col), 1.0)

    ortho = np.zeros((height, width, 3), dtype=np.uint8)
    occupied = counts > 0
    ortho[occupied] = np.clip(sums[occupied] / counts[occupied, None], 0, 255).astype(np.uint8)
    mask = (occupied.astype(np.uint8) * 255)
    stats = {
        "valid_points": float(x.size),
        "occupied_cells": float(occupied.sum()),
        "resolution_m": used_resolution,
        "extent_x_m": span_x,
        "extent_y_m": span_y,
        "min_x_m": min_x,
        "max_x_m": max_x,
        "min_y_m": min_y,
        "max_y_m": max_y,
    }
    return ortho, mask, stats


def colorize_values(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    lo, hi = np.percentile(values, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(np.nanmin(values))
        hi = float(np.nanmax(values))
    if hi <= lo:
        normalized = np.zeros_like(values, dtype=np.float32)
    else:
        normalized = np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    red = (255.0 * normalized).astype(np.uint8)
    green = (255.0 * (1.0 - np.abs(normalized - 0.5) * 2.0)).astype(np.uint8)
    blue = (255.0 * (1.0 - normalized)).astype(np.uint8)
    return np.stack([red, green, blue], axis=1)


def make_projected_hirise_overlay(
    orbital: PdsRgbRaster,
    xyz: np.ndarray,
    valid: np.ndarray,
    geometry_xml_path: Path,
    record: Any,
    crop_size: int,
    meters_per_pixel: float,
    output_path: Path,
) -> dict[str, Any]:
    origin = parse_rover_origin_in_site(geometry_xml_path)
    if origin is None:
        raise ValueError("missing_rover_nav_to_site_origin")
    origin_x, origin_y, origin_z = origin

    center_line = float(getattr(record, "center_map_pixel_line"))
    center_sample = float(getattr(record, "center_map_pixel_sample"))
    half = crop_size // 2
    crop = orbital.read_crop(center_sample, center_line, crop_size)

    coords = xyz[:, :, :3]
    x = coords[:, :, 0][valid]
    y = coords[:, :, 1][valid]
    z = coords[:, :, 2][valid]
    if x.size == 0:
        raise ValueError("no_valid_points_to_project")

    samples = center_sample + (y - origin_y) / meters_per_pixel
    lines = center_line - (x - origin_x) / meters_per_pixel
    cols = np.rint(samples - (center_sample - half)).astype(np.int64)
    rows = np.rint(lines - (center_line - half)).astype(np.int64)
    inside = (cols >= 0) & (cols < crop_size) & (rows >= 0) & (rows < crop_size)
    if not inside.any():
        raise ValueError("projected_points_outside_contact_crop")

    rows = rows[inside]
    cols = cols[inside]
    colors = colorize_values(z[inside] - origin_z)

    accum = np.zeros((crop_size, crop_size, 3), dtype=np.float64)
    counts = np.zeros((crop_size, crop_size), dtype=np.float64)
    np.add.at(accum, (rows, cols), colors.astype(np.float64))
    np.add.at(counts, (rows, cols), 1.0)
    occupied = counts > 0
    overlay = crop.astype(np.float32)
    point_colors = np.zeros_like(overlay)
    point_colors[occupied] = accum[occupied] / counts[occupied, None]
    overlay[occupied] = 0.45 * overlay[occupied] + 0.55 * point_colors[occupied]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    image = Image.fromarray(overlay, mode="RGB")
    draw = ImageDraw.Draw(image)
    min_col, max_col = int(cols.min()), int(cols.max())
    min_row, max_row = int(rows.min()), int(rows.max())
    draw.rectangle((min_col, min_row, max_col, max_row), outline=(255, 0, 0), width=2)
    draw.line((half - 10, half, half + 10, half), fill=(0, 255, 255), width=2)
    draw.line((half, half - 10, half, half + 10), fill=(0, 255, 255), width=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

    return {
        "path": output_path,
        "projected_points": int(x.size),
        "projected_points_in_crop": int(inside.sum()),
        "projected_fraction_in_crop": float(inside.mean()),
        "rover_origin_x_site_m": origin_x,
        "rover_origin_y_site_m": origin_y,
        "rover_origin_z_site_m": origin_z,
    }


def resize_panel(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    panel = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    panel.paste(image, (x, y))
    return panel


def rotate_panel(image: Image.Image, angle_degrees: float | None) -> Image.Image:
    if angle_degrees is None:
        return image
    return image.rotate(angle_degrees, resample=Image.Resampling.BICUBIC, expand=True)


def make_contact_sheet(
    rad_rgb: np.ndarray,
    ortho: np.ndarray,
    mask: np.ndarray,
    orbital_crop_path: Path | None,
    output_path: Path,
    camera_rotation_degrees: float | None = None,
    extra_panels: list[tuple[str, Path]] | None = None,
) -> None:
    panel_size = (420, 420)
    ortho_image = rotate_panel(Image.fromarray(ortho), camera_rotation_degrees)
    mask_image = rotate_panel(Image.fromarray(mask).convert("RGB"), camera_rotation_degrees)
    images: list[tuple[str, Image.Image]] = [
        ("Navcam RAD", Image.fromarray(rad_rgb)),
        ("Generated ortho", ortho_image),
        ("Ortho valid mask", mask_image),
    ]
    if orbital_crop_path is not None and orbital_crop_path.exists():
        crop_image = rotate_panel(Image.open(orbital_crop_path), camera_rotation_degrees)
        images.append(("HiRISE crop", crop_image))
    for label, path in extra_panels or []:
        if path.exists():
            images.append((label, rotate_panel(Image.open(path), camera_rotation_degrees)))

    label_h = 28
    sheet = Image.new("RGB", (panel_size[0] * len(images), panel_size[1] + label_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (label, image) in enumerate(images):
        x = idx * panel_size[0]
        draw.text((x + 10, 8), label, fill="black")
        sheet.paste(resize_panel(image, panel_size), (x, label_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def write_report(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output_csv.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a small set of orthophotos from Navcam RAD + XYZ/MXY geometry products."
    )
    parser.add_argument("--dataset-csv", type=Path, default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_precise_horizon_dataset.csv"))
    parser.add_argument("--rad-dir", type=Path, default=Path("pdsimg-atlas-wget_2026-05-11T22_39_09_312"))
    parser.add_argument("--geometry-dir", type=Path, default=Path("pdsimg-atlas-wget_2026-05-13T06_21_44_730_geometry_sample"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/pds_navcam_orthophoto_test"))
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument(
        "--contact-crop-size",
        type=int,
        default=0,
        help="If >0, extract this HiRISE crop size from the orbital raster for the contact sheet.",
    )
    parser.add_argument("--xyz-product", choices=["XYZ", "XYM"], default="XYZ")
    parser.add_argument("--max-items", type=int, default=5)
    parser.add_argument("--resolution-m", type=float, default=0.05)
    parser.add_argument("--min-range-m", type=float, default=0.5)
    parser.add_argument("--max-range-m", type=float, default=60.0)
    parser.add_argument("--max-abs-z-m", type=float, default=8.0)
    parser.add_argument("--ignore-mxy", action="store_true")
    parser.add_argument("--relative-z-filter", action="store_true")
    parser.add_argument("--max-output-px", type=int, default=1200)
    parser.add_argument(
        "--ortho-coordinate-mode",
        choices=["legacy", "map_north_up"],
        default="legacy",
        help="Use map_north_up to align local/site XYZ axes with the HiRISE crop axes.",
    )
    parser.add_argument(
        "--align-contact-camera",
        action="store_true",
        help="Rotate generated ortho, mask, and HiRISE crop so camera azimuth points upward.",
    )
    parser.add_argument(
        "--camera-rotation-offset-deg",
        type=float,
        default=0.0,
        help="Extra rotation added to navcam_instrument_azimuth_site for visual debugging.",
    )
    parser.add_argument(
        "--project-xyz-on-hirise",
        action="store_true",
        help="Project XYZ points into the HiRISE crop using the rover pose and draw an overlay.",
    )
    parser.add_argument("--map-meters-per-pixel", type=float, default=0.25)
    args = parser.parse_args()

    root_dir = args.root_dir.resolve()
    dataset_csv = resolve_path(str(args.dataset_csv), root_dir)
    rad_dir = resolve_path(str(args.rad_dir), root_dir)
    geometry_dir = resolve_path(str(args.geometry_dir), root_dir)
    output_dir = resolve_path(str(args.output_dir), root_dir)
    orbital = None
    if args.contact_crop_size > 0:
        orbital_img = resolve_path(str(args.orbital_img), root_dir)
        orbital_xml = resolve_path(str(args.orbital_xml), root_dir)
        orbital = PdsRgbRaster(orbital_img, orbital_xml)

    df = pd.read_csv(dataset_csv)
    rows: list[dict[str, Any]] = []
    attempts = 0
    generated = 0

    for record in tqdm(df.itertuples(index=False), total=len(df), desc="Orthophoto test"):
        if generated >= args.max_items:
            break
        attempts += 1
        rad_xml_name = str(getattr(record, "xml_name"))
        rad_stem = Path(rad_xml_name).stem
        rad_img = rad_dir / f"{rad_stem}.IMG"
        rad_xml = rad_dir / f"{rad_stem}.xml"
        if not rad_img.exists() or not rad_xml.exists():
            continue

        xyz, xyz_meta, xyz_img = load_optional_geometry(geometry_dir, rad_stem, args.xyz_product)
        if xyz is None:
            continue
        mxy, _, mxy_img = load_optional_geometry(geometry_dir, rad_stem, "MXY")

        try:
            rad_array, _ = read_pds_image(rad_img, rad_xml)
            rad_rgb = as_rgb_uint8(rad_array)
            valid = valid_xyz_mask(
                xyz,
                mxy,
                min_range_m=args.min_range_m,
                max_range_m=args.max_range_m,
                max_abs_z_m=args.max_abs_z_m,
                ignore_mxy=args.ignore_mxy,
                relative_z=args.relative_z_filter,
            )
            ortho, mask, stats = rasterize_orthophoto(
                rad_rgb,
                xyz,
                valid,
                resolution_m=args.resolution_m,
                max_output_px=args.max_output_px,
                coordinate_mode=args.ortho_coordinate_mode,
            )
        except Exception as exc:
            rows.append(
                {
                    "rad_stem": rad_stem,
                    "status": "error",
                    "error": str(exc),
                    "xyz_product": args.xyz_product,
                    "xyz_path": str(xyz_img or ""),
                    "mxy_path": str(mxy_img or ""),
                }
            )
            continue

        sample_dir = output_dir / rad_stem
        sample_dir.mkdir(parents=True, exist_ok=True)
        ortho_path = sample_dir / f"{rad_stem}_ortho.png"
        mask_path = sample_dir / f"{rad_stem}_ortho_mask.png"
        contact_path = sample_dir / f"{rad_stem}_contact.png"
        Image.fromarray(ortho).save(ortho_path)
        Image.fromarray(mask).save(mask_path)

        crop_relpath = str(getattr(record, "crop_relpath", ""))
        crop_path = resolve_path(crop_relpath, root_dir) if crop_relpath else None
        contact_crop_relpath = crop_relpath
        overlay_info: dict[str, Any] = {}
        overlay_path: Path | None = None
        if orbital is not None:
            try:
                center_line = float(getattr(record, "center_map_pixel_line"))
                center_sample = float(getattr(record, "center_map_pixel_sample"))
                contact_crop = orbital.read_crop(center_sample, center_line, args.contact_crop_size)
                crop_path = sample_dir / f"{rad_stem}_hirise_crop{args.contact_crop_size}.png"
                Image.fromarray(contact_crop, mode="RGB").save(crop_path)
                contact_crop_relpath = str(crop_path.relative_to(root_dir))
            except Exception:
                pass
            if args.project_xyz_on_hirise and xyz_img is not None:
                try:
                    overlay_path = sample_dir / f"{rad_stem}_xyz_on_hirise{args.contact_crop_size}.png"
                    overlay_info = make_projected_hirise_overlay(
                        orbital=orbital,
                        xyz=xyz,
                        valid=valid,
                        geometry_xml_path=xyz_img.with_suffix(".xml"),
                        record=record,
                        crop_size=args.contact_crop_size,
                        meters_per_pixel=args.map_meters_per_pixel,
                        output_path=overlay_path,
                    )
                except Exception as exc:
                    overlay_path = None
                    overlay_info = {"projected_overlay_error": str(exc)}
        camera_rotation_degrees = None
        if args.align_contact_camera:
            try:
                camera_rotation_degrees = (
                    float(getattr(record, "navcam_instrument_azimuth_site"))
                    + args.camera_rotation_offset_deg
                )
            except Exception:
                camera_rotation_degrees = None
        make_contact_sheet(
            rad_rgb,
            ortho,
            mask,
            crop_path,
            contact_path,
            camera_rotation_degrees=camera_rotation_degrees,
            extra_panels=[]
            if overlay_path is None
            else [("XYZ on HiRISE", overlay_path)],
        )

        rows.append(
            {
                "rad_stem": rad_stem,
                "status": "ok",
                "orthophoto_path": str(ortho_path.relative_to(root_dir)),
                "mask_path": str(mask_path.relative_to(root_dir)),
                "contact_path": str(contact_path.relative_to(root_dir)),
                "crop_relpath": crop_relpath,
                "contact_crop_relpath": contact_crop_relpath,
                "xyz_product": args.xyz_product,
                "xyz_path": str(xyz_img.relative_to(root_dir)) if xyz_img else "",
                "mxy_path": str(mxy_img.relative_to(root_dir)) if mxy_img else "",
                "valid_fraction": f"{float(valid.mean()):.6f}",
                "valid_points": f"{stats['valid_points']:.0f}",
                "occupied_cells": f"{stats['occupied_cells']:.0f}",
                "resolution_m": f"{stats['resolution_m']:.4f}",
                "extent_x_m": f"{stats['extent_x_m']:.3f}",
                "extent_y_m": f"{stats['extent_y_m']:.3f}",
                "loc_site": getattr(record, "loc_site", ""),
                "loc_drive": getattr(record, "loc_drive", ""),
                "center_map_pixel_line": getattr(record, "center_map_pixel_line", ""),
                "center_map_pixel_sample": getattr(record, "center_map_pixel_sample", ""),
                "ortho_coordinate_mode": args.ortho_coordinate_mode,
                "camera_rotation_degrees": ""
                if camera_rotation_degrees is None
                else f"{camera_rotation_degrees:.3f}",
                "projected_overlay_relpath": ""
                if overlay_path is None
                else str(overlay_path.relative_to(root_dir)),
                "projected_points": overlay_info.get("projected_points", ""),
                "projected_points_in_crop": overlay_info.get("projected_points_in_crop", ""),
                "projected_fraction_in_crop": overlay_info.get("projected_fraction_in_crop", ""),
                "rover_origin_x_site_m": overlay_info.get("rover_origin_x_site_m", ""),
                "rover_origin_y_site_m": overlay_info.get("rover_origin_y_site_m", ""),
                "projected_overlay_error": overlay_info.get("projected_overlay_error", ""),
            }
        )
        generated += 1

    report_csv = output_dir / "orthophoto_report.csv"
    write_report(rows, report_csv)
    print(f"Rows scanned: {attempts}")
    print(f"Orthophotos generated: {generated}")
    print(f"Report: {report_csv}")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
