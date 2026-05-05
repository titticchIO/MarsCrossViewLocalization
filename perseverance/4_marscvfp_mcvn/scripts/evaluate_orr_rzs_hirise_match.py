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
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm


from MarsCVFP.pds import PdsRgbRaster, first_text, parse_array_metadata


def read_rzs_preview(img_path: Path, xml_path: Path, map_mpp: float) -> tuple[np.ndarray, np.ndarray, float]:
    root = ET.parse(xml_path).getroot()
    meta = parse_array_metadata(root)
    pixel_resolution = float(first_text(root, "pixel_resolution_x") or first_text(root, "pixel_resolution") or "0.01")
    physical_width_m = meta["width"] * pixel_resolution
    out_width = max(16, int(round(physical_width_m / map_mpp)))
    out_height = max(16, int(round(meta["height"] * pixel_resolution / map_mpp)))

    data = np.memmap(
        img_path,
        dtype=meta["dtype"],
        mode="r",
        offset=meta["offset"],
        shape=tuple(meta["axis_sizes"]),
    )
    lower_names = [name.lower() for name in meta["axis_names"]]
    line_axis = lower_names.index("line")
    sample_axis = lower_names.index("sample")
    band_axis = lower_names.index("band") if "band" in lower_names else None
    array = np.asarray(data)
    if band_axis is not None:
        array = np.moveaxis(array, [line_axis, sample_axis, band_axis], [0, 1, 2])
    else:
        array = np.moveaxis(array, [line_axis, sample_axis], [0, 1])
        array = np.repeat(array[:, :, None], 3, axis=2)

    if array.dtype != np.uint8:
        array = array.astype(np.float32) * float(meta["scaling_factor"]) + float(meta["value_offset"])
        lo, hi = np.nanpercentile(array, [1, 99])
        if hi <= lo:
            hi = lo + 1.0
        array = np.clip((array - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    elif array.shape[2] > 3:
        array = array[:, :, :3]

    preview = Image.fromarray(array[:, :, :3], mode="RGB").resize((out_width, out_height), Image.Resampling.BILINEAR)
    rgb = np.asarray(preview, dtype=np.uint8)
    lum = rgb.astype(np.float32).mean(axis=2)
    mask = lum > 8.0
    return rgb, mask, physical_width_m


def grayscale(image: np.ndarray) -> np.ndarray:
    return image[:, :, :3].astype(np.float32).mean(axis=2)


def highpass(gray: np.ndarray, radius: float = 2.0) -> np.ndarray:
    pil = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8), mode="L")
    blur = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32)
    return gray.astype(np.float32) - blur


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    valid = mask.astype(bool) & np.isfinite(a) & np.isfinite(b)
    if int(valid.sum()) < 64:
        return float("nan")
    av = a[valid].astype(np.float64)
    bv = b[valid].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    denom = math.sqrt(float(np.sum(av * av) * np.sum(bv * bv)))
    if denom <= 0:
        return float("nan")
    return float(np.sum(av * bv) / denom)


def candidate_offsets(center_sample_m: float, center_line_m: float, window_m: float, step_m: float) -> list[tuple[float, float]]:
    half = window_m / 2.0
    values = np.arange(-half, half + 1e-6, step_m, dtype=np.float32)
    offsets: list[tuple[float, float]] = []
    for line_delta in values:
        for sample_delta in values:
            offsets.append((float(center_sample_m + sample_delta), float(center_line_m + line_delta)))
    return offsets


def overlay_crop(hirise: np.ndarray, rzs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = hirise.astype(np.float32).copy()
    valid = mask.astype(bool)
    overlay[valid] = 0.50 * overlay[valid] + 0.50 * rzs.astype(np.float32)[valid]
    return np.clip(overlay, 0, 255).astype(np.uint8)


def panel(image: np.ndarray, size: int = 220) -> Image.Image:
    pil = Image.fromarray(image, mode="RGB")
    pil.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (size, size), "white")
    out.paste(pil, ((size - pil.width) // 2, (size - pil.height) // 2))
    return out


def make_contact(rows: list[dict[str, Any]], output_path: Path, max_rows: int = 20) -> None:
    rows = rows[:max_rows]
    if not rows:
        return
    panel_size = 220
    label_h = 58
    cols = 4
    sheet = Image.new("RGB", (cols * panel_size, len(rows) * (panel_size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_idx, row in enumerate(rows):
        images = [
            ("RZS", row["_rzs"]),
            ("HiRISE true", row["_true"]),
            ("Best", row["_best"]),
            ("Overlay best", row["_overlay"]),
        ]
        y = row_idx * (panel_size + label_h)
        for col_idx, (label, image) in enumerate(images):
            x = col_idx * panel_size
            if col_idx == 0:
                text = (
                    f"{row['stem']}\n"
                    f"err={float(row['best_error_m']):.1f}m "
                    f"mask={float(row['mask_fraction']):.2f}"
                )
            else:
                text = label
            draw.text((x + 5, y + 5), text[:80], fill="black")
            sheet.paste(panel(image, panel_size), (x, y + label_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate downloaded ORR RZS orthorectified mosaics against HiRISE.")
    parser.add_argument("--manifest", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_download_manifests/orr_rzs_base_download_manifest.csv"))
    parser.add_argument("--rzs-dir", type=Path, default=Path(r"D:\mars_orr_rzs_base"))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/orr_rzs_hirise_match"))
    parser.add_argument("--map-mpp", type=float, default=0.25)
    parser.add_argument("--max-products", type=int, default=50)
    parser.add_argument("--min-mask-fraction", type=float, default=0.15)
    parser.add_argument("--prior-bias-sample-m", type=float, default=10.0)
    parser.add_argument("--prior-bias-line-m", type=float, default=0.0)
    parser.add_argument("--search-window-m", type=float, default=30.0)
    parser.add_argument("--search-step-m", type=float, default=2.5)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    rows: list[dict[str, Any]] = []
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))
    if args.max_products:
        manifest_rows = manifest_rows[: args.max_products]

    contact_rows: list[dict[str, Any]] = []
    for item in tqdm(manifest_rows, desc="RZS match"):
        stem = item["stem"]
        img_path = args.rzs_dir / f"{stem}.IMG"
        xml_path = args.rzs_dir / f"{stem}.xml"
        if not img_path.exists() or not xml_path.exists():
            continue
        try:
            rzs, mask, physical_width_m = read_rzs_preview(img_path, xml_path, args.map_mpp)
        except Exception as exc:
            rows.append({"stem": stem, "status": f"read_error:{exc}"})
            continue

        mask_fraction = float(mask.mean())
        crop_size = int(rzs.shape[0])
        center_line = float(item["map_pixel_line"])
        center_sample = float(item["map_pixel_sample"])
        try:
            true_crop = orbital.read_crop(center_sample, center_line, crop_size)
        except Exception as exc:
            rows.append({"stem": stem, "status": f"hirise_error:{exc}"})
            continue

        rzs_hp = highpass(grayscale(rzs))
        true_hp = highpass(grayscale(true_crop))
        true_score = ncc(rzs_hp, true_hp, mask)

        best_score = -float("inf")
        best_offset_sample_m = 0.0
        best_offset_line_m = 0.0
        best_crop = true_crop
        if mask_fraction >= args.min_mask_fraction:
            offsets = candidate_offsets(
                args.prior_bias_sample_m,
                args.prior_bias_line_m,
                args.search_window_m,
                args.search_step_m,
            )
        else:
            offsets = [(0.0, 0.0)]
        for offset_sample_m, offset_line_m in offsets:
            sample = center_sample + offset_sample_m / args.map_mpp
            line = center_line + offset_line_m / args.map_mpp
            crop = orbital.read_crop(sample, line, crop_size)
            score = ncc(rzs_hp, highpass(grayscale(crop)), mask)
            if math.isfinite(score) and score > best_score:
                best_score = score
                best_offset_sample_m = offset_sample_m
                best_offset_line_m = offset_line_m
                best_crop = crop

        best_error_m = float(math.hypot(best_offset_sample_m, best_offset_line_m))
        row = {
            "stem": stem,
            "status": "ok",
            "site": item["site"],
            "drive": item["drive"],
            "physical_width_m": f"{physical_width_m:.3f}",
            "preview_px": crop_size,
            "mask_fraction": f"{mask_fraction:.4f}",
            "true_ncc_highpass": f"{true_score:.6f}",
            "best_ncc_highpass": f"{best_score:.6f}",
            "best_offset_sample_m": f"{best_offset_sample_m:.3f}",
            "best_offset_line_m": f"{best_offset_line_m:.3f}",
            "best_error_m": f"{best_error_m:.3f}",
        }
        rows.append(row)
        if mask_fraction >= args.min_mask_fraction:
            contact_row = dict(row)
            contact_row["_rzs"] = rzs
            contact_row["_true"] = true_crop
            contact_row["_best"] = best_crop
            contact_row["_overlay"] = overlay_crop(best_crop, rzs, mask)
            contact_rows.append(contact_row)

    csv_path = args.output_dir / "summary.csv"
    fieldnames = [
        "stem",
        "status",
        "site",
        "drive",
        "physical_width_m",
        "preview_px",
        "mask_fraction",
        "true_ncc_highpass",
        "best_ncc_highpass",
        "best_offset_sample_m",
        "best_offset_line_m",
        "best_error_m",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    contact_rows.sort(key=lambda row: float(row["mask_fraction"]), reverse=True)
    make_contact(contact_rows, args.output_dir / "contact_sheet.jpg")

    ok_rows = [row for row in rows if row.get("status") == "ok" and "best_error_m" in row]
    usable = [row for row in ok_rows if float(row["mask_fraction"]) >= args.min_mask_fraction]
    print(f"Read rows: {len(rows)}")
    print(f"Usable by mask >= {args.min_mask_fraction}: {len(usable)}")
    if usable:
        errors = np.asarray([float(row["best_error_m"]) for row in usable], dtype=np.float32)
        print(f"Mean best error: {float(errors.mean()):.2f} m")
        print(f"Median best error: {float(np.median(errors)):.2f} m")
        print(f"Within 1 m: {float((errors <= 1.0).mean()):.3f}")
        print(f"Within 5 m: {float((errors <= 5.0).mean()):.3f}")
        print(f"Within 10 m: {float((errors <= 10.0).mean()):.3f}")
    print(f"Saved: {csv_path}")
    print(f"Contact sheet: {args.output_dir / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
