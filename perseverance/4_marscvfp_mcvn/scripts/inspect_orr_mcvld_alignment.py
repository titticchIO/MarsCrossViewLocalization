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
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm


from MarsCVFP.pds import PdsRgbRaster, read_hirise_crop_upsampled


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


def offsets(search_m: float, step_m: float) -> list[tuple[float, float]]:
    half = search_m / 2.0
    values = np.arange(-half, half + 1e-6, step_m, dtype=np.float32)
    return [(float(sample), float(line)) for line in values for sample in values]


def overlay(hirise: np.ndarray, rover: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = hirise.astype(np.float32).copy()
    valid = mask.astype(bool)
    out[valid] = 0.45 * out[valid] + 0.55 * rover.astype(np.float32)[valid]
    return np.clip(out, 0, 255).astype(np.uint8)


def normalize_gray(gray: np.ndarray) -> np.ndarray:
    finite = np.isfinite(gray)
    if not finite.any():
        return np.zeros_like(gray, dtype=np.uint8)
    lo = float(np.nanpercentile(gray[finite], 2))
    hi = float(np.nanpercentile(gray[finite], 98))
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((gray - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def edge_mask(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    hp = np.abs(highpass(grayscale(image), radius=1.5))
    hp[~valid.astype(bool)] = 0
    values = hp[valid.astype(bool)]
    if values.size < 64:
        return np.zeros(hp.shape, dtype=bool)
    threshold = float(np.percentile(values, 82))
    return hp >= threshold


def edge_overlay(hirise: np.ndarray, rover: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask.astype(bool)
    base = normalize_gray(grayscale(hirise))
    out = np.repeat((base * 0.45).astype(np.uint8)[:, :, None], 3, axis=2)
    rover_edges = edge_mask(rover, valid)
    hirise_edges = edge_mask(hirise, valid)
    out[hirise_edges] = np.array([0, 220, 255], dtype=np.uint8)
    out[rover_edges] = np.array([255, 45, 45], dtype=np.uint8)
    out[rover_edges & hirise_edges] = np.array([255, 255, 255], dtype=np.uint8)
    out[~valid] = np.clip(out[~valid] * 0.35, 0, 255).astype(np.uint8)
    return out


def checkerboard(hirise: np.ndarray, rover: np.ndarray, mask: np.ndarray, tile: int = 40) -> np.ndarray:
    yy, xx = np.indices(mask.shape)
    checks = ((yy // tile + xx // tile) % 2).astype(bool)
    valid = mask.astype(bool)
    out = hirise.astype(np.float32).copy()
    use_rover = checks & valid
    out[use_rover] = rover.astype(np.float32)[use_rover]
    out[~valid] *= 0.35
    return np.clip(out, 0, 255).astype(np.uint8)


def panel(image: np.ndarray, size: int) -> Image.Image:
    pil = Image.fromarray(image[:, :, :3], mode="RGB")
    pil.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (size, size), "white")
    out.paste(pil, ((size - pil.width) // 2, (size - pil.height) // 2))
    return out


def heatmap(scores: list[tuple[float, float, float]], search_m: float, step_m: float, size: int) -> Image.Image:
    values = np.arange(-search_m / 2.0, search_m / 2.0 + 1e-6, step_m, dtype=np.float32)
    grid = np.full((len(values), len(values)), np.nan, dtype=np.float32)
    index = {round(float(value), 6): idx for idx, value in enumerate(values)}
    for sample_m, line_m, score in scores:
        row = index.get(round(line_m, 6))
        col = index.get(round(sample_m, 6))
        if row is not None and col is not None:
            grid[row, col] = score
    finite = np.isfinite(grid)
    if finite.any():
        lo = float(np.nanpercentile(grid, 5))
        hi = float(np.nanpercentile(grid, 95))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip((grid - lo) / (hi - lo), 0.0, 1.0)
    else:
        norm = np.zeros_like(grid)
    rgb = np.zeros((*grid.shape, 3), dtype=np.uint8)
    rgb[:, :, 0] = (norm * 255).astype(np.uint8)
    rgb[:, :, 1] = (np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0) * 200).astype(np.uint8)
    rgb[:, :, 2] = ((1.0 - norm) * 255).astype(np.uint8)
    rgb[~finite] = 0
    img = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    center = size // 2
    draw.line((center, 0, center, size), fill="white")
    draw.line((0, center, size, center), fill="white")
    return img


def read_rgb(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR))


def read_mask(path: Path, size: int) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)) > 127


def resolve(path_text: str, root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else root / path


def make_contact(rows: list[dict[str, Any]], path: Path, max_rows: int) -> None:
    rows = rows[:max_rows]
    if not rows:
        return
    panel_size = 230
    label_h = 70
    cols = 5
    sheet = Image.new("RGB", (cols * panel_size, len(rows) * (panel_size + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_idx, row in enumerate(rows):
        y = row_idx * (panel_size + label_h)
        images = [
            ("RZS", row["_rover"]),
            ("HiRISE center", row["_center"]),
            ("Overlay center", row["_overlay_center"]),
            ("Overlay best", row["_overlay_best"]),
            ("Score map", row["_heatmap"]),
        ]
        for col_idx, (label, image) in enumerate(images):
            x = col_idx * panel_size
            if col_idx == 0:
                text = (
                    f"{row['sample_id']}\n"
                    f"best={float(row['best_error_m']):.1f}m "
                    f"center={float(row['center_score']):.3f} "
                    f"best_score={float(row['best_score']):.3f}"
                )
            else:
                text = label
            draw.text((x + 5, y + 5), text[:110], fill="black")
            sheet.paste(panel(image, panel_size), (x, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=92)


def make_detail_panel(row: dict[str, Any], path: Path) -> None:
    panel_size = 280
    label_h = 58
    title_h = 70
    columns = [
        ("RZS", row["_rover"]),
        ("HiRISE center", row["_center"]),
        ("HiRISE best", row["_best"]),
        ("Overlay center", row["_overlay_center"]),
        ("Overlay best", row["_overlay_best"]),
        ("Edges center\nred=RZS cyan=HiRISE white=match", row["_edge_center"]),
        ("Edges best\nred=RZS cyan=HiRISE white=match", row["_edge_best"]),
        ("Checker center", row["_checker_center"]),
        ("Checker best", row["_checker_best"]),
        ("Score map", row["_heatmap"]),
    ]
    cols = 3
    rows_n = 3
    cell_h = panel_size + label_h
    sheet = Image.new("RGB", (cols * panel_size, title_h + rows_n * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    title = (
        f"{row['sample_id']} | best shift=({float(row['best_offset_sample_m']):.1f}, "
        f"{float(row['best_offset_line_m']):.1f}) m | error={float(row['best_error_m']):.1f} m | "
        f"center_score={float(row['center_score']):.3f} best_score={float(row['best_score']):.3f}"
    )
    draw.text((8, 8), title[:170], fill="black")
    for idx, (label, image) in enumerate(columns):
        x = (idx % cols) * panel_size
        y = title_h + (idx // cols) * cell_h
        sheet.paste(panel(image, panel_size), (x, y))
        draw.text((x + 6, y + panel_size + 5), label[:120], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=94)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect whether ORR MCVLD positives are centered on HiRISE.")
    parser.add_argument("--csv", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/splits/val.csv"))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path("tmp/orr_mcvld_alignment_inspect"))
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Optional path for the alignment summary CSV. Defaults to output-dir/alignment_summary.csv.",
    )
    parser.add_argument("--max-samples", type=int, default=30)
    parser.add_argument("--image-size", type=int, default=400)
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--search-window-m", type=float, default=30.0)
    parser.add_argument("--step-m", type=float, default=1.0)
    parser.add_argument("--sort-by", choices=["best_error", "mask", "center_score"], default="best_error")
    parser.add_argument("--save-detail-panels", action="store_true")
    parser.add_argument("--detail-count", type=int, default=20)
    args = parser.parse_args()

    root = Path(".").resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    with args.csv.open(newline="", encoding="utf-8") as handle:
        input_rows = list(csv.DictReader(handle))
    if args.max_samples > 0:
        input_rows = input_rows[: args.max_samples]

    out_rows: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    candidate_offsets = offsets(args.search_window_m, args.step_m)
    for row in tqdm(input_rows, desc="Inspect alignment"):
        rover = read_rgb(resolve(row["rover_dom_path"], root), args.image_size)
        mask = read_mask(resolve(row["valid_mask_path"], root), args.image_size)
        center_line = float(row["map_pixel_line"])
        center_sample = float(row["map_pixel_sample"])
        center_crop = read_hirise_crop_upsampled(
            orbital,
            center_sample=center_sample,
            center_line=center_line,
            output_size=args.image_size,
            output_mpp=args.target_mpp,
            source_mpp=args.orbital_mpp,
        )
        rover_hp = highpass(grayscale(rover))
        center_score = ncc(rover_hp, highpass(grayscale(center_crop)), mask)
        best_score = -float("inf")
        best_offset_sample_m = 0.0
        best_offset_line_m = 0.0
        best_crop = center_crop
        score_rows: list[tuple[float, float, float]] = []
        for offset_sample_m, offset_line_m in candidate_offsets:
            crop = read_hirise_crop_upsampled(
                orbital,
                center_sample=center_sample + offset_sample_m / args.orbital_mpp,
                center_line=center_line + offset_line_m / args.orbital_mpp,
                output_size=args.image_size,
                output_mpp=args.target_mpp,
                source_mpp=args.orbital_mpp,
            )
            score = ncc(rover_hp, highpass(grayscale(crop)), mask)
            score_rows.append((offset_sample_m, offset_line_m, score))
            if math.isfinite(score) and score > best_score:
                best_score = score
                best_offset_sample_m = offset_sample_m
                best_offset_line_m = offset_line_m
                best_crop = crop
        best_error_m = float(math.hypot(best_offset_sample_m, best_offset_line_m))
        result = {
            "sample_id": row["sample_id"],
            "stem": row["stem"],
            "site": row["site"],
            "drive": row["drive"],
            "mask_fraction": row["mask_fraction"],
            "center_score": f"{center_score:.6f}",
            "best_score": f"{best_score:.6f}",
            "best_offset_sample_m": f"{best_offset_sample_m:.3f}",
            "best_offset_line_m": f"{best_offset_line_m:.3f}",
            "best_error_m": f"{best_error_m:.3f}",
        }
        out_rows.append(result)
        contact = dict(result)
        contact["_rover"] = rover
        contact["_center"] = center_crop
        contact["_best"] = best_crop
        contact["_overlay_center"] = overlay(center_crop, rover, mask)
        contact["_overlay_best"] = overlay(best_crop, rover, mask)
        contact["_edge_center"] = edge_overlay(center_crop, rover, mask)
        contact["_edge_best"] = edge_overlay(best_crop, rover, mask)
        contact["_checker_center"] = checkerboard(center_crop, rover, mask)
        contact["_checker_best"] = checkerboard(best_crop, rover, mask)
        contact["_heatmap"] = np.asarray(heatmap(score_rows, args.search_window_m, args.step_m, args.image_size))
        contact_rows.append(contact)

    if args.sort_by == "best_error":
        contact_rows.sort(key=lambda item: float(item["best_error_m"]), reverse=True)
    elif args.sort_by == "mask":
        contact_rows.sort(key=lambda item: float(item["mask_fraction"]), reverse=True)
    elif args.sort_by == "center_score":
        contact_rows.sort(key=lambda item: float(item["center_score"]))

    csv_path = args.summary_csv or (args.output_dir / "alignment_summary.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    make_contact(contact_rows, args.output_dir / "alignment_contact_sheet.jpg", max_rows=min(args.max_samples, 40))
    if args.save_detail_panels:
        detail_dir = args.output_dir / "detail_panels"
        for idx, row in enumerate(contact_rows[: max(0, args.detail_count)], start=1):
            make_detail_panel(row, detail_dir / f"{idx:03d}_{row['sample_id']}.jpg")
    errors = np.asarray([float(row["best_error_m"]) for row in out_rows], dtype=np.float32)
    print(f"Saved: {csv_path}")
    print(f"Contact sheet: {args.output_dir / 'alignment_contact_sheet.jpg'}")
    if args.save_detail_panels:
        print(f"Detail panels: {args.output_dir / 'detail_panels'}")
    print(f"Samples: {len(out_rows)}")
    print(f"Best-shift mean/median: {errors.mean():.3f}/{np.median(errors):.3f} m")
    print(f"Best shift within 1/2/5 m: {(errors <= 1).mean():.3f}/{(errors <= 2).mean():.3f}/{(errors <= 5).mean():.3f}")


if __name__ == "__main__":
    main()
