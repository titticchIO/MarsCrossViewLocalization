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
import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm


from MarsCVFP.pds import PdsRgbRaster, read_centered_product_crop, read_hirise_crop_upsampled


PRODUCTS = ("XYM", "XYZ", "DEM", "IDX", "ICM")

TRUE_VALUES = {"1", "true", "yes", "y", "accepted", "accept", "ok"}


def make_sample_id(item: dict[str, str]) -> str:
    return f"{int(item['site']):03d}_{int(item['drive']):04d}_{item['stem']}"


def relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def product_stem(rzs_stem: str, product: str) -> str:
    return rzs_stem.replace("_RZS_", f"_{product}_", 1)


def resolve_product(product_dirs: list[Path], rzs_stem: str, product: str) -> tuple[Path | None, Path | None]:
    stem = product_stem(rzs_stem, product)
    for directory in product_dirs:
        img = directory / f"{stem}.IMG"
        xml = directory / f"{stem}.xml"
        if img.exists() and xml.exists():
            return img, xml
        img_lower = directory / f"{stem}.img"
        if img_lower.exists() and xml.exists():
            return img_lower, xml
    return None, None


def _float_or_none(value: str | None) -> float | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _first_float(*values: str | None) -> float | None:
    for value in values:
        parsed = _float_or_none(value)
        if parsed is not None:
            return parsed
    return None


def load_refined_gt(path: Path) -> dict[str, tuple[float, float]]:
    """Load manually accepted center corrections in meters.

    The mapping accepts either `sample_id` or `stem` keys. Offsets are in the
    HiRISE map axes: positive sample is east/right, positive line is down.
    """
    refined: dict[str, tuple[float, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            accepted_value = row.get("accepted") or row.get("use_refined") or row.get("valid")
            if accepted_value is not None and str(accepted_value).strip().lower() not in TRUE_VALUES:
                continue
            sample_offset = _first_float(
                row.get("refined_offset_sample_m"),
                row.get("best_offset_sample_m"),
                row.get("offset_sample_m"),
            )
            line_offset = _first_float(
                row.get("refined_offset_line_m"),
                row.get("best_offset_line_m"),
                row.get("offset_line_m"),
            )
            if sample_offset is None or line_offset is None:
                continue
            keys = [str(row.get("sample_id", "")).strip(), str(row.get("stem", "")).strip()]
            for key in keys:
                if key:
                    refined[key] = (sample_offset, line_offset)
    return refined


def save_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if array.ndim == 2:
        Image.fromarray(array, mode="L").save(path)
    else:
        Image.fromarray(array[:, :, :3], mode="RGB").save(path)


def deterministic_negative_offsets(stem: str, coverage_m: float) -> list[tuple[float, float, float]]:
    seed = int(hashlib.sha1(stem.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    ratios = [0.25, 0.50, 0.75]
    offsets = []
    for ratio in ratios:
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        distance = coverage_m * ratio
        offsets.append((ratio, math.cos(angle) * distance, math.sin(angle) * distance))
    return offsets


def split_rows(
    rows: list[dict[str, Any]],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    group_column: str = "sitedrive",
) -> dict[str, list[dict[str, Any]]]:
    groups = sorted({str(row.get(group_column) or f"{row['site']:03d}{row['drive']:04d}") for row in rows})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    train_cut = int(round(len(groups) * train_ratio))
    val_cut = train_cut + int(round(len(groups) * val_ratio))
    train_groups = set(groups[:train_cut])
    val_groups = set(groups[train_cut:val_cut])
    out = {"train": [], "val": [], "test": []}
    for row in rows:
        key = str(row.get(group_column) or f"{row['site']:03d}{row['drive']:04d}")
        if key in train_groups:
            out["train"].append(row)
        elif key in val_groups:
            out["val"].append(row)
        else:
            out["test"].append(row)
    return out


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mask_from_rgb(rgb: np.ndarray, threshold: float) -> np.ndarray:
    gray = rgb[:, :, :3].astype(np.float32).mean(axis=2)
    return gray > threshold


def build_row(
    item: dict[str, str],
    rzs_dir: Path,
    product_dirs: list[Path],
    output_dir: Path,
    orbital: PdsRgbRaster,
    target_size: int,
    target_mpp: float,
    orbital_mpp: float,
    no_data_threshold: float,
    root: Path,
    refined_gt: dict[str, tuple[float, float]] | None = None,
    require_refined_gt: bool = False,
) -> dict[str, Any] | None:
    stem = item["stem"]
    sample_id = make_sample_id(item)
    refined_offset = None
    if refined_gt:
        refined_offset = refined_gt.get(sample_id) or refined_gt.get(stem)
    if require_refined_gt and refined_offset is None:
        return None

    rzs_img = rzs_dir / f"{stem}.IMG"
    rzs_xml = rzs_dir / f"{stem}.xml"
    if not rzs_img.exists() or not rzs_xml.exists():
        return None

    rzs_rgb, meta = read_centered_product_crop(
        rzs_img,
        rzs_xml,
        output_size=target_size,
        output_mpp=target_mpp,
    )
    if rzs_rgb.ndim == 2:
        rzs_rgb = np.repeat(rzs_rgb[:, :, None], 3, axis=2)
    valid = mask_from_rgb(rzs_rgb, no_data_threshold)
    product_flags: dict[str, int] = {}
    for product in PRODUCTS:
        img, xml = resolve_product(product_dirs, stem, product)
        product_flags[f"has_{product.lower()}"] = int(img is not None and xml is not None)
        if img is None or xml is None:
            continue
        try:
            product_crop, _ = read_centered_product_crop(
                img,
                xml,
                output_size=target_size,
                output_mpp=target_mpp,
                resample=Image.Resampling.NEAREST,
            )
        except Exception:
            continue
        if product_crop.ndim == 3:
            prod_mask = product_crop[:, :, :3].astype(np.float32).mean(axis=2) > 0
        else:
            prod_mask = product_crop.astype(np.float32) > 0
        if prod_mask.mean() > 0.01:
            valid &= prod_mask

    base_line = float(item["map_pixel_line"])
    base_sample = float(item["map_pixel_sample"])
    gt_offset_sample_m = float(refined_offset[0]) if refined_offset is not None else 0.0
    gt_offset_line_m = float(refined_offset[1]) if refined_offset is not None else 0.0
    line = base_line + gt_offset_line_m / orbital_mpp
    sample = base_sample + gt_offset_sample_m / orbital_mpp
    coverage_m = target_size * target_mpp
    positive = read_hirise_crop_upsampled(
        orbital,
        center_sample=sample,
        center_line=line,
        output_size=target_size,
        output_mpp=target_mpp,
        source_mpp=orbital_mpp,
    )
    sample_dir = output_dir / "samples" / sample_id
    rover_path = sample_dir / "rover_rzs.png"
    mask_path = sample_dir / "valid_mask.png"
    pos_path = sample_dir / "hirise_positive.png"
    save_png(rzs_rgb, rover_path)
    save_png((valid.astype(np.uint8) * 255), mask_path)
    save_png(positive, pos_path)

    negative_paths: list[str] = []
    neg_offset_rows: list[str] = []
    for ratio, off_sample_m, off_line_m in deterministic_negative_offsets(stem, coverage_m):
        neg = read_hirise_crop_upsampled(
            orbital,
            center_sample=sample + off_sample_m / orbital_mpp,
            center_line=line + off_line_m / orbital_mpp,
            output_size=target_size,
            output_mpp=target_mpp,
            source_mpp=orbital_mpp,
        )
        neg_path = sample_dir / f"hirise_negative_{ratio:.2f}.png"
        save_png(neg, neg_path)
        negative_paths.append(relative(neg_path, root))
        neg_offset_rows.append(f"{ratio:.2f}:{off_sample_m:.3f}:{off_line_m:.3f}")

    return {
        "sample_id": sample_id,
        "stem": stem,
        "site": int(item["site"]),
        "drive": int(item["drive"]),
        "sitedrive": item.get("sitedrive") or f"{int(item['site']):03d}{int(item['drive']):04d}",
        "rover_dom_path": relative(rover_path, root),
        "valid_mask_path": relative(mask_path, root),
        "hirise_positive_path": relative(pos_path, root),
        "hirise_negative_paths": "|".join(negative_paths),
        "negative_offsets_ratio_sample_line_m": "|".join(neg_offset_rows),
        "base_map_pixel_line": f"{base_line:.3f}",
        "base_map_pixel_sample": f"{base_sample:.3f}",
        "map_pixel_line": f"{line:.3f}",
        "map_pixel_sample": f"{sample:.3f}",
        "gt_offset_sample_m": f"{gt_offset_sample_m:.3f}",
        "gt_offset_line_m": f"{gt_offset_line_m:.3f}",
        "gt_source": "refined" if refined_offset is not None else "manifest",
        "target_size_px": target_size,
        "target_mpp": f"{target_mpp:.4f}",
        "coverage_m": f"{coverage_m:.3f}",
        "source_rzs_mpp": f"{float(meta['source_mpp']):.4f}",
        "mask_fraction": f"{float(valid.mean()):.4f}",
        **product_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a paper-like ORR MCVLD dataset from RZS/geometric products and HiRISE.")
    parser.add_argument("--manifest", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_download_manifests/orr_rzs_base_download_manifest.csv"))
    parser.add_argument("--rzs-dir", type=Path, default=Path(r"D:\mars_orr_rzs_base"))
    parser.add_argument(
        "--product-dir",
        action="append",
        type=Path,
        default=[],
        help="Directory containing XYM/XYZ/DEM/IDX/ICM products. Can be passed multiple times.",
    )
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-dir", type=Path, default=Path("cache/orr_mcvld"))
    parser.add_argument("--output-csv", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/orr_mcvld.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/splits"))
    parser.add_argument(
        "--refined-gt",
        type=Path,
        default=None,
        help="Optional CSV with accepted center corrections in meters. Keys: sample_id or stem.",
    )
    parser.add_argument(
        "--require-refined-gt",
        action="store_true",
        help="Keep only rows that have an accepted correction in --refined-gt.",
    )
    parser.add_argument(
        "--paper-faithful",
        action="store_true",
        help="Use paper-style ORR crop geometry defaults: 400 px at 0.05 m/px.",
    )
    parser.add_argument("--target-size", type=int, default=400)
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--no-data-threshold", type=float, default=8.0)
    parser.add_argument("--min-mask-fraction", type=float, default=0.15)
    parser.add_argument("--max-products", type=int, default=0, help="0 means all rows.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--split-group-column", default="sitedrive")
    args = parser.parse_args()

    if args.paper_faithful:
        args.target_size = 400
        args.target_mpp = 0.05

    root = Path(".").resolve()
    product_dirs = args.product_dir or [args.rzs_dir]
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    refined_gt = load_refined_gt(args.refined_gt) if args.refined_gt else None
    if args.require_refined_gt and not refined_gt:
        raise ValueError("--require-refined-gt was set but no accepted refined GT rows were loaded.")
    if refined_gt:
        print(f"Refined GT rows loaded: {len(refined_gt)} keys")
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        items = list(csv.DictReader(handle))
    if args.max_products > 0:
        items = items[: args.max_products]

    rows: list[dict[str, Any]] = []
    skipped = 0
    for item in tqdm(items, desc="Build ORR MCVLD"):
        try:
            row = build_row(
                item=item,
                rzs_dir=args.rzs_dir,
                product_dirs=product_dirs,
                output_dir=args.output_dir,
                orbital=orbital,
                target_size=args.target_size,
                target_mpp=args.target_mpp,
                orbital_mpp=args.orbital_mpp,
                no_data_threshold=args.no_data_threshold,
                root=root,
                refined_gt=refined_gt,
                require_refined_gt=args.require_refined_gt,
            )
        except Exception as exc:
            print(f"SKIP {item.get('stem', '?')}: {exc}")
            row = None
        if row is None:
            skipped += 1
            continue
        if float(row["mask_fraction"]) < args.min_mask_fraction:
            skipped += 1
            continue
        rows.append(row)

    if not rows:
        raise RuntimeError("No usable samples were produced.")
    write_csv(rows, args.output_csv)
    splits = split_rows(
        rows,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        group_column=args.split_group_column,
    )
    for name, split_rows_list in splits.items():
        if split_rows_list:
            write_csv(split_rows_list, args.split_dir / f"{name}.csv")
    print(f"Rows written: {len(rows)}")
    print(f"Skipped: {skipped}")
    print(f"Dataset CSV: {args.output_csv}")
    print(f"Split dir: {args.split_dir}")


if __name__ == "__main__":
    main()
