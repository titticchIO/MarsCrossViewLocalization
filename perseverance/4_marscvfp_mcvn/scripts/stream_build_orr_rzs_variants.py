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
import shutil
import sys
from pathlib import Path
from typing import Any


from build_orr_mcvld_dataset import build_row, split_rows, write_csv
from download_orr_rzs_base import (
    ProductPair,
    collect_rzs_pairs,
    download_url,
    free_gb,
    parse_best_interp,
    write_manifest,
)
from MarsCVFP.pds import PdsRgbRaster


def pair_to_item(pair: ProductPair) -> dict[str, str]:
    return {
        "stem": pair.stem,
        "prefix": pair.prefix,
        "sol": pair.sol,
        "site": str(pair.site),
        "drive": str(pair.drive),
        "sitedrive": pair.sitedrive,
        "side": pair.side,
        "scale": pair.scale,
        "map_pixel_line": f"{pair.map_line:.3f}",
        "map_pixel_sample": f"{pair.map_sample:.3f}",
        "img_url": pair.img_url,
        "xml_url": pair.xml_url,
    }


def read_existing_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = list(rows[0].keys())
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def append_log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fieldnames = [
        "stem",
        "sitedrive",
        "status",
        "downloaded_mb",
        "mask_fraction",
        "message",
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_logged_stems(path: Path, statuses: set[str] | None = None) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if statuses is None:
        return {row["stem"] for row in rows if row.get("stem")}
    return {row["stem"] for row in rows if row.get("stem") and row.get("status") in statuses}


def product_preference(pair: ProductPair) -> tuple[int, int, int, str, str]:
    scale = pair.scale.upper()
    prefix = pair.prefix.upper()
    return (
        0 if "45M01CM" in scale else 1,
        0 if prefix == "N_LRGB" else 1,
        0 if pair.side == "L" else 1,
        pair.sol,
        pair.scale,
    )


def filter_pairs(
    pairs: list[ProductPair],
    scale_contains: str,
    prefix_contains: str,
) -> list[ProductPair]:
    out = pairs
    if scale_contains:
        out = [pair for pair in out if scale_contains.upper() in pair.scale.upper()]
    if prefix_contains:
        out = [pair for pair in out if prefix_contains.upper() in pair.prefix.upper()]
    return sorted(out, key=lambda pair: (pair.site, pair.drive, product_preference(pair)))


def download_pair(pair: ProductPair, raw_dir: Path, timeout: int, retries: int) -> tuple[bool, str, int]:
    total_size = 0
    messages: list[str] = []
    for suffix, url in ((".IMG", pair.img_url), (".xml", pair.xml_url)):
        target = raw_dir / f"{pair.stem}{suffix}"
        ok, status, size = download_url(url, target, timeout=timeout, retries=retries)
        total_size += size if ok and status == "downloaded" else 0
        messages.append(f"{suffix}:{status}")
        if not ok:
            return False, ";".join(messages), total_size
    return True, ";".join(messages), total_size


def cleanup_raw(pair: ProductPair, raw_dir: Path) -> None:
    for suffix in (".IMG", ".xml", ".IMG.part", ".xml.part"):
        path = raw_dir / f"{pair.stem}{suffix}"
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def write_splits_if_possible(output_csv: Path, split_dir: Path, seed: int, train_ratio: float, val_ratio: float) -> None:
    rows = read_existing_rows(output_csv)
    if not rows:
        return
    splits = split_rows(rows, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, group_column="sitedrive")
    for name, split_rows_list in splits.items():
        if split_rows_list:
            write_csv(split_rows_list, split_dir / f"{name}.csv")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream ORR RZS variants: download batch, build small training cache, delete raw files, resume safely."
    )
    parser.add_argument("--orto-script", type=Path, default=Path("orto.sh"))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--raw-dir", type=Path, default=Path(r"D:\mars_orr_rzs_stream_raw"))
    parser.add_argument("--cache-dir", type=Path, default=Path(r"D:\mars_orr_mcvld_all_variants_cache"))
    parser.add_argument("--output-csv", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/orr_mcvld_all_variants.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/splits"))
    parser.add_argument("--manifest", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_download_manifests/orr_rzs_all_variants_stream_manifest.csv"))
    parser.add_argument("--log-csv", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/stream_log.csv"))
    parser.add_argument("--product-dir", action="append", type=Path, default=[])
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-products", type=int, default=0, help="0 means all available variants after filtering.")
    parser.add_argument("--max-new-gb", type=float, default=0.0, help="0 means no session cap; counts newly downloaded raw bytes.")
    parser.add_argument("--min-free-gb", type=float, default=50.0)
    parser.add_argument("--scale-contains", default="", help="Optional filter, e.g. 45M01CM.")
    parser.add_argument("--prefix-contains", default="", help="Optional filter, e.g. N_LRGB.")
    parser.add_argument("--target-size", type=int, default=400)
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--no-data-threshold", type=float, default=8.0)
    parser.add_argument("--min-mask-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    root = Path(".").resolve()
    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    poses = parse_best_interp(args.best_interp)
    pairs = collect_rzs_pairs(args.orto_script, poses, width=orbital.width, height=orbital.height)
    pairs = filter_pairs(pairs, scale_contains=args.scale_contains, prefix_contains=args.prefix_contains)
    if args.max_products > 0:
        pairs = pairs[: args.max_products]
    write_manifest(pairs, args.manifest)

    existing_rows = read_existing_rows(args.output_csv)
    processed = {row["stem"] for row in existing_rows}
    processed |= read_logged_stems(args.log_csv, statuses={"low_mask", "build_skipped"})
    pending = [pair for pair in pairs if pair.stem not in processed]

    estimated_raw_gb = len(pairs) * 459.0 / 1024.0
    print(f"Candidate variants: {len(pairs)}")
    print(f"Already cached rows: {len(existing_rows)}")
    print(f"Pending variants: {len(pending)}")
    print(f"Manifest: {args.manifest}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Cache dir: {args.cache_dir}")
    print(f"Raw dir: {args.raw_dir}")
    print(f"Free raw-dir space: {free_gb(args.raw_dir):.2f} GB")
    print(f"Approx raw size if kept all at once: {estimated_raw_gb:.1f} GB")
    if args.dry_run:
        for pair in pending[:20]:
            print(f"{pair.stem} site_drive={pair.sitedrive} scale={pair.scale} prefix={pair.prefix}")
        if len(pending) > 20:
            print(f"... {len(pending) - 20} more")
        return

    session_new_bytes = 0
    product_dirs = args.product_dir or [args.raw_dir]
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start : start + args.batch_size]
        if not batch:
            break
        if free_gb(args.raw_dir) < args.min_free_gb:
            print(f"STOP: free space below reserve {args.min_free_gb:.2f} GB")
            break
        built_rows: list[dict[str, Any]] = []
        print(f"Batch {start // args.batch_size + 1}: {len(batch)} variants")
        for pair in batch:
            if args.max_new_gb > 0 and session_new_bytes >= int(args.max_new_gb * 1024**3):
                print(f"STOP: reached session download cap {args.max_new_gb:.2f} GB")
                break
            ok, message, new_size = download_pair(pair, args.raw_dir, timeout=args.timeout, retries=args.retries)
            session_new_bytes += new_size
            if not ok:
                append_log(
                    args.log_csv,
                    {
                        "stem": pair.stem,
                        "sitedrive": pair.sitedrive,
                        "status": "download_failed",
                        "downloaded_mb": f"{new_size / 1024 / 1024:.2f}",
                        "message": message,
                    },
                )
                cleanup_raw(pair, args.raw_dir)
                continue
            row = None
            try:
                row = build_row(
                    item=pair_to_item(pair),
                    rzs_dir=args.raw_dir,
                    product_dirs=product_dirs,
                    output_dir=args.cache_dir,
                    orbital=orbital,
                    target_size=args.target_size,
                    target_mpp=args.target_mpp,
                    orbital_mpp=args.orbital_mpp,
                    no_data_threshold=args.no_data_threshold,
                    root=root,
                )
            except Exception as exc:
                message = f"{message};build_error:{exc}"
            if row is None:
                status = "build_skipped"
                mask_fraction = ""
            elif float(row["mask_fraction"]) < args.min_mask_fraction:
                status = "low_mask"
                mask_fraction = row["mask_fraction"]
            else:
                status = "cached"
                mask_fraction = row["mask_fraction"]
                built_rows.append(row)
            append_log(
                args.log_csv,
                {
                    "stem": pair.stem,
                    "sitedrive": pair.sitedrive,
                    "status": status,
                    "downloaded_mb": f"{new_size / 1024 / 1024:.2f}",
                    "mask_fraction": mask_fraction,
                    "message": message,
                },
            )
            if not args.keep_raw:
                cleanup_raw(pair, args.raw_dir)
        append_rows(args.output_csv, built_rows)
        write_splits_if_possible(args.output_csv, args.split_dir, args.seed, args.train_ratio, args.val_ratio)
        print(
            f"Cached rows this batch: {len(built_rows)} | "
            f"session raw downloaded: {session_new_bytes / 1024**3:.2f} GB | "
            f"free={free_gb(args.raw_dir):.2f} GB"
        )
        if args.max_new_gb > 0 and session_new_bytes >= int(args.max_new_gb * 1024**3):
            break

    final_rows = read_existing_rows(args.output_csv)
    print(f"Done. Total cached rows: {len(final_rows)}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Split dir: {args.split_dir}")
    print(f"Log: {args.log_csv}")


if __name__ == "__main__":
    main()
