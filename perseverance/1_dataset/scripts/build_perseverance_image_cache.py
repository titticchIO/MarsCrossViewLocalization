from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image
from tqdm import tqdm


Image.MAX_IMAGE_PIXELS = None


def cached_image_path(original_relpath: str, output_dir: Path, size: int) -> Path:
    original_path = Path(original_relpath)
    digest = hashlib.sha1(original_relpath.encode("utf-8")).hexdigest()[:12]
    cache_name = f"{original_path.stem}_{digest}.png"
    return output_dir / f"{size}x{size}" / original_path.parent.name / cache_name


def read_image_relpaths(csv_paths: list[Path]) -> list[str]:
    relpaths: set[str] = set()
    required_columns = {"image_relpath", "crop_relpath"}
    optional_image_columns = ["hard_negative_crop_relpath"]

    for csv_path in csv_paths:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV vuoto o senza header: {csv_path}")

            missing_columns = required_columns - set(reader.fieldnames)
            if missing_columns:
                raise ValueError(
                    f"CSV {csv_path} non contiene le colonne richieste: "
                    f"{sorted(missing_columns)}"
                )

            for row in reader:
                relpaths.add(row["image_relpath"])
                relpaths.add(row["crop_relpath"])
                for column in optional_image_columns:
                    if column in row and row[column]:
                        relpaths.add(row[column])

    return sorted(relpaths)


def build_cache(
    relpaths: list[str],
    root_dir: Path,
    output_dir: Path,
    size: int,
    overwrite: bool,
) -> tuple[int, int]:
    created = 0
    skipped = 0

    for relpath in tqdm(relpaths, desc="Build image cache"):
        source_path = root_dir / relpath
        cache_path = cached_image_path(relpath, output_dir, size)

        if cache_path.exists() and not overwrite:
            skipped += 1
            continue

        if not source_path.exists():
            raise FileNotFoundError(f"Immagine non trovata: {source_path}")

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source_path) as image:
            resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            resized.save(cache_path, format="PNG")

        created += 1

    return created, skipped


def write_manifest(
    relpaths: list[str],
    output_dir: Path,
    size: int,
    manifest_path: Path,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["original_relpath", "cache_relpath", "size"],
        )
        writer.writeheader()
        for relpath in relpaths:
            cache_path = cached_image_path(relpath, output_dir, size)
            writer.writerow(
                {
                    "original_relpath": relpath,
                    "cache_relpath": cache_path.as_posix(),
                    "size": size,
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute 224x224 PNG cache images for Perseverance cross-view CSVs."
    )
    parser.add_argument(
        "--csv",
        action="append",
        type=Path,
        required=True,
        help="Input CSV. Can be passed multiple times.",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("."),
        help="Project root used to resolve image_relpath and crop_relpath.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("cache/perseverance_images"),
        help="Directory where resized cache images are saved.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        help="Square output image size.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("cache/perseverance_images_manifest.csv"),
        help="CSV mapping original paths to cache paths.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild images even if the cache file already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_paths = [path.resolve() for path in args.csv]
    root_dir = args.root_dir.resolve()
    output_dir = args.output_dir.resolve()

    relpaths = read_image_relpaths(csv_paths)
    print(f"CSV letti: {len(csv_paths)}")
    print(f"Immagini uniche da cacheare: {len(relpaths)}")
    print(f"Output cache: {output_dir}")

    created, skipped = build_cache(
        relpaths=relpaths,
        root_dir=root_dir,
        output_dir=output_dir,
        size=args.size,
        overwrite=args.overwrite,
    )
    write_manifest(
        relpaths=relpaths,
        output_dir=output_dir,
        size=args.size,
        manifest_path=args.manifest,
    )

    print(f"Create: {created}")
    print(f"Saltate gia' presenti: {skipped}")
    print(f"Manifest: {args.manifest}")


if __name__ == "__main__":
    main()
