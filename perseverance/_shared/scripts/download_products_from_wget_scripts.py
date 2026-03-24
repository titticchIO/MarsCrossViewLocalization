from __future__ import annotations

import argparse
import csv
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


WGET_LINE_RE = re.compile(
    r"-O\s+\./(?P<directory>[^/]+)/(?P<name>[^\s]+)\s+(?P<url>https?://\S+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DownloadItem:
    script: Path
    name: str
    url: str
    product: str


def parse_products(value: str) -> list[str]:
    return [item.strip().upper() for item in value.split(",") if item.strip()]


def infer_product(name: str) -> str | None:
    stem = Path(name).stem.upper()
    for product in ("RAD", "FDR", "XYZ", "MXY", "XYM", "RAS"):
        if product in stem:
            return product
    return None


def wanted_keys_from_csv(csv_path: Path) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rad_stem = row.get("rad_stem") or row.get("xml_name") or row.get("image_name")
            if not rad_stem:
                continue
            stem = Path(rad_stem).stem.upper()
            parts = stem.split("_")
            if len(parts) < 3:
                continue
            keys.add((parts[0], parts[1], parts[2]))
    return keys


def wanted_product_stems_from_csv(csv_path: Path, products: list[str]) -> set[str]:
    stems: set[str] = set()
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rad_stem = row.get("rad_stem") or row.get("xml_name") or row.get("image_name")
            if not rad_stem:
                continue
            stem = Path(rad_stem).stem.upper()
            for product in products:
                if product == "RAS":
                    continue
                stems.add(stem.replace("RAD", product, 1))
    return stems


def collect_items(
    script_dir: Path,
    keys: set[tuple[str, str, str]],
    products: list[str],
    exact_stems: set[str] | None = None,
) -> list[DownloadItem]:
    items: dict[tuple[str, str], DownloadItem] = {}
    scripts = sorted(script_dir.glob("*.sh"))
    for script in scripts:
        with script.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = WGET_LINE_RE.search(line)
                if not match:
                    continue
                name = match.group("name")
                name_upper = name.upper()
                parts = Path(name_upper).stem.split("_")
                if len(parts) < 3:
                    continue
                key = (parts[0], parts[1], parts[2])
                if key not in keys:
                    continue
                product = infer_product(name)
                if product not in products:
                    continue
                if exact_stems is not None and product != "RAS" and Path(name_upper).stem not in exact_stems:
                    continue
                # Keep left-camera products exact when they exist. For RAS there may be
                # multiple variants, so keep all unique product filenames.
                item_key = (product, name_upper)
                items[item_key] = DownloadItem(
                    script=script,
                    name=name,
                    url=match.group("url"),
                    product=product,
                )
    return sorted(items.values(), key=lambda item: (item.product, item.name))


def download_url(url: str, output_path: Path, timeout: int, retries: int) -> tuple[bool, str]:
    if output_path.exists() and output_path.stat().st_size > 0:
        return True, "exists"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "MarsCrossViewLocalization/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with output_path.open("wb") as handle:
                    handle.write(response.read())
            return True, "downloaded"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
            if output_path.exists() and output_path.stat().st_size == 0:
                output_path.unlink()
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return False, last_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Download selected PDS products from ATLAS wget scripts.")
    parser.add_argument("--source-csv", type=Path, required=True, help="CSV containing rad_stem/xml_name/image_name rows.")
    parser.add_argument("--script-dir", type=Path, default=Path("mosaic_scripts"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--products", default="XYZ", help="Comma-separated products to download, e.g. XYZ,MXY,RAS.")
    parser.add_argument(
        "--match-mode",
        choices=["exact", "key"],
        default="exact",
        help="exact downloads only RAD->PRODUCT stems from the CSV; key also accepts alternate variants.",
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    products = parse_products(args.products)
    keys = wanted_keys_from_csv(args.source_csv)
    exact_stems = wanted_product_stems_from_csv(args.source_csv, products) if args.match_mode == "exact" else None
    items = collect_items(args.script_dir, keys, products, exact_stems=exact_stems)

    print(f"Source keys: {len(keys)}")
    print(f"Products: {', '.join(products)}")
    print(f"Match mode: {args.match_mode}")
    print(f"Matched downloads: {len(items)}")

    successes = 0
    failures = 0
    for item in items:
        output_path = args.output_dir / item.name
        if args.dry_run:
            print(f"{item.product:>3}  {item.name}  <-  {item.url}")
            continue
        ok, status = download_url(item.url, output_path, args.timeout, args.retries)
        if ok:
            successes += 1
            print(f"OK   {item.product:>3}  {item.name} ({status})")
        else:
            failures += 1
            print(f"FAIL {item.product:>3}  {item.name}: {status}")

    print(f"Downloaded/available: {successes}")
    print(f"Failed: {failures}")
    print(f"Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
