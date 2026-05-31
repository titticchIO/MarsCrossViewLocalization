from __future__ import annotations

import argparse
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


MXY_OUTPUT_RE = re.compile(
    r"-O\s+\./(?P<directory>[^/]+)/(?P<name>[^\s]+MXY[^\s]+\.(?:IMG|xml))\s+(?P<url>\S+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProductUrl:
    name: str
    url: str


@dataclass
class GeometryCandidate:
    stem: str
    rad_img_name: str
    products: dict[str, list[ProductUrl]]


def replace_product(value: str, product: str) -> str:
    return re.sub(r"MXY", product.upper(), value, count=1, flags=re.IGNORECASE)


def parse_mxy_script(script_path: Path) -> dict[str, list[ProductUrl]]:
    products_by_stem: dict[str, list[ProductUrl]] = {}
    for line in script_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = MXY_OUTPUT_RE.search(line)
        if not match:
            continue
        name = match.group("name")
        stem = Path(name).stem
        products_by_stem.setdefault(stem, []).append(ProductUrl(name=name, url=match.group("url")))
    return products_by_stem


def build_candidates(
    mxy_products: dict[str, list[ProductUrl]],
    rad_dir: Path,
    products: list[str],
) -> list[GeometryCandidate]:
    candidates: list[GeometryCandidate] = []
    for mxy_stem, urls in mxy_products.items():
        rad_img_name = replace_product(mxy_stem, "RAD") + ".IMG"
        if not (rad_dir / rad_img_name).exists():
            continue
        product_urls: dict[str, list[ProductUrl]] = {}
        for product in products:
            product_urls[product] = [
                ProductUrl(name=replace_product(item.name, product), url=replace_product(item.url, product))
                for item in urls
            ]
        candidates.append(GeometryCandidate(stem=mxy_stem, rad_img_name=rad_img_name, products=product_urls))
    return candidates


def download_url(url: str, output_path: Path, timeout: int, retries: int) -> tuple[bool, str]:
    if output_path.exists() and output_path.stat().st_size > 0:
        return True, "exists"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "MarsCrossViewLocalization/orthophoto-test"})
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
    parser = argparse.ArgumentParser(
        description=(
            "Download a small coherent sample of Perseverance Navcam geometry products "
            "(MXY plus XYZ/XYM) whose RAD counterparts are already present locally."
        )
    )
    parser.add_argument("--mxy-script", type=Path, default=Path("pdsimg-atlas-wget_2026-05-13T06_21_44_730_needed_mxy.sh"))
    parser.add_argument("--rad-dir", type=Path, default=Path("pdsimg-atlas-wget_2026-05-11T22_39_09_312"))
    parser.add_argument("--output-dir", type=Path, default=Path("pdsimg-atlas-wget_2026-05-13T06_21_44_730_geometry_sample"))
    parser.add_argument("--products", default="MXY,XYZ", help="Comma-separated geometry products to try, e.g. MXY,XYZ or MXY,XYM.")
    parser.add_argument("--max-items", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    products = [item.strip().upper() for item in args.products.split(",") if item.strip()]
    if "MXY" not in products:
        products.insert(0, "MXY")

    mxy_products = parse_mxy_script(args.mxy_script)
    candidates = build_candidates(mxy_products, args.rad_dir, products)
    selected = candidates[: args.max_items if args.max_items > 0 else None]

    print(f"MXY stems in script: {len(mxy_products)}")
    print(f"Candidates with local RAD: {len(candidates)}")
    print(f"Selected candidates: {len(selected)}")

    successes = 0
    failures = 0
    for candidate in selected:
        print(f"\n{candidate.stem}  RAD={candidate.rad_img_name}")
        for product in products:
            for item in candidate.products[product]:
                output_path = args.output_dir / item.name
                if args.dry_run:
                    print(f"  {product}: {item.name} <- {item.url}")
                    continue
                ok, status = download_url(item.url, output_path, args.timeout, args.retries)
                if ok:
                    successes += 1
                    print(f"  OK   {item.name} ({status})")
                else:
                    failures += 1
                    print(f"  FAIL {item.name}: {status}")

    print(f"\nDownloaded/available: {successes}")
    print(f"Failed: {failures}")
    print(f"Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()
