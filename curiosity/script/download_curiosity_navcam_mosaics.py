import argparse
import csv
import re
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlretrieve

from tqdm import tqdm


BASE_URL = "https://planetarydata.jpl.nasa.gov/img/data/msl/msl_navcam_mosaic/DATA/"
INVENTORY_URL = urljoin(BASE_URL, "collection_data_inventory.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download Curiosity MSL Navcam mosaic products from the PDS archive."
    )
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument(
        "--inventory",
        default="curiosity/mapping/curiosity_navcam_mosaic_collection_data_inventory.csv",
        help="Local PDS collection_data_inventory.csv. It is downloaded if missing.",
    )
    parser.add_argument(
        "--output-dir",
        default="downloads/pds_curiosity_navcam_mosaic/xilt_cyl",
        help="Directory where product files are stored.",
    )
    parser.add_argument(
        "--manifest",
        default="curiosity/mapping/curiosity_navcam_mosaic_xilt_cyl_manifest.csv",
        help="CSV manifest of downloaded products.",
    )
    parser.add_argument("--sol-min", type=int, default=None)
    parser.add_argument("--sol-max", type=int, default=None)
    parser.add_argument(
        "--sol-list",
        default=None,
        help="Optional text/CSV file containing sols to keep. First integer on each line is used.",
    )
    parser.add_argument(
        "--product-code",
        default="XILT",
        help="Product code to keep, e.g. XILT, XMCE, XMCR, XRNM. Use ALL to keep all.",
    )
    parser.add_argument(
        "--projection",
        default="CYL",
        help="Projection code to keep, usually CYL for cylindrical mosaics. Use ALL to keep all.",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=["IMG", "LBL", "LIS", "xml"],
        help="Product extensions to download.",
    )
    parser.add_argument(
        "--max-products",
        type=int,
        default=50,
        help="Maximum number of unique products to download. Use 0 for all matching products.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def ensure_inventory(path: Path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading inventory: {INVENTORY_URL}")
    urlretrieve(INVENTORY_URL, path)


def read_sol_filter(path: Path | None):
    if path is None:
        return None
    sols = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.search(r"\d+", line)
        if match:
            sols.add(int(match.group(0)))
    return sols


def product_sol(product_id: str):
    match = re.search(r"J(\d{4})", product_id.upper())
    if not match:
        return None
    return int(match.group(1))


def inventory_products(path: Path):
    products = set()
    for row in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":data:" not in row:
            continue
        product = row.split(":data:", 1)[1].split("::", 1)[0]
        if product.lower().endswith(".lis"):
            product = product[:-4]
        products.add(product.upper())
    return sorted(products)


def keep_product(product_id: str, args, sol_filter):
    sol = product_sol(product_id)
    if sol is None:
        return False
    if args.sol_min is not None and sol < args.sol_min:
        return False
    if args.sol_max is not None and sol > args.sol_max:
        return False
    if sol_filter is not None and sol not in sol_filter:
        return False
    if args.product_code.upper() != "ALL" and args.product_code.upper() not in product_id:
        return False
    if args.projection.upper() != "ALL" and args.projection.upper() not in product_id:
        return False
    return True


def download_file(url: str, path: Path, overwrite: bool):
    if path.exists() and not overwrite:
        return "skipped"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    urlretrieve(url, tmp_path)
    tmp_path.replace(path)
    return "downloaded"


def product_file_stems(product_id: str):
    stems = [product_id]
    if product_id.endswith("M"):
        stems.append(product_id + "1")
    return stems


def main():
    args = parse_args()
    inventory_path = Path(args.inventory)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest)

    ensure_inventory(inventory_path)
    sol_filter = read_sol_filter(Path(args.sol_list) if args.sol_list else None)

    products = [
        product
        for product in inventory_products(inventory_path)
        if keep_product(product, args, sol_filter)
    ]
    if args.max_products and args.max_products > 0:
        products = products[: args.max_products]

    print(f"Matching products: {len(products)}")
    print(f"Output dir: {output_dir}")

    rows = []
    downloaded = 0
    skipped = 0
    missing = 0

    for product in tqdm(products, desc="Curiosity mosaics"):
        sol = product_sol(product)
        sol_dir = f"SOL{sol:05d}"
        product_dir = output_dir / sol_dir
        base_url = urljoin(args.base_url, f"{sol_dir}/")

        row = {
            "product_id": product,
            "sol": sol,
            "remote_dir": base_url,
        }

        for ext in args.extensions:
            ext_name = ext if ext == "xml" else ext.upper()
            last_error = ""
            for stem in product_file_stems(product):
                filename = f"{stem}.{ext_name}"
                url = urljoin(base_url, filename)
                local_path = product_dir / filename
                try:
                    status = download_file(url, local_path, args.overwrite)
                    if status == "downloaded":
                        downloaded += 1
                    else:
                        skipped += 1
                    row[f"{ext.lower()}_relpath"] = str(local_path).replace("\\", "/")
                    row[f"{ext.lower()}_url"] = url
                    row[f"{ext.lower()}_product_file"] = stem
                    break
                except Exception as exc:  # noqa: BLE001
                    last_error = str(exc)
            else:
                missing += 1
                row[f"{ext.lower()}_relpath"] = ""
                row[f"{ext.lower()}_url"] = urljoin(base_url, f"{product}.{ext_name}")
                row[f"{ext.lower()}_error"] = last_error

        rows.append(row)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Downloaded files: {downloaded}")
    print(f"Skipped existing files: {skipped}")
    print(f"Failed/missing files: {missing}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
