from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PHASE4_DIR = REPO_ROOT / "perseverance" / "4_marscvfp_mcvn"
for _p in (PHASE4_DIR / "src", PHASE4_DIR / "scripts", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_orr_mcvld_dataset import build_row, make_sample_id, split_rows, write_csv  # noqa: E402
from MarsCVFP.pds import PdsRgbRaster  # noqa: E402


# Matches a wget line:  -O ./<dir>/<stem>.<ext>  <url>   (case-insensitive .IMG/.xml)
WGET_RE = re.compile(
    r"-O\s+\.?/?[^\s]*/(?P<name>[^/\s]+?)\.(?P<ext>IMG|img|xml)\s+(?P<url>https?://\S+)",
    re.IGNORECASE,
)


def parse_wget_rzs(script_path: Path) -> dict[str, dict[str, str]]:
    """Return {stem: {"img": url, "xml": url}} for RZS products only."""
    pairs: dict[str, dict[str, str]] = {}
    for match in WGET_RE.finditer(script_path.read_text(encoding="utf-8", errors="ignore")):
        stem = match.group("name")
        if "RZS" not in stem.upper():
            continue
        ext = "img" if match.group("ext").lower() == "img" else "xml"
        pairs.setdefault(stem, {})[ext] = match.group("url")
    return {stem: urls for stem, urls in pairs.items() if "img" in urls and "xml" in urls}


def load_pose_index(survey_csv: Path, localized_csv: Path) -> tuple[dict[str, dict[str, str]], dict[tuple[int, int], tuple[float, float]]]:
    with survey_csv.open(newline="", encoding="utf-8") as handle:
        survey = {row["stem"]: row for row in csv.DictReader(handle)}
    loc: dict[tuple[int, int], tuple[float, float]] = {}
    with localized_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                key = (int(row["site"]), int(row["drive"]))
            except (ValueError, KeyError):
                continue
            if row.get("map_pixel_sample") in ("", "-1", None):
                continue
            try:
                loc[key] = (float(row["map_pixel_sample"]), float(row["map_pixel_line"]))
            except ValueError:
                continue
    return survey, loc


def make_item(stem: str, survey: dict[str, dict[str, str]], loc: dict[tuple[int, int], tuple[float, float]]) -> dict[str, str] | None:
    row = survey.get(stem)
    if row is None:
        return None
    try:
        site, drive = int(row["site"]), int(row["drive"])
    except (ValueError, KeyError):
        return None
    if (site, drive) not in loc:
        return None
    sample, line = loc[(site, drive)]
    return {
        "stem": stem,
        "site": str(site),
        "drive": str(drive),
        "sitedrive": row.get("sitedrive") or f"{site:03d}{drive:04d}",
        "map_pixel_sample": f"{sample:.3f}",
        "map_pixel_line": f"{line:.3f}",
    }


def download(url: str, target: Path, timeout: int, retries: int) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "curiosity-orr-stream/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            return target.exists() and target.stat().st_size > 0
        except Exception:
            target.unlink(missing_ok=True)
    return False


def free_gb(path: Path) -> float:
    probe = path.resolve()
    while not probe.exists():
        if probe.parent == probe:
            probe = Path.cwd()
            break
        probe = probe.parent
    return shutil.disk_usage(probe).free / (1024 ** 3)


def load_done(output_csv: Path) -> tuple[list[dict[str, Any]], set[str]]:
    if not output_csv.exists():
        return [], set()
    with output_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows, {row["sample_id"] for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream-build a separate Curiosity ORR/RZS cross-view dataset: download batch, cut crops, delete raw, resume."
    )
    parser.add_argument("--wget-script", type=Path, default=Path("pdsimg-atlas-wget_2026-06-11T13_45_49_004.sh"))
    parser.add_argument("--survey-csv", type=Path, default=Path("curiosity/mapping/curiosity_orr_localizable_summary.csv"))
    parser.add_argument("--localized-csv", type=Path, default=Path("curiosity/localized_interp.csv"))
    parser.add_argument("--orbital-img", type=Path, default=Path("curiosity/msl_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("curiosity/msl_orbital_map.xml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("cache/curiosity_orr_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("cache/curiosity_orr_mcvld"))
    parser.add_argument("--output-csv", type=Path, default=Path("curiosity/mapping/curiosity_orr_mcvld/curiosity_orr_mcvld.csv"))
    parser.add_argument("--split-dir", type=Path, default=Path("curiosity/mapping/curiosity_orr_mcvld/splits"))
    parser.add_argument("--target-size", type=int, default=400)
    parser.add_argument("--target-mpp", type=float, default=0.05)
    parser.add_argument("--orbital-mpp", type=float, default=0.25)
    parser.add_argument("--no-data-threshold", type=float, default=8.0)
    parser.add_argument("--min-mask-fraction", type=float, default=0.15)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--max-products", type=int, default=0, help="0 = all RZS products.")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    survey, loc = load_pose_index(args.survey_csv, args.localized_csv)
    rzs = parse_wget_rzs(args.wget_script)
    items: dict[str, dict[str, str]] = {}
    for stem in rzs:
        item = make_item(stem, survey, loc)
        if item is not None:
            items[stem] = item
    stems = sorted(items)
    if args.max_products > 0:
        stems = stems[: args.max_products]
    print(f"RZS in wget: {len(rzs)} | with valid pose: {len(items)} | building: {len(stems)}")

    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    rows, done = load_done(args.output_csv)
    if done:
        print(f"Resuming: {len(done)} samples already built.")

    pending = [s for s in stems if make_sample_id(items[s]) not in done]
    for start in range(0, len(pending), args.batch_size):
        if free_gb(args.output_dir) < args.min_free_gb:
            print(f"Stopping: free space below {args.min_free_gb} GB.")
            break
        batch = pending[start : start + args.batch_size]
        downloaded: list[str] = []
        for stem in batch:
            img_ok = download(rzs[stem]["img"], args.raw_dir / f"{stem}.IMG", args.timeout, args.retries)
            xml_ok = download(rzs[stem]["xml"], args.raw_dir / f"{stem}.xml", args.timeout, args.retries)
            if img_ok and xml_ok:
                downloaded.append(stem)
        for stem in downloaded:
            try:
                row = build_row(
                    item=items[stem],
                    rzs_dir=args.raw_dir,
                    product_dirs=[],
                    output_dir=args.output_dir,
                    orbital=orbital,
                    target_size=args.target_size,
                    target_mpp=args.target_mpp,
                    orbital_mpp=args.orbital_mpp,
                    no_data_threshold=args.no_data_threshold,
                    root=ROOT,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"  build failed for {stem}: {exc!r}")
                row = None
            if row is not None and float(row["mask_fraction"]) >= args.min_mask_fraction:
                rows.append(row)
        # delete raw files for the whole batch to keep disk usage bounded
        for stem in batch:
            (args.raw_dir / f"{stem}.IMG").unlink(missing_ok=True)
            (args.raw_dir / f"{stem}.xml").unlink(missing_ok=True)
        if rows:
            write_csv(rows, args.output_csv)
        print(f"  batch {start // args.batch_size + 1}: built {len(downloaded)} | total rows {len(rows)} | free {free_gb(args.output_dir):.1f} GB")

    if not rows:
        print("No rows built.")
        return
    write_csv(rows, args.output_csv)
    splits = split_rows(rows, args.seed, args.train_ratio, args.val_ratio, group_column="sitedrive")
    for name, split_rows_list in splits.items():
        if split_rows_list:
            write_csv(split_rows_list, args.split_dir / f"{name}.csv")
    print(f"Done. {len(rows)} samples -> {args.output_csv}")
    print(f"Splits: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main()
