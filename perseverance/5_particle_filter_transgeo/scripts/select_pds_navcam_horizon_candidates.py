from __future__ import annotations

import argparse
import csv
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm


PRODUCT_RE = re.compile(r"_\d{3}([A-Z0-9]{3})_", re.IGNORECASE)
RMC_RE = re.compile(r"_N(\d{3})(\d{4})[A-Z]", re.IGNORECASE)
AZ_RE = re.compile(r"<[^>]*instrument_azimuth[^>]*>\s*([^<]+)\s*</[^>]+>", re.IGNORECASE)
EL_RE = re.compile(r"<[^>]*instrument_elevation[^>]*>\s*([^<]+)\s*</[^>]+>", re.IGNORECASE)


def parse_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number


def format_number(value: Any, digits: int = 3) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def prepare_precise_positions(best_interp_path: Path) -> dict[tuple[int, int], pd.Series]:
    best = pd.read_csv(best_interp_path)
    for column in [
        "site",
        "drive",
        "pose",
        "sclk",
        "map_pixel_line",
        "map_pixel_sample",
        "northing",
        "easting",
        "longitude",
        "planetocentric_latitude",
    ]:
        if column in best.columns:
            best[column] = pd.to_numeric(best[column], errors="coerce")
    precise: dict[tuple[int, int], pd.Series] = {}
    for _, row in best[best["frame"] == "ROVER"].iterrows():
        if pd.isna(row["site"]) or pd.isna(row["drive"]):
            continue
        precise[(int(row["site"]), int(row["drive"]))] = row
    return precise


def collect_orientation_lines(input_dir: Path) -> dict[str, dict[str, list[float]]]:
    command = [
        "rg",
        "--with-filename",
        "--no-heading",
        "instrument_azimuth|instrument_elevation",
        str(input_dir),
        "-g",
        "*.xml",
    ]
    process = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        errors="ignore",
    )
    if process.returncode not in (0, 1):
        raise RuntimeError(process.stderr.strip() or "rg failed")

    values: dict[str, dict[str, list[float]]] = {}
    for line in process.stdout.splitlines():
        match = re.match(r"^(.*?\.xml):(?:\d+:)?(.*)$", line, re.IGNORECASE)
        if not match:
            continue
        path_text = match.group(1)
        content = match.group(2)
        xml_name = Path(path_text).name
        current = values.setdefault(xml_name, {"azimuths": [], "elevations": []})
        azimuth_match = AZ_RE.search(content)
        if azimuth_match:
            value = parse_float(azimuth_match.group(1))
            if value is not None:
                current["azimuths"].append(value)
        elevation_match = EL_RE.search(content)
        if elevation_match:
            value = parse_float(elevation_match.group(1))
            if value is not None:
                current["elevations"].append(value)
    return values


def write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "xml_name",
        "xml_relpath",
        "expected_img_name",
        "prefix",
        "product_type",
        "site",
        "drive",
        "matched_site",
        "matched_drive",
        "matched_pose",
        "center_map_pixel_line",
        "center_map_pixel_sample",
        "northing",
        "easting",
        "longitude",
        "planetocentric_latitude",
        "instrument_azimuth_rover",
        "instrument_elevation_rover",
        "instrument_azimuth_site",
        "instrument_elevation_site",
        "azimuth_bin",
        "position_precise",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fast-select precise Perseverance Navcam RAD XML labels whose camera "
            "orientation is likely to include terrain/horizon signal."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_precise_horizon_selection.csv"),
    )
    parser.add_argument("--prefixes", default="NLG,NLM,NLF,NLR,NLB")
    parser.add_argument("--product-type", default="RAD")
    parser.add_argument("--min-elevation-site", type=float, default=-25.0)
    parser.add_argument("--max-elevation-site", type=float, default=10.0)
    parser.add_argument("--azimuth-bin-degrees", type=float, default=30.0)
    parser.add_argument("--max-per-azimuth-bin", type=int, default=1)
    parser.add_argument("--max-items", type=int, default=0)
    args = parser.parse_args()

    root_dir = args.root_dir.resolve()
    input_dir = args.input_dir if args.input_dir.is_absolute() else root_dir / args.input_dir
    output_csv = args.output_csv if args.output_csv.is_absolute() else root_dir / args.output_csv
    best_interp = args.best_interp if args.best_interp.is_absolute() else root_dir / args.best_interp
    prefixes = {prefix.strip().upper() for prefix in args.prefixes.split(",") if prefix.strip()}
    product_type = args.product_type.upper()
    precise_positions = prepare_precise_positions(best_interp)
    orientation_by_xml = collect_orientation_lines(input_dir)

    rows: list[dict[str, Any]] = []
    count_by_azimuth_bin: dict[tuple[int, int, int], int] = {}
    stats = Counter()

    for xml_path in tqdm(sorted(input_dir.glob("*.xml")), desc="Select Navcam horizon candidates"):
        if args.max_items and stats["kept"] >= args.max_items:
            break
        stats["seen"] += 1
        name = xml_path.name
        upper_name = name.upper()
        prefix = upper_name[:3]
        if prefixes and prefix not in prefixes:
            stats["skip_prefix"] += 1
            continue
        product_match = PRODUCT_RE.search(upper_name)
        product = product_match.group(1) if product_match else ""
        if product != product_type:
            stats["skip_product"] += 1
            continue
        rmc_match = RMC_RE.search(upper_name)
        if not rmc_match:
            stats["skip_missing_site_drive"] += 1
            continue
        site = int(rmc_match.group(1))
        drive = int(rmc_match.group(2))
        matched = precise_positions.get((site, drive))
        if matched is None:
            stats["skip_not_precise"] += 1
            continue

        orientation = orientation_by_xml.get(name)
        if orientation is None:
            stats["skip_missing_orientation"] += 1
            continue
        azimuths = orientation["azimuths"]
        elevations = orientation["elevations"]
        if not azimuths or not elevations:
            stats["skip_missing_orientation"] += 1
            continue

        azimuth_rover = azimuths[0]
        elevation_rover = elevations[0]
        azimuth_site = azimuths[-1]
        elevation_site = elevations[-1]
        if elevation_site < args.min_elevation_site or elevation_site > args.max_elevation_site:
            stats["skip_elevation"] += 1
            continue

        azimuth_bin = int((azimuth_site % 360.0) // args.azimuth_bin_degrees)
        azimuth_key = (site, drive, azimuth_bin)
        if args.max_per_azimuth_bin > 0:
            previous = count_by_azimuth_bin.get(azimuth_key, 0)
            if previous >= args.max_per_azimuth_bin:
                stats["skip_azimuth_bin"] += 1
                continue
            count_by_azimuth_bin[azimuth_key] = previous + 1

        rows.append(
            {
                "xml_name": name,
                "xml_relpath": xml_path.relative_to(root_dir).as_posix()
                if xml_path.is_relative_to(root_dir)
                else xml_path.as_posix(),
                "expected_img_name": xml_path.with_suffix(".IMG").name,
                "prefix": prefix,
                "product_type": product,
                "site": site,
                "drive": drive,
                "matched_site": format_number(matched.get("site"), 0),
                "matched_drive": format_number(matched.get("drive"), 0),
                "matched_pose": format_number(matched.get("pose"), 0),
                "center_map_pixel_line": format_number(matched.get("map_pixel_line")),
                "center_map_pixel_sample": format_number(matched.get("map_pixel_sample")),
                "northing": format_number(matched.get("northing")),
                "easting": format_number(matched.get("easting")),
                "longitude": format_number(matched.get("longitude"), 9),
                "planetocentric_latitude": format_number(matched.get("planetocentric_latitude"), 9),
                "instrument_azimuth_rover": format_number(azimuth_rover),
                "instrument_elevation_rover": format_number(elevation_rover),
                "instrument_azimuth_site": format_number(azimuth_site),
                "instrument_elevation_site": format_number(elevation_site),
                "azimuth_bin": azimuth_bin,
                "position_precise": "1",
            }
        )
        stats["kept"] += 1

    write_csv(rows, output_csv)
    print(f"Output CSV: {output_csv}")
    for key in [
        "seen",
        "kept",
        "skip_prefix",
        "skip_product",
        "skip_missing_site_drive",
        "skip_not_precise",
        "skip_missing_orientation",
        "skip_elevation",
        "skip_azimuth_bin",
        "errors",
    ]:
        print(f"{key}: {stats[key]}")


if __name__ == "__main__":
    main()
