from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from build_pds_navcam_rad_dataset import (
    format_number,
    match_position,
    parse_float,
    parse_navcam_xml,
    prepare_best_interp,
    relative_to_root,
)


def parse_wget_lines(script_path: Path) -> dict[str, str]:
    lines_by_xml: dict[str, str] = {}
    if not script_path.exists():
        return lines_by_xml
    with script_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            match = re.search(r"/([^/\s]+\.xml)(?:::|$|\s)", line, re.IGNORECASE)
            if not match:
                continue
            lines_by_xml[match.group(1)] = line.rstrip("\n")
    return lines_by_xml


def xml_wget_to_img_wget(line: str) -> str:
    line = re.sub(r"\.xml(?=::|\s|$)", ".IMG", line, flags=re.IGNORECASE)
    line = re.sub(r"\.xml(?=/|$)", ".IMG", line, flags=re.IGNORECASE)
    return line


def write_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "xml_name",
        "xml_relpath",
        "expected_img_name",
        "prefix",
        "product_type",
        "instrument_name",
        "frame_id",
        "frame_type_name",
        "width",
        "height",
        "bands",
        "instrument_azimuth_rover",
        "instrument_elevation_rover",
        "instrument_azimuth_site",
        "instrument_elevation_site",
        "sol",
        "sclk_start",
        "sclk_stop",
        "site",
        "drive",
        "pose",
        "matched_frame",
        "matched_site",
        "matched_drive",
        "matched_pose",
        "matched_sclk",
        "sclk_delta_seconds",
        "center_map_pixel_line",
        "center_map_pixel_sample",
        "position_source",
        "position_reason",
        "position_precise",
        "azimuth_bin",
        "group_key",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter downloaded PDS Navcam XML labels before downloading IMG files."
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument("--output-csv", type=Path, default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_xml_filtered.csv"))
    parser.add_argument("--source-wget-script", type=Path, default=None)
    parser.add_argument("--output-img-wget-script", type=Path, default=None)
    parser.add_argument("--product-type", default="RAD")
    parser.add_argument("--prefixes", default="NLG,NLB")
    parser.add_argument("--min-width", type=int, default=224)
    parser.add_argument("--min-height", type=int, default=224)
    parser.add_argument(
        "--position-mode",
        choices=[
            "precise",
            "all",
            "fallback-only",
            "precise-or-near-time",
            "near-time-only",
        ],
        default="all",
    )
    parser.add_argument("--max-near-time-seconds", type=float, default=0.0)
    parser.add_argument("--min-elevation-site", type=float, default=None)
    parser.add_argument("--max-elevation-site", type=float, default=None)
    parser.add_argument("--azimuth-bin-degrees", type=float, default=0.0)
    parser.add_argument("--max-per-azimuth-bin", type=int, default=0)
    parser.add_argument("--min-sclk-gap", type=float, default=120.0)
    parser.add_argument(
        "--dedupe-key",
        choices=["site", "site_drive", "prefix_site_drive"],
        default="site_drive",
        help="Key used by --min-sclk-gap.",
    )
    parser.add_argument("--max-items", type=int, default=0)
    args = parser.parse_args()

    root_dir = args.root_dir.resolve()
    input_dir = args.input_dir if args.input_dir.is_absolute() else root_dir / args.input_dir
    output_csv = args.output_csv if args.output_csv.is_absolute() else root_dir / args.output_csv
    best_interp_path = args.best_interp if args.best_interp.is_absolute() else root_dir / args.best_interp
    source_wget_script = None
    if args.source_wget_script is not None:
        source_wget_script = (
            args.source_wget_script
            if args.source_wget_script.is_absolute()
            else root_dir / args.source_wget_script
        )
    output_img_wget_script = None
    if args.output_img_wget_script is not None:
        output_img_wget_script = (
            args.output_img_wget_script
            if args.output_img_wget_script.is_absolute()
            else root_dir / args.output_img_wget_script
        )

    prefixes = {prefix.strip().upper() for prefix in args.prefixes.split(",") if prefix.strip()}
    product_type = args.product_type.upper()
    best_interp = prepare_best_interp(best_interp_path)
    wget_lines = parse_wget_lines(source_wget_script) if source_wget_script else {}

    rows: list[dict[str, Any]] = []
    img_wget_lines: list[str] = []
    last_sclk_by_key: dict[tuple[Any, ...], float] = {}
    stats = {
        "seen": 0,
        "kept": 0,
        "skip_product": 0,
        "skip_prefix": 0,
        "skip_size": 0,
        "skip_position": 0,
        "skip_position_mode": 0,
        "skip_orientation": 0,
        "skip_azimuth_bin": 0,
        "skip_sclk_gap": 0,
        "missing_wget_line": 0,
        "errors": 0,
    }
    count_by_azimuth_bin: dict[tuple[Any, ...], int] = {}

    for xml_path in tqdm(sorted(input_dir.glob("*.xml")), desc="Filter PDS XML"):
        if args.max_items and stats["kept"] >= args.max_items:
            break
        stats["seen"] += 1
        try:
            meta = parse_navcam_xml(xml_path)
            if str(meta["product_type"]).upper() != product_type:
                stats["skip_product"] += 1
                continue
            if prefixes and meta["prefix"] not in prefixes:
                stats["skip_prefix"] += 1
                continue
            if meta["width"] < args.min_width or meta["height"] < args.min_height:
                stats["skip_size"] += 1
                continue

            matched, source, reason = match_position(
                meta=meta,
                best_interp=best_interp,
                max_near_time_seconds=args.max_near_time_seconds,
            )
            if matched is None:
                stats["skip_position"] += 1
                continue
            precise = source == "best_interp_rover_site_drive"
            near_time = source == "best_interp_rover_near_time_interp"
            if args.position_mode == "precise" and not precise:
                stats["skip_position_mode"] += 1
                continue
            if args.position_mode == "precise-or-near-time" and not precise and not near_time:
                stats["skip_position_mode"] += 1
                continue
            if args.position_mode == "near-time-only" and not near_time:
                stats["skip_position_mode"] += 1
                continue
            if args.position_mode == "fallback-only" and precise:
                stats["skip_position_mode"] += 1
                continue

            elevation_site = parse_float(meta.get("instrument_elevation_site"))
            if args.min_elevation_site is not None:
                if elevation_site is None or elevation_site < args.min_elevation_site:
                    stats["skip_orientation"] += 1
                    continue
            if args.max_elevation_site is not None:
                if elevation_site is None or elevation_site > args.max_elevation_site:
                    stats["skip_orientation"] += 1
                    continue

            azimuth_site = parse_float(meta.get("instrument_azimuth_site"))
            azimuth_bin = ""
            if args.azimuth_bin_degrees > 0:
                if azimuth_site is None:
                    stats["skip_orientation"] += 1
                    continue
                azimuth_bin_index = int((azimuth_site % 360.0) // args.azimuth_bin_degrees)
                azimuth_bin = str(azimuth_bin_index)
                if args.max_per_azimuth_bin > 0:
                    azimuth_key = (meta["site"], meta["drive"], azimuth_bin_index)
                    previous_count = count_by_azimuth_bin.get(azimuth_key, 0)
                    if previous_count >= args.max_per_azimuth_bin:
                        stats["skip_azimuth_bin"] += 1
                        continue
                    count_by_azimuth_bin[azimuth_key] = previous_count + 1

            sclk = parse_float(meta["sclk_start"])
            if args.dedupe_key == "site":
                key = (meta["site"],)
            elif args.dedupe_key == "site_drive":
                key = (meta["site"], meta["drive"])
            else:
                key = (meta["prefix"], meta["site"], meta["drive"])
            if args.min_sclk_gap > 0 and sclk is not None:
                previous = last_sclk_by_key.get(key)
                if previous is not None and abs(sclk - previous) < args.min_sclk_gap:
                    stats["skip_sclk_gap"] += 1
                    continue
                last_sclk_by_key[key] = sclk

            matched_sclk = parse_float(matched.get("sclk"))
            sclk_delta = ""
            if matched_sclk is not None and sclk is not None:
                sclk_delta = f"{abs(sclk - matched_sclk):.3f}"

            xml_name = xml_path.name
            expected_img_name = xml_path.with_suffix(".IMG").name
            row = {
                "xml_name": xml_name,
                "xml_relpath": relative_to_root(xml_path, root_dir),
                "expected_img_name": expected_img_name,
                "prefix": meta["prefix"],
                "product_type": meta["product_type"],
                "instrument_name": meta["instrument_name"],
                "frame_id": meta["frame_id"],
                "frame_type_name": meta["frame_type_name"],
                "width": meta["width"],
                "height": meta["height"],
                "bands": meta["bands"],
                "instrument_azimuth_rover": format_number(meta.get("instrument_azimuth_rover")),
                "instrument_elevation_rover": format_number(meta.get("instrument_elevation_rover")),
                "instrument_azimuth_site": format_number(azimuth_site),
                "instrument_elevation_site": format_number(elevation_site),
                "sol": meta["sol"],
                "sclk_start": meta["sclk_start"],
                "sclk_stop": meta["sclk_stop"],
                "site": meta["site"],
                "drive": meta["drive"],
                "pose": meta["pose"],
                "matched_frame": matched.get("frame"),
                "matched_site": format_number(matched.get("site"), 0),
                "matched_drive": format_number(matched.get("drive"), 0),
                "matched_pose": format_number(matched.get("pose"), 0),
                "matched_sclk": format_number(matched_sclk),
                "sclk_delta_seconds": sclk_delta,
                "center_map_pixel_line": format_number(matched.get("map_pixel_line")),
                "center_map_pixel_sample": format_number(matched.get("map_pixel_sample")),
                "position_source": source,
                "position_reason": reason,
                "position_precise": "1" if precise else "0",
                "azimuth_bin": azimuth_bin,
                "group_key": "|".join(str(part) for part in key),
            }
            rows.append(row)
            stats["kept"] += 1

            if output_img_wget_script is not None:
                line = wget_lines.get(xml_name)
                if line is None:
                    stats["missing_wget_line"] += 1
                else:
                    img_wget_lines.append(xml_wget_to_img_wget(line))
        except Exception as exc:
            stats["errors"] += 1
            if stats["errors"] <= 10:
                print(f"Errore su {xml_path.name}: {exc}")

    write_csv(rows, output_csv)
    if output_img_wget_script is not None:
        output_img_wget_script.parent.mkdir(parents=True, exist_ok=True)
        with output_img_wget_script.open("w", encoding="utf-8", newline="\n") as handle:
            for line in img_wget_lines:
                handle.write(line + "\n")

    print(f"Output CSV: {output_csv}")
    if output_img_wget_script is not None:
        print(f"Output IMG wget script: {output_img_wget_script}")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
