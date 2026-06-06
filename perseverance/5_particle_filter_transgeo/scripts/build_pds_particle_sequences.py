from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from build_pds_navcam_rad_dataset import (
    convert_pds_to_png,
    parse_float,
    read_png_quality_metrics,
    relative_to_root,
)


NAME_RE = re.compile(
    r"^(?P<prefix>[A-Z0-9]+)_(?P<sol>\d{4})_"
    r"(?P<sclk>\d{10})_(?P<millis>\d{3})(?P<product>[A-Z0-9]{3})_",
    re.IGNORECASE,
)
RMC_RE = re.compile(r"_N(?P<site>\d{3})(?P<drive>\d{4})[A-Z]", re.IGNORECASE)
DERIVED_GEOMETRY_RE = re.compile(
    r"<[^>]*Derived_Geometry\b[^>]*>.*?</[^>]*Derived_Geometry>",
    re.IGNORECASE | re.DOTALL,
)
AZIMUTH_RE = re.compile(
    r"<[^>]*instrument_azimuth\b[^>]*>\s*([^<]+)\s*</[^>]+>",
    re.IGNORECASE,
)
ELEVATION_RE = re.compile(
    r"<[^>]*instrument_elevation\b[^>]*>\s*([^<]+)\s*</[^>]+>",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build continuous PDS Navcam pose sequences for particle filtering "
            "directly from PDS XML/IMG products."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("pdsimg-atlas-wget_2026-05-11T22_39_09_312"),
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("perseverance/5_particle_filter_transgeo/mapping/sequences/pds_navcam_particle_sequences_from_xml.csv"),
    )
    parser.add_argument(
        "--output-image-dir",
        type=Path,
        default=Path("cache/pds_navcam_particle_png"),
    )
    parser.add_argument("--product-type", default="RAD")
    parser.add_argument("--prefixes", default="NLG,NLM,NLF,NLR,NLB")
    parser.add_argument("--min-elevation-site", type=float, default=-25.0)
    parser.add_argument("--max-elevation-site", type=float, default=10.0)
    parser.add_argument("--max-black-fraction", type=float, default=0.10)
    parser.add_argument("--min-contrast-std", type=float, default=30.0)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--map-resolution-meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--max-gap-seconds", type=float, default=7200.0)
    parser.add_argument("--max-step-m", type=float, default=50.0)
    parser.add_argument("--min-poses", type=int, default=10)
    parser.add_argument("--max-observations-per-pose", type=int, default=8)
    parser.add_argument(
        "--quality-candidate-multiplier",
        type=int,
        default=3,
        help="Convert this many more candidates per pose before final quality filtering.",
    )
    parser.add_argument("--azimuth-bin-degrees", type=float, default=30.0)
    parser.add_argument("--max-per-azimuth-bin", type=int, default=2)
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Optional cap on quality-passing observations for smoke tests.",
    )
    parser.add_argument("--overwrite-images", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path, root_dir: Path) -> Path:
    return path if path.is_absolute() else root_dir / path


def format_float(value: object, digits: int = 6) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def safe_int(value: object) -> int | str:
    number = parse_float(value)
    if number is None:
        return ""
    return int(round(number))


def azimuth_bin(value: object, bin_degrees: float) -> int:
    number = parse_float(value)
    if number is None:
        return -1
    return int((number % 360.0) // bin_degrees)


def movement_heading(delta_sample_m: float, delta_line_m: float) -> float:
    return math.atan2(delta_sample_m, delta_line_m)


def prepare_precise_positions(best_interp_path: Path) -> pd.DataFrame:
    df = pd.read_csv(best_interp_path)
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
        "elevation",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df[df["frame"] == "ROVER"].copy()


def closest_position(
    positions: pd.DataFrame,
    site: int,
    drive: int,
    sclk: float,
) -> pd.Series | None:
    candidates = positions[(positions["site"] == site) & (positions["drive"] == drive)]
    if candidates.empty:
        return None
    if "sclk" in candidates.columns and candidates["sclk"].notna().any():
        deltas = (candidates["sclk"] - sclk).abs()
        return candidates.loc[deltas.idxmin()]
    return candidates.iloc[0]


def parse_name(xml_name: str) -> dict[str, Any] | None:
    name_match = NAME_RE.search(xml_name)
    rmc_match = RMC_RE.search(xml_name)
    if name_match is None or rmc_match is None:
        return None
    return {
        "prefix": name_match.group("prefix").upper(),
        "prefix_family": name_match.group("prefix")[:3].upper(),
        "product_type": name_match.group("product").upper(),
        "sol": int(name_match.group("sol")),
        "sclk_start": float(name_match.group("sclk"))
        + float(name_match.group("millis")) / 1000.0,
        "site": int(rmc_match.group("site")),
        "drive": int(rmc_match.group("drive")),
    }


def extract_orientation(xml_path: Path) -> dict[str, float] | None:
    try:
        text = xml_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    angles: dict[str, float | None] = {
        "azimuth_rover": None,
        "elevation_rover": None,
        "azimuth_site": None,
        "elevation_site": None,
    }
    for block_match in DERIVED_GEOMETRY_RE.finditer(text):
        block = block_match.group(0)
        azimuth_match = AZIMUTH_RE.search(block)
        elevation_match = ELEVATION_RE.search(block)
        azimuth = parse_float(azimuth_match.group(1)) if azimuth_match else None
        elevation = parse_float(elevation_match.group(1)) if elevation_match else None
        if azimuth is None and elevation is None:
            continue

        frame_text = block.upper()
        if "SITE_FRAME" in frame_text and angles["azimuth_site"] is None:
            angles["azimuth_site"] = azimuth
            angles["elevation_site"] = elevation
        elif "ROVER_NAV_FRAME" in frame_text and angles["azimuth_rover"] is None:
            angles["azimuth_rover"] = azimuth
            angles["elevation_rover"] = elevation

    if angles["azimuth_site"] is None or angles["elevation_site"] is None:
        return None
    return {
        "azimuth_rover": float(angles["azimuth_rover"])
        if angles["azimuth_rover"] is not None
        else float(angles["azimuth_site"]),
        "elevation_rover": float(angles["elevation_rover"])
        if angles["elevation_rover"] is not None
        else float(angles["elevation_site"]),
        "azimuth_site": float(angles["azimuth_site"]),
        "elevation_site": float(angles["elevation_site"]),
    }


def collect_raw_candidates(args: argparse.Namespace) -> tuple[list[dict[str, object]], dict[str, int]]:
    root_dir = args.root_dir.resolve()
    input_dir = resolve_path(args.input_dir, root_dir)
    positions = prepare_precise_positions(resolve_path(args.best_interp, root_dir))
    allowed_families = {
        prefix.strip().upper()
        for prefix in args.prefixes.split(",")
        if prefix.strip()
    }
    product_type = args.product_type.upper()
    smoke_candidate_limit = (
        max(args.max_items * 200, args.max_items + 1) if args.max_items > 0 else 0
    )

    stats = {
        "seen": 0,
        "raw_candidates": 0,
        "skip_name": 0,
        "skip_product": 0,
        "skip_prefix": 0,
        "skip_not_precise": 0,
        "skip_orientation": 0,
        "skip_missing_img": 0,
    }
    rows: list[dict[str, object]] = []
    xml_paths = sorted(input_dir.glob("*.xml"))
    for xml_path in tqdm(xml_paths, desc="Fast XML filter"):
        stats["seen"] += 1
        parsed = parse_name(xml_path.name)
        if parsed is None:
            stats["skip_name"] += 1
            continue
        if parsed["product_type"] != product_type:
            stats["skip_product"] += 1
            continue
        if allowed_families and parsed["prefix_family"] not in allowed_families:
            stats["skip_prefix"] += 1
            continue

        matched = closest_position(
            positions=positions,
            site=int(parsed["site"]),
            drive=int(parsed["drive"]),
            sclk=float(parsed["sclk_start"]),
        )
        if matched is None:
            stats["skip_not_precise"] += 1
            continue

        orientation = extract_orientation(xml_path)
        if orientation is None:
            stats["skip_orientation"] += 1
            continue
        azimuth_rover = orientation["azimuth_rover"]
        elevation_rover = orientation["elevation_rover"]
        azimuth_site = orientation["azimuth_site"]
        elevation_site = orientation["elevation_site"]
        if elevation_site < args.min_elevation_site or elevation_site > args.max_elevation_site:
            stats["skip_orientation"] += 1
            continue

        img_path = xml_path.with_suffix(".IMG")
        if not img_path.exists():
            stats["skip_missing_img"] += 1
            continue

        center_line = parse_float(matched.get("map_pixel_line"))
        center_sample = parse_float(matched.get("map_pixel_sample"))
        if center_line is None or center_sample is None:
            stats["skip_not_precise"] += 1
            continue

        matched_pose = safe_int(matched.get("pose"))
        crop_id = (
            f"pds_site_{parsed['site']}_drive_{parsed['drive']}_pose_{matched_pose}_"
            f"l{int(round(center_line * 100))}_s{int(round(center_sample * 100))}"
        )
        png_path = resolve_path(args.output_image_dir, root_dir) / f"{xml_path.stem}.png"
        rows.append(
            {
                "xml_name": xml_path.name,
                "xml_relpath": relative_to_root(xml_path, root_dir),
                "xml_abspath": xml_path,
                "img_abspath": img_path,
                "png_abspath": png_path,
                "expected_img_name": img_path.name,
                "image_name": png_path.name,
                "image_relpath": relative_to_root(png_path, root_dir),
                "crop_relpath": "",
                "crop_id": crop_id,
                "navcam_prefix": parsed["prefix"],
                "navcam_prefix_family": parsed["prefix_family"],
                "navcam_product_type": parsed["product_type"],
                "navcam_instrument": "Navigation Camera Left",
                "navcam_frame_id": "Left",
                "navcam_frame_type": "",
                "loc_site": parsed["site"],
                "loc_drive": parsed["drive"],
                "loc_pose": "",
                "matched_site": safe_int(matched.get("site")),
                "matched_drive": safe_int(matched.get("drive")),
                "matched_pose": matched_pose,
                "xml_sclk_start": parsed["sclk_start"],
                "xml_sclk_stop": "",
                "xml_sol": parsed["sol"],
                "xml_start_time": "",
                "xml_stop_time": "",
                "center_map_pixel_line": center_line,
                "center_map_pixel_sample": center_sample,
                "line_m": center_line * args.map_resolution_meters_per_pixel,
                "sample_m": center_sample * args.map_resolution_meters_per_pixel,
                "easting": matched.get("easting", ""),
                "northing": matched.get("northing", ""),
                "longitude": matched.get("longitude", ""),
                "planetocentric_latitude": matched.get("planetocentric_latitude", ""),
                "elevation": matched.get("elevation", ""),
                "navcam_instrument_azimuth_rover": azimuth_rover,
                "navcam_instrument_elevation_rover": elevation_rover,
                "navcam_instrument_azimuth_site": azimuth_site,
                "navcam_instrument_elevation_site": elevation_site,
                "azimuth_bin": azimuth_bin(azimuth_site, args.azimuth_bin_degrees),
            }
        )
        stats["raw_candidates"] += 1
        if smoke_candidate_limit and stats["raw_candidates"] >= smoke_candidate_limit:
            stats["stopped_by_max_items"] = 1
            break
    return rows, stats


def numeric(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce")


def select_observations(
    group: pd.DataFrame,
    args: argparse.Namespace,
    multiplier: int = 1,
) -> pd.DataFrame:
    group = group.copy()
    if "navcam_black_fraction" in group.columns:
        group["_quality_black"] = numeric(group, "navcam_black_fraction")
    else:
        group["_quality_black"] = 0.0
    if "navcam_contrast_std" in group.columns:
        group["_quality_contrast"] = numeric(group, "navcam_contrast_std")
    else:
        group["_quality_contrast"] = 0.0
    if "navcam_mean_intensity" in group.columns:
        group["_quality_mean"] = numeric(group, "navcam_mean_intensity")
    else:
        group["_quality_mean"] = 0.0
    group = group.sort_values(
        ["_quality_black", "_quality_contrast", "_quality_mean", "xml_sclk_start"],
        ascending=[True, False, False, True],
    )

    max_total = args.max_observations_per_pose * multiplier
    max_per_bin = args.max_per_azimuth_bin * multiplier
    selected_indices: list[int] = []
    bin_counts: dict[int, int] = {}
    for index, row in group.iterrows():
        bin_index = int(row["azimuth_bin"])
        if bin_counts.get(bin_index, 0) >= max_per_bin:
            continue
        selected_indices.append(index)
        bin_counts[bin_index] = bin_counts.get(bin_index, 0) + 1
        if len(selected_indices) >= max_total:
            break
    return group.loc[selected_indices].sort_values("xml_sclk_start")


def build_pose_rows(
    df: pd.DataFrame,
    args: argparse.Namespace,
    multiplier: int = 1,
) -> list[dict[str, object]]:
    poses = []
    grouped = df.groupby(["loc_site", "loc_drive"], sort=False)
    for (site, drive), group in grouped:
        selected = select_observations(group, args, multiplier=multiplier)
        if selected.empty:
            continue
        center_line = numeric(selected, "center_map_pixel_line").median()
        center_sample = numeric(selected, "center_map_pixel_sample").median()
        sclk = numeric(selected, "xml_sclk_start").min()
        if not all(math.isfinite(float(value)) for value in [center_line, center_sample, sclk]):
            continue
        poses.append(
            {
                "loc_site": int(site),
                "loc_drive": int(drive),
                "pose_time": float(sclk),
                "xml_sol": safe_int(numeric(selected, "xml_sol").min()),
                "center_map_pixel_line": float(center_line),
                "center_map_pixel_sample": float(center_sample),
                "line_m": float(center_line) * args.map_resolution_meters_per_pixel,
                "sample_m": float(center_sample) * args.map_resolution_meters_per_pixel,
                "easting": numeric(selected, "easting").median(),
                "northing": numeric(selected, "northing").median(),
                "observations": selected.to_dict("records"),
            }
        )
    return sorted(poses, key=lambda row: row["pose_time"])


def assign_sequences(
    poses: list[dict[str, object]],
    max_gap_seconds: float,
    max_step_m: float,
) -> list[list[dict[str, object]]]:
    sequences: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    previous: dict[str, object] | None = None
    for pose in poses:
        start_new = False
        if previous is not None:
            dt = float(pose["pose_time"]) - float(previous["pose_time"])
            step_m = math.hypot(
                float(pose["sample_m"]) - float(previous["sample_m"]),
                float(pose["line_m"]) - float(previous["line_m"]),
            )
            start_new = dt < 0 or dt > max_gap_seconds or step_m > max_step_m
            pose["dt_from_prev_s"] = dt
            pose["step_from_prev_m"] = step_m
        else:
            pose["dt_from_prev_s"] = ""
            pose["step_from_prev_m"] = ""

        if start_new and current:
            sequences.append(current)
            current = []
            pose["dt_from_prev_s"] = ""
            pose["step_from_prev_m"] = ""
        current.append(pose)
        previous = pose
    if current:
        sequences.append(current)
    return sequences


def add_pose_headings(sequence: list[dict[str, object]]) -> None:
    last_heading = 0.0
    for index, pose in enumerate(sequence):
        if index + 1 < len(sequence):
            next_pose = sequence[index + 1]
            delta_sample = float(next_pose["sample_m"]) - float(pose["sample_m"])
            delta_line = float(next_pose["line_m"]) - float(pose["line_m"])
        elif index > 0:
            previous_pose = sequence[index - 1]
            delta_sample = float(pose["sample_m"]) - float(previous_pose["sample_m"])
            delta_line = float(pose["line_m"]) - float(previous_pose["line_m"])
        else:
            delta_sample = 0.0
            delta_line = 0.0
        if math.hypot(delta_sample, delta_line) > 0.5:
            last_heading = movement_heading(delta_sample, delta_line)
        pose["heading_rad"] = last_heading


def convert_or_read_png(row: dict[str, object], args: argparse.Namespace) -> dict[str, float]:
    png_path = Path(row["png_abspath"])
    if png_path.exists() and not args.overwrite_images:
        return read_png_quality_metrics(png_path)
    return convert_pds_to_png(
        img_path=Path(row["img_abspath"]),
        xml_path=Path(row["xml_abspath"]),
        output_path=png_path,
        low_percentile=args.low_percentile,
        high_percentile=args.high_percentile,
    )


def candidate_rows_from_sequences(sequences: list[list[dict[str, object]]]) -> list[dict[str, object]]:
    seen: set[str] = set()
    rows = []
    for sequence in sequences:
        for pose in sequence:
            for row in pose["observations"]:
                key = str(row["xml_name"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
    return rows


def quality_filter_candidates(
    candidates: list[dict[str, object]],
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    stats = {"converted_or_read": 0, "quality_kept": 0, "skip_quality": 0, "convert_errors": 0}
    rows: list[dict[str, object]] = []
    for row in tqdm(candidates, desc="Convert/filter IMG"):
        if args.max_items and stats["quality_kept"] >= args.max_items:
            break
        try:
            quality = convert_or_read_png(row, args)
        except Exception:
            stats["convert_errors"] += 1
            continue
        stats["converted_or_read"] += 1
        if (
            quality["black_fraction"] > args.max_black_fraction
            or quality["contrast_std"] < args.min_contrast_std
        ):
            stats["skip_quality"] += 1
            continue
        out = dict(row)
        out["navcam_black_fraction"] = quality["black_fraction"]
        out["navcam_mean_intensity"] = quality["mean_intensity"]
        out["navcam_contrast_std"] = quality["contrast_std"]
        rows.append(out)
        stats["quality_kept"] += 1
    return rows, stats


def write_rows(rows: list[dict[str, object]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence_id",
        "pose_index",
        "observation_index",
        "sequence_pose_count",
        "loc_site",
        "loc_drive",
        "pose_key",
        "time",
        "xml_sclk_start",
        "xml_sol",
        "dt_from_prev_s",
        "step_from_prev_m",
        "sample_m",
        "line_m",
        "heading_rad",
        "center_map_pixel_line",
        "center_map_pixel_sample",
        "easting",
        "northing",
        "image_relpath",
        "crop_relpath",
        "crop_id",
        "xml_name",
        "xml_relpath",
        "expected_img_name",
        "navcam_prefix",
        "navcam_prefix_family",
        "navcam_product_type",
        "navcam_instrument",
        "navcam_frame_id",
        "navcam_frame_type",
        "navcam_instrument_azimuth_site",
        "navcam_instrument_elevation_site",
        "navcam_instrument_azimuth_rover",
        "navcam_instrument_elevation_rover",
        "azimuth_bin",
        "navcam_black_fraction",
        "navcam_mean_intensity",
        "navcam_contrast_std",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def flatten_sequences(sequences: list[list[dict[str, object]]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sequence_index, sequence in enumerate(sequences):
        add_pose_headings(sequence)
        sequence_id = f"seq_{sequence_index:04d}"
        for pose_index, pose in enumerate(sequence):
            for observation_index, observation in enumerate(pose["observations"]):
                rows.append(
                    {
                        "sequence_id": sequence_id,
                        "pose_index": pose_index,
                        "observation_index": observation_index,
                        "sequence_pose_count": len(sequence),
                        "loc_site": pose["loc_site"],
                        "loc_drive": pose["loc_drive"],
                        "pose_key": f"{pose['loc_site']}|{pose['loc_drive']}",
                        "time": format_float(pose["pose_time"], 3),
                        "xml_sclk_start": format_float(observation.get("xml_sclk_start"), 3),
                        "xml_sol": observation.get("xml_sol", pose["xml_sol"]),
                        "dt_from_prev_s": format_float(pose["dt_from_prev_s"], 3),
                        "step_from_prev_m": format_float(pose["step_from_prev_m"], 3),
                        "sample_m": format_float(pose["sample_m"], 6),
                        "line_m": format_float(pose["line_m"], 6),
                        "heading_rad": format_float(pose["heading_rad"], 9),
                        "center_map_pixel_line": format_float(pose["center_map_pixel_line"], 6),
                        "center_map_pixel_sample": format_float(pose["center_map_pixel_sample"], 6),
                        "easting": format_float(pose["easting"], 6),
                        "northing": format_float(pose["northing"], 6),
                        "image_relpath": observation.get("image_relpath", ""),
                        "crop_relpath": observation.get("crop_relpath", ""),
                        "crop_id": observation.get("crop_id", ""),
                        "xml_name": observation.get("xml_name", ""),
                        "xml_relpath": observation.get("xml_relpath", ""),
                        "expected_img_name": observation.get("expected_img_name", ""),
                        "navcam_prefix": observation.get("navcam_prefix", ""),
                        "navcam_prefix_family": observation.get("navcam_prefix_family", ""),
                        "navcam_product_type": observation.get("navcam_product_type", ""),
                        "navcam_instrument": observation.get("navcam_instrument", ""),
                        "navcam_frame_id": observation.get("navcam_frame_id", ""),
                        "navcam_frame_type": observation.get("navcam_frame_type", ""),
                        "navcam_instrument_azimuth_site": format_float(
                            observation.get("navcam_instrument_azimuth_site"), 6
                        ),
                        "navcam_instrument_elevation_site": format_float(
                            observation.get("navcam_instrument_elevation_site"), 6
                        ),
                        "navcam_instrument_azimuth_rover": format_float(
                            observation.get("navcam_instrument_azimuth_rover"), 6
                        ),
                        "navcam_instrument_elevation_rover": format_float(
                            observation.get("navcam_instrument_elevation_rover"), 6
                        ),
                        "azimuth_bin": observation.get("azimuth_bin", ""),
                        "navcam_black_fraction": format_float(
                            observation.get("navcam_black_fraction"), 6
                        ),
                        "navcam_mean_intensity": format_float(
                            observation.get("navcam_mean_intensity"), 6
                        ),
                        "navcam_contrast_std": format_float(
                            observation.get("navcam_contrast_std"), 6
                        ),
                    }
                )
    return rows


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    output = args.output if args.output.is_absolute() else root_dir / args.output
    if args.map_resolution_meters_per_pixel <= 0:
        raise ValueError("--map-resolution-meters-per-pixel must be > 0")
    if args.max_gap_seconds <= 0 or args.max_step_m <= 0:
        raise ValueError("--max-gap-seconds and --max-step-m must be > 0")
    if args.min_poses < 1:
        raise ValueError("--min-poses must be >= 1")
    if args.quality_candidate_multiplier < 1:
        raise ValueError("--quality-candidate-multiplier must be >= 1")

    raw_candidates, raw_stats = collect_raw_candidates(args)
    raw_df = pd.DataFrame(raw_candidates)
    raw_poses = (
        build_pose_rows(raw_df, args, multiplier=args.quality_candidate_multiplier)
        if not raw_df.empty
        else []
    )
    raw_sequences = assign_sequences(raw_poses, args.max_gap_seconds, args.max_step_m)
    raw_sequences = [sequence for sequence in raw_sequences if len(sequence) >= args.min_poses]
    candidate_rows = candidate_rows_from_sequences(raw_sequences)
    quality_rows, quality_stats = quality_filter_candidates(candidate_rows, args)

    final_df = pd.DataFrame(quality_rows)
    final_poses = build_pose_rows(final_df, args) if not final_df.empty else []
    final_sequences_all = assign_sequences(final_poses, args.max_gap_seconds, args.max_step_m)
    final_sequences = [
        sequence for sequence in final_sequences_all if len(sequence) >= args.min_poses
    ]
    rows = flatten_sequences(final_sequences)
    write_rows(rows, output)

    for key, value in raw_stats.items():
        print(f"{key}: {value}")
    for key, value in quality_stats.items():
        print(f"{key}: {value}")
    print(f"Raw candidate poses: {len(raw_poses)}")
    print(f"Raw kept sequences before quality: {len(raw_sequences)}")
    print(f"Candidates sent to conversion: {len(candidate_rows)}")
    print(f"Final pose groups after quality: {len(final_poses)}")
    print(f"Final raw sequences after quality: {len(final_sequences_all)}")
    print(f"Kept sequences: {len(final_sequences)}")
    if final_sequences:
        lengths = [len(sequence) for sequence in final_sequences]
        print(f"Max poses/sequence: {max(lengths)}")
        print(f"Mean poses/sequence: {sum(lengths) / len(lengths):.2f}")
    print(f"Output observations: {len(rows)}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
