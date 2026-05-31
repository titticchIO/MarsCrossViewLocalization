from __future__ import annotations

import argparse
import csv
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


PDS_NS = {"p": "http://pds.nasa.gov/pds4/pds/v1"}

DTYPE_MAP = {
    "UnsignedByte": np.dtype("u1"),
    "SignedByte": np.dtype("i1"),
    "SignedMSB2": np.dtype(">i2"),
    "UnsignedMSB2": np.dtype(">u2"),
    "SignedLSB2": np.dtype("<i2"),
    "UnsignedLSB2": np.dtype("<u2"),
    "IEEE754MSBSingle": np.dtype(">f4"),
    "IEEE754LSBSingle": np.dtype("<f4"),
}


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def children_named(node: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in list(node) if local_name(child.tag) == name]


def child_named(node: ET.Element, name: str) -> ET.Element | None:
    for child in list(node):
        if local_name(child.tag) == name:
            return child
    return None


def child_text(node: ET.Element | None, name: str) -> str | None:
    if node is None:
        return None
    child = child_named(node, name)
    if child is None or child.text is None:
        return None
    return child.text.strip()


def iter_named(root: ET.Element, name: str):
    for node in root.iter():
        if local_name(node.tag) == name:
            yield node


def first_text(root: ET.Element, name: str) -> str:
    for node in iter_named(root, name):
        if node.text is not None:
            return node.text.strip()
    return ""


def parse_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def parse_int(value: Any) -> int | None:
    number = parse_float(value)
    if number is None:
        return None
    return int(round(number))


def relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return path.relative_to(root_dir).as_posix()
    except ValueError:
        return path.as_posix()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def parse_array_metadata(root: ET.Element) -> dict[str, Any]:
    array = None
    for name in ("Array_3D_Image", "Array_2D_Image"):
        array = next(iter_named(root, name), None)
        if array is not None:
            break
    if array is None:
        raise ValueError("Array_2D_Image/Array_3D_Image non trovato")

    offset = int(child_text(array, "offset") or "0")
    element_array = child_named(array, "Element_Array")
    data_type = child_text(element_array, "data_type") or ""
    dtype = DTYPE_MAP.get(data_type)
    if dtype is None:
        raise ValueError(f"data_type non supportato: {data_type}")

    scaling_factor = float(child_text(element_array, "scaling_factor") or "1.0")
    value_offset = float(child_text(element_array, "value_offset") or "0.0")

    axis_names: list[str] = []
    axis_sizes: list[int] = []
    for axis in children_named(array, "Axis_Array"):
        axis_name = child_text(axis, "axis_name")
        elements = child_text(axis, "elements")
        if axis_name and elements:
            axis_names.append(axis_name)
            axis_sizes.append(int(elements))

    if not axis_names or not axis_sizes:
        raise ValueError("assi PDS mancanti")

    axis_by_name = {name.lower(): size for name, size in zip(axis_names, axis_sizes)}
    return {
        "offset": offset,
        "dtype": dtype,
        "data_type": data_type,
        "scaling_factor": scaling_factor,
        "value_offset": value_offset,
        "axis_names": axis_names,
        "axis_sizes": axis_sizes,
        "width": axis_by_name.get("sample", 0),
        "height": axis_by_name.get("line", 0),
        "bands": axis_by_name.get("band", 1),
    }


def read_pds_image(img_path: Path, xml_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    meta = parse_array_metadata(root)
    count = int(np.prod(meta["axis_sizes"]))

    with img_path.open("rb") as handle:
        handle.seek(meta["offset"])
        data = np.fromfile(handle, dtype=meta["dtype"], count=count)

    if data.size != count:
        raise ValueError(f"dati incompleti: letti {data.size}, attesi {count}")

    array = data.reshape(tuple(meta["axis_sizes"])).astype(np.float32)
    array = array * meta["scaling_factor"] + meta["value_offset"]

    lower_names = [name.lower() for name in meta["axis_names"]]
    if "line" not in lower_names or "sample" not in lower_names:
        raise ValueError("assi Line/Sample mancanti")

    if "band" in lower_names:
        line_axis = lower_names.index("line")
        sample_axis = lower_names.index("sample")
        band_axis = lower_names.index("band")
        array = np.moveaxis(array, [line_axis, sample_axis, band_axis], [0, 1, 2])
    else:
        line_axis = lower_names.index("line")
        sample_axis = lower_names.index("sample")
        array = np.moveaxis(array, [line_axis, sample_axis], [0, 1])

    return array, meta


def normalize_to_uint8(array: np.ndarray, low: float, high: float) -> np.ndarray:
    out = np.zeros(array.shape, dtype=np.uint8)
    if array.ndim == 2:
        channels = [array]
    else:
        channels = [array[:, :, idx] for idx in range(array.shape[2])]

    normalized = []
    for channel in channels:
        finite = np.isfinite(channel)
        if not finite.any():
            normalized.append(np.zeros(channel.shape, dtype=np.uint8))
            continue
        values = channel[finite]
        lo = np.percentile(values, low)
        hi = np.percentile(values, high)
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo = float(values.min())
            hi = float(values.max())
        if hi <= lo:
            normalized.append(np.zeros(channel.shape, dtype=np.uint8))
            continue
        scaled = np.clip((channel - lo) / (hi - lo), 0.0, 1.0)
        normalized.append((scaled * 255.0).astype(np.uint8))

    if array.ndim == 2:
        return normalized[0]
    out = np.stack(normalized, axis=-1)
    if out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    return out


def image_quality_metrics(png: np.ndarray) -> dict[str, float]:
    if png.ndim == 3:
        gray = png[:, :, :3].astype(np.float32).mean(axis=2)
    else:
        gray = png.astype(np.float32)
    return {
        "black_fraction": float(np.mean(gray <= 5.0)),
        "mean_intensity": float(np.mean(gray)),
        "contrast_std": float(np.std(gray)),
    }


def convert_pds_to_png(
    img_path: Path,
    xml_path: Path,
    output_path: Path,
    low_percentile: float,
    high_percentile: float,
) -> dict[str, Any]:
    array, meta = read_pds_image(img_path, xml_path)
    png = normalize_to_uint8(array, low_percentile, high_percentile)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if png.ndim == 2 else "RGB"
    Image.fromarray(png, mode=mode).save(output_path)
    meta.update(image_quality_metrics(png))
    return meta


def read_png_quality_metrics(path: Path) -> dict[str, float]:
    with Image.open(path) as image:
        return image_quality_metrics(np.asarray(image))


def parse_coordinate_indices(root: ET.Element) -> dict[str, int | None]:
    for coord in iter_named(root, "Coordinate_Space_Indexed"):
        frame_type = child_text(coord, "coordinate_space_frame_type")
        if frame_type != "ROVER_NAV_FRAME":
            continue
        values: dict[str, int | None] = {"site": None, "drive": None, "pose": None}
        for index in children_named(coord, "Coordinate_Space_Index"):
            index_id = child_text(index, "index_id")
            index_value = parse_int(child_text(index, "index_value_number"))
            if index_id == "SITE":
                values["site"] = index_value
            elif index_id == "DRIVE":
                values["drive"] = index_value
            elif index_id == "POSE":
                values["pose"] = index_value
        if values["site"] is not None and values["drive"] is not None:
            return values
    return {"site": None, "drive": None, "pose": None}


def parse_derived_geometry_angles(root: ET.Element) -> dict[str, float | None]:
    angles: dict[str, float | None] = {
        "instrument_azimuth_rover": None,
        "instrument_elevation_rover": None,
        "instrument_azimuth_site": None,
        "instrument_elevation_site": None,
    }
    for geometry in iter_named(root, "Derived_Geometry"):
        azimuth = parse_float(child_text(geometry, "instrument_azimuth"))
        elevation = parse_float(child_text(geometry, "instrument_elevation"))
        if azimuth is None and elevation is None:
            continue

        frame_texts = []
        for node in geometry.iter():
            tag = local_name(node.tag)
            if tag in {"coordinate_space_frame_type", "local_identifier_reference"} and node.text:
                frame_texts.append(node.text.strip().upper())
        frame_joined = " ".join(frame_texts)

        if "SITE_FRAME" in frame_joined:
            if angles["instrument_azimuth_site"] is None:
                angles["instrument_azimuth_site"] = azimuth
                angles["instrument_elevation_site"] = elevation
        elif "ROVER_NAV_FRAME" in frame_joined:
            if angles["instrument_azimuth_rover"] is None:
                angles["instrument_azimuth_rover"] = azimuth
                angles["instrument_elevation_rover"] = elevation
    return angles


def product_type_from_name(name: str) -> str:
    match = re.match(r"^[A-Z]{3}_\d{4}_\d{10}_\d{3}([A-Z0-9]{3})_", name.upper())
    return match.group(1) if match else ""


def site_drive_from_name(name: str) -> tuple[int | None, int | None]:
    match = re.search(r"_N(\d{3})(\d{4})[A-Z]", name.upper())
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def parse_navcam_xml(xml_path: Path) -> dict[str, Any]:
    root = ET.parse(xml_path).getroot()
    coords = parse_coordinate_indices(root)
    angles = parse_derived_geometry_angles(root)
    meta = parse_array_metadata(root)
    stem = xml_path.stem
    prefix = stem.split("_", 1)[0].upper()

    return {
        "xml_path": xml_path,
        "stem": stem,
        "prefix": prefix,
        "product_type": first_text(root, "product_type_name")
        or product_type_from_name(xml_path.name),
        "logical_id": first_text(root, "logical_identifier"),
        "alternate_id": first_text(root, "alternate_id"),
        "title": first_text(root, "title"),
        "start_time": first_text(root, "start_date_time"),
        "stop_time": first_text(root, "stop_date_time"),
        "sol": parse_int(first_text(root, "sol_number")),
        "sclk_start": parse_float(first_text(root, "spacecraft_clock_start")),
        "sclk_stop": parse_float(first_text(root, "spacecraft_clock_stop")),
        "instrument_name": next(
            (
                node.text.strip()
                for node in iter_named(root, "name")
                if node.text and "Navigation Camera" in node.text
            ),
            "",
        ),
        "frame_id": first_text(root, "frame_id"),
        "frame_type_name": first_text(root, "frame_type_name"),
        "site": coords["site"],
        "drive": coords["drive"],
        "pose": coords["pose"],
        "width": meta["width"],
        "height": meta["height"],
        "bands": meta["bands"],
        "data_type": meta["data_type"],
        **angles,
    }


class PdsRgbRaster:
    def __init__(self, raster_path: Path, label_path: Path) -> None:
        root = ET.parse(label_path).getroot()
        meta = parse_array_metadata(root)
        if meta["data_type"] != "UnsignedByte" or meta["bands"] != 3:
            raise RuntimeError(
                "Raster orbitale non supportato: "
                f"data_type={meta['data_type']} bands={meta['bands']}"
            )
        self.width = meta["width"]
        self.height = meta["height"]
        self.data = np.memmap(
            raster_path,
            dtype=np.uint8,
            mode="r",
            offset=meta["offset"],
            shape=tuple(meta["axis_sizes"]),
        )
        lower_names = [name.lower() for name in meta["axis_names"]]
        self.line_axis = lower_names.index("line")
        self.sample_axis = lower_names.index("sample")
        self.band_axis = lower_names.index("band")

    def read_crop(self, center_sample: float, center_line: float, crop_size: int) -> np.ndarray:
        center_col = int(round(center_sample))
        center_row = int(round(center_line))
        half = crop_size // 2

        x_min = center_col - half
        y_min = center_row - half
        x_max = x_min + crop_size
        y_max = y_min + crop_size

        read_x_min = max(0, x_min)
        read_y_min = max(0, y_min)
        read_x_max = min(self.width, x_max)
        read_y_max = min(self.height, y_max)

        read_width = max(0, read_x_max - read_x_min)
        read_height = max(0, read_y_max - read_y_min)
        if read_width <= 0 or read_height <= 0:
            raise ValueError("crop_outside_raster")

        slicer = [slice(None)] * self.data.ndim
        slicer[self.line_axis] = slice(read_y_min, read_y_max)
        slicer[self.sample_axis] = slice(read_x_min, read_x_max)
        data = np.asarray(self.data[tuple(slicer)])
        data = np.moveaxis(data, [self.line_axis, self.sample_axis, self.band_axis], [0, 1, 2])

        crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        paste_x = read_x_min - x_min
        paste_y = read_y_min - y_min
        crop[paste_y : paste_y + read_height, paste_x : paste_x + read_width, :] = data
        return crop


def prepare_best_interp(best_interp_path: Path) -> pd.DataFrame:
    df = pd.read_csv(best_interp_path)
    for column in [
        "site",
        "drive",
        "pose",
        "sclk",
        "map_pixel_line",
        "map_pixel_sample",
        "landing_x",
        "landing_y",
        "landing_z",
        "northing",
        "easting",
        "planetocentric_latitude",
        "planetodetic_latitude",
        "longitude",
        "elevation",
    ]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


SPATIAL_INTERPOLATION_COLUMNS = [
    "map_pixel_line",
    "map_pixel_sample",
    "landing_x",
    "landing_y",
    "landing_z",
    "northing",
    "easting",
    "planetocentric_latitude",
    "planetodetic_latitude",
    "longitude",
    "elevation",
]


def interpolate_near_time_rover_position(
    meta: dict[str, Any],
    best_interp: pd.DataFrame,
    max_near_time_seconds: float,
) -> tuple[pd.Series | None, float | None]:
    site = meta.get("site")
    drive = meta.get("drive")
    pose = meta.get("pose")
    sclk = parse_float(meta.get("sclk_start"))
    if site is None or drive is None or sclk is None or max_near_time_seconds <= 0:
        return None, None

    candidates = best_interp[
        (best_interp["frame"] == "ROVER")
        & (best_interp["site"] == site)
        & (best_interp["sclk"].notna())
    ].sort_values("sclk")
    if candidates.empty:
        return None, None

    before = candidates[candidates["sclk"] <= sclk].tail(1)
    after = candidates[candidates["sclk"] >= sclk].head(1)
    if before.empty or after.empty:
        return None, None

    before_row = before.iloc[0]
    after_row = after.iloc[0]
    nearest_delta = min(
        abs(float(before_row["sclk"]) - sclk),
        abs(float(after_row["sclk"]) - sclk),
    )
    if nearest_delta > max_near_time_seconds:
        return None, None

    bracket_seconds = float(after_row["sclk"]) - float(before_row["sclk"])
    ratio = 0.0 if bracket_seconds <= 0 else (sclk - float(before_row["sclk"])) / bracket_seconds
    row = before_row.copy()
    for column in SPATIAL_INTERPOLATION_COLUMNS:
        before_value = parse_float(before_row.get(column))
        after_value = parse_float(after_row.get(column))
        if before_value is None or after_value is None:
            continue
        row[column] = before_value + ratio * (after_value - before_value)

    before_easting = parse_float(before_row.get("easting"))
    after_easting = parse_float(after_row.get("easting"))
    before_northing = parse_float(before_row.get("northing"))
    after_northing = parse_float(after_row.get("northing"))
    bracket_span_m = None
    if None not in {before_easting, after_easting, before_northing, after_northing}:
        bracket_span_m = math.hypot(
            float(after_easting) - float(before_easting),
            float(after_northing) - float(before_northing),
        )

    row["frame"] = "ROVER_INTERP"
    row["site"] = site
    row["drive"] = drive
    row["pose"] = pose if pose is not None else -1
    row["sclk"] = sclk
    row["_nearest_rover_sclk_delta_seconds"] = nearest_delta
    row["_position_uncertainty_m"] = bracket_span_m
    row["_before_drive"] = before_row.get("drive")
    row["_after_drive"] = after_row.get("drive")
    return row, bracket_span_m


def match_position(
    meta: dict[str, Any],
    best_interp: pd.DataFrame,
    max_near_time_seconds: float = 0.0,
) -> tuple[pd.Series | None, str, str]:
    site = meta.get("site")
    drive = meta.get("drive")
    pose = meta.get("pose")
    sclk = meta.get("sclk_start")
    if site is None:
        return None, "missing_xml_site", "site_missing_in_xml"

    candidates = best_interp[(best_interp["frame"] == "ROVER") & (best_interp["site"] == site)]
    if drive is not None:
        same_drive = candidates[candidates["drive"] == drive]
        if not same_drive.empty:
            candidates = same_drive
            reason = "site_drive_match_in_best_interp"
            source = "best_interp_rover_site_drive"
        else:
            interpolated, _ = interpolate_near_time_rover_position(
                meta=meta,
                best_interp=best_interp,
                max_near_time_seconds=max_near_time_seconds,
            )
            if interpolated is not None:
                return (
                    interpolated,
                    "best_interp_rover_near_time_interp",
                    "site_drive_missing_near_time_rover_interpolation",
                )
            candidates = best_interp[(best_interp["frame"] == "SITE") & (best_interp["site"] == site)]
            reason = "site_drive_missing_in_best_interp"
            source = "best_interp_site_fallback"
    else:
        candidates = best_interp[(best_interp["frame"] == "SITE") & (best_interp["site"] == site)]
        reason = "drive_missing_in_xml"
        source = "best_interp_site_fallback"

    if candidates.empty:
        return None, "missing_best_interp_match", "no_site_or_drive_match"

    same_pose = candidates[candidates["pose"] == pose] if pose is not None else pd.DataFrame()
    if not same_pose.empty:
        candidates = same_pose
        reason += "_pose_match"

    if sclk is not None and "sclk" in candidates.columns and candidates["sclk"].notna().any():
        deltas = (candidates["sclk"] - sclk).abs()
        row = candidates.loc[deltas.idxmin()]
    else:
        row = candidates.iloc[0]
    return row, source, reason


def write_rows(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_name",
        "image_relpath",
        "xml_name",
        "xml_relpath",
        "crop_id",
        "crop_relpath",
        "crop_exists",
        "crop_size_px",
        "position_precise",
        "localization_precise",
        "position_source",
        "position_reason",
        "loc_site",
        "loc_drive",
        "loc_pose",
        "xml_sclk_start",
        "xml_sclk_stop",
        "xml_sol",
        "xml_start_time",
        "xml_stop_time",
        "xml_logical_id",
        "xml_alternate_id",
        "center_map_pixel_line",
        "center_map_pixel_sample",
        "landing_x",
        "landing_y",
        "landing_z",
        "northing",
        "easting",
        "planetocentric_latitude",
        "planetodetic_latitude",
        "longitude",
        "elevation",
        "matched_frame",
        "matched_site",
        "matched_drive",
        "matched_pose",
        "matched_sclk",
        "sclk_delta_seconds",
        "nearest_rover_sclk_delta_seconds",
        "position_uncertainty_m",
        "overhead_source_raster",
        "overhead_error",
        "navcam_prefix",
        "navcam_product_type",
        "navcam_instrument",
        "navcam_frame_id",
        "navcam_frame_type",
        "navcam_width",
        "navcam_height",
        "navcam_bands",
        "navcam_black_fraction",
        "navcam_mean_intensity",
        "navcam_contrast_std",
        "navcam_instrument_azimuth_rover",
        "navcam_instrument_elevation_rover",
        "navcam_instrument_azimuth_site",
        "navcam_instrument_elevation_site",
        "split",
        "split_group_column",
        "split_group_id",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: Any, digits: int = 3) -> str:
    number = parse_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a Perseverance Navcam RAD dataset by converting PDS IMG files "
            "to PNG and cropping the corresponding orbital map from best_interp.csv."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path, default=None)
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument("--best-interp", type=Path, default=Path("perseverance/1_dataset/mapping/manifests/best_interp.csv"))
    parser.add_argument("--orbital-img", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    parser.add_argument("--orbital-xml", type=Path, default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    parser.add_argument("--output-image-dir", type=Path, default=Path("cache/pds_navcam_rad_png"))
    parser.add_argument("--output-crop-dir", type=Path, default=Path("perseverance/orbit_perseverance/crops/pds_navcam_rad_2048"))
    parser.add_argument("--output-csv", type=Path, default=Path("perseverance/5_particle_filter_transgeo/mapping/pds_dataset/pds_navcam_rad_dataset.csv"))
    parser.add_argument("--product-type", default="RAD")
    parser.add_argument("--prefixes", default="", help="Comma-separated prefixes, e.g. NLG,NLB.")
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument("--crop-format", choices=["png", "jpg"], default="png")
    parser.add_argument("--crop-jpeg-quality", type=int, default=92)
    parser.add_argument("--min-width", type=int, default=224)
    parser.add_argument("--min-height", type=int, default=224)
    parser.add_argument("--min-elevation-site", type=float, default=None)
    parser.add_argument("--max-elevation-site", type=float, default=None)
    parser.add_argument("--azimuth-bin-degrees", type=float, default=0.0)
    parser.add_argument("--max-per-azimuth-bin", type=int, default=0)
    parser.add_argument("--max-black-fraction", type=float, default=1.0)
    parser.add_argument("--min-contrast-std", type=float, default=0.0)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--min-sclk-gap", type=float, default=0.0)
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
        help=(
            "precise keeps only exact ROVER site/drive matches; all also keeps SITE "
            "fallback labels; precise-or-near-time also keeps interpolated rover "
            "matches within --max-near-time-seconds; near-time-only keeps only "
            "those interpolated labels; fallback-only keeps only approximate SITE "
            "fallback labels."
        ),
    )
    parser.add_argument(
        "--max-near-time-seconds",
        type=float,
        default=0.0,
        help="Maximum nearest ROVER timestamp delta used by near-time interpolation.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root_dir = args.root_dir.resolve()
    input_dir = args.input_dir if args.input_dir.is_absolute() else root_dir / args.input_dir
    output_image_dir = args.output_image_dir if args.output_image_dir.is_absolute() else root_dir / args.output_image_dir
    output_crop_dir = args.output_crop_dir if args.output_crop_dir.is_absolute() else root_dir / args.output_crop_dir
    output_csv = args.output_csv if args.output_csv.is_absolute() else root_dir / args.output_csv
    selection_csv = None
    if args.selection_csv is not None:
        selection_csv = args.selection_csv if args.selection_csv.is_absolute() else root_dir / args.selection_csv
    best_interp_path = args.best_interp if args.best_interp.is_absolute() else root_dir / args.best_interp
    orbital_img = args.orbital_img if args.orbital_img.is_absolute() else root_dir / args.orbital_img
    orbital_xml = args.orbital_xml if args.orbital_xml.is_absolute() else root_dir / args.orbital_xml

    prefixes = {prefix.strip().upper() for prefix in args.prefixes.split(",") if prefix.strip()}
    product_type = args.product_type.upper()

    selected_xml_names = None
    if selection_csv is not None:
        selection_df = pd.read_csv(selection_csv)
        selected_xml_names = set(selection_df["xml_name"].astype(str))
    xml_files = sorted(input_dir.glob("*.xml"))
    if selected_xml_names is not None:
        xml_files = [path for path in xml_files if path.name in selected_xml_names]
    best_interp = prepare_best_interp(best_interp_path)
    precise_site_drive_pairs = set()
    if args.position_mode == "precise":
        precise_rows = best_interp[best_interp["frame"] == "ROVER"]
        precise_site_drive_pairs = {
            (int(row.site), int(row.drive))
            for row in precise_rows.itertuples()
            if pd.notna(row.site) and pd.notna(row.drive)
        }
    orbital = PdsRgbRaster(orbital_img, orbital_xml)

    rows: list[dict[str, Any]] = []
    stats = {
        "seen": 0,
        "kept": 0,
        "skip_product": 0,
        "skip_prefix": 0,
        "skip_missing_img": 0,
        "skip_size": 0,
        "skip_position": 0,
        "skip_orientation": 0,
        "skip_azimuth_bin": 0,
        "skip_quality": 0,
        "skip_sclk_gap": 0,
        "errors": 0,
    }
    last_sclk_by_key: dict[tuple[Any, ...], float] = {}
    count_by_azimuth_bin: dict[tuple[Any, ...], int] = {}

    for xml_path in tqdm(xml_files, desc="Build PDS Navcam dataset"):
        if args.max_items and stats["kept"] >= args.max_items:
            break
        stats["seen"] += 1
        try:
            if args.position_mode == "precise":
                site, drive = site_drive_from_name(xml_path.name)
                if site is None or drive is None or (site, drive) not in precise_site_drive_pairs:
                    stats["skip_position"] += 1
                    continue
            meta = parse_navcam_xml(xml_path)
            if str(meta["product_type"]).upper() != product_type:
                stats["skip_product"] += 1
                continue
            if prefixes and meta["prefix"] not in prefixes:
                stats["skip_prefix"] += 1
                continue
            img_path = xml_path.with_suffix(".IMG")
            if not img_path.exists():
                img_path = xml_path.with_suffix(".img")
            if not img_path.exists():
                stats["skip_missing_img"] += 1
                continue
            if meta["width"] < args.min_width or meta["height"] < args.min_height:
                stats["skip_size"] += 1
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
            if args.azimuth_bin_degrees > 0 and args.max_per_azimuth_bin > 0:
                if azimuth_site is None:
                    stats["skip_orientation"] += 1
                    continue
                azimuth_bin = int((azimuth_site % 360.0) // args.azimuth_bin_degrees)
                azimuth_key = (meta["site"], meta["drive"], azimuth_bin)
                previous_count = count_by_azimuth_bin.get(azimuth_key, 0)
                if previous_count >= args.max_per_azimuth_bin:
                    stats["skip_azimuth_bin"] += 1
                    continue
                count_by_azimuth_bin[azimuth_key] = previous_count + 1
            if args.min_sclk_gap > 0 and meta["sclk_start"] is not None:
                key = (meta["prefix"], meta["site"], meta["drive"])
                previous = last_sclk_by_key.get(key)
                if previous is not None and abs(meta["sclk_start"] - previous) < args.min_sclk_gap:
                    stats["skip_sclk_gap"] += 1
                    continue
                last_sclk_by_key[key] = meta["sclk_start"]

            matched, source, reason = match_position(
                meta=meta,
                best_interp=best_interp,
                max_near_time_seconds=args.max_near_time_seconds,
            )
            if matched is None:
                stats["skip_position"] += 1
                continue
            precise = "1" if source == "best_interp_rover_site_drive" else "0"
            near_time = source == "best_interp_rover_near_time_interp"
            if args.position_mode == "precise" and precise != "1":
                stats["skip_position"] += 1
                continue
            if args.position_mode == "precise-or-near-time" and precise != "1" and not near_time:
                stats["skip_position"] += 1
                continue
            if args.position_mode == "near-time-only" and not near_time:
                stats["skip_position"] += 1
                continue
            if args.position_mode == "fallback-only" and precise == "1":
                stats["skip_position"] += 1
                continue

            center_line = parse_float(matched.get("map_pixel_line"))
            center_sample = parse_float(matched.get("map_pixel_sample"))
            if center_line is None or center_sample is None:
                stats["skip_position"] += 1
                continue

            png_name = f"{xml_path.stem}.png"
            png_path = output_image_dir / png_name
            if args.overwrite or not png_path.exists():
                image_meta = convert_pds_to_png(
                    img_path,
                    xml_path,
                    png_path,
                    args.low_percentile,
                    args.high_percentile,
                )
            else:
                image_meta = read_png_quality_metrics(png_path)
            if image_meta["black_fraction"] > args.max_black_fraction:
                stats["skip_quality"] += 1
                continue
            if image_meta["contrast_std"] < args.min_contrast_std:
                stats["skip_quality"] += 1
                continue

            crop_id = (
                f"pds_site_{int(matched['site'])}_drive_{int(matched['drive'])}_"
                f"pose_{int(matched['pose'])}_l{int(round(center_line * 100))}_"
                f"s{int(round(center_sample * 100))}"
            )
            crop_ext = "jpg" if args.crop_format == "jpg" else "png"
            crop_name = f"{safe_name(crop_id)}_crop{args.crop_size}.{crop_ext}"
            crop_path = output_crop_dir / crop_name
            overhead_error = ""
            crop_exists = "1"
            if args.overwrite or not crop_path.exists():
                try:
                    crop = orbital.read_crop(center_sample, center_line, args.crop_size)
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop_image = Image.fromarray(crop, mode="RGB")
                    if args.crop_format == "jpg":
                        crop_image.save(
                            crop_path,
                            quality=args.crop_jpeg_quality,
                            optimize=True,
                        )
                    else:
                        crop_image.save(crop_path)
                except ValueError as exc:
                    overhead_error = str(exc)
                    crop_exists = "0"

            matched_sclk = parse_float(matched.get("sclk"))
            sclk_delta = ""
            if matched_sclk is not None and meta["sclk_start"] is not None:
                sclk_delta = f"{abs(meta['sclk_start'] - matched_sclk):.3f}"
            nearest_rover_delta = parse_float(matched.get("_nearest_rover_sclk_delta_seconds"))
            position_uncertainty_m = parse_float(matched.get("_position_uncertainty_m"))

            row = {
                "image_name": png_path.name,
                "image_relpath": relative_to_root(png_path, root_dir),
                "xml_name": xml_path.name,
                "xml_relpath": relative_to_root(xml_path, root_dir),
                "crop_id": crop_id,
                "crop_relpath": relative_to_root(crop_path, root_dir),
                "crop_exists": crop_exists,
                "crop_size_px": args.crop_size,
                "position_precise": precise,
                "localization_precise": precise,
                "position_source": source,
                "position_reason": reason,
                "loc_site": meta["site"],
                "loc_drive": meta["drive"],
                "loc_pose": meta["pose"],
                "xml_sclk_start": meta["sclk_start"],
                "xml_sclk_stop": meta["sclk_stop"],
                "xml_sol": meta["sol"],
                "xml_start_time": meta["start_time"],
                "xml_stop_time": meta["stop_time"],
                "xml_logical_id": meta["logical_id"],
                "xml_alternate_id": meta["alternate_id"],
                "center_map_pixel_line": format_number(center_line),
                "center_map_pixel_sample": format_number(center_sample),
                "landing_x": format_number(matched.get("landing_x")),
                "landing_y": format_number(matched.get("landing_y")),
                "landing_z": format_number(matched.get("landing_z")),
                "northing": format_number(matched.get("northing")),
                "easting": format_number(matched.get("easting")),
                "planetocentric_latitude": format_number(matched.get("planetocentric_latitude"), 9),
                "planetodetic_latitude": format_number(matched.get("planetodetic_latitude"), 9),
                "longitude": format_number(matched.get("longitude"), 9),
                "elevation": format_number(matched.get("elevation")),
                "matched_frame": matched.get("frame"),
                "matched_site": format_number(matched.get("site"), 0),
                "matched_drive": format_number(matched.get("drive"), 0),
                "matched_pose": format_number(matched.get("pose"), 0),
                "matched_sclk": format_number(matched_sclk),
                "sclk_delta_seconds": sclk_delta,
                "nearest_rover_sclk_delta_seconds": format_number(nearest_rover_delta),
                "position_uncertainty_m": format_number(position_uncertainty_m),
                "overhead_source_raster": relative_to_root(orbital_img, root_dir),
                "overhead_error": overhead_error,
                "navcam_prefix": meta["prefix"],
                "navcam_product_type": meta["product_type"],
                "navcam_instrument": meta["instrument_name"],
                "navcam_frame_id": meta["frame_id"],
                "navcam_frame_type": meta["frame_type_name"],
                "navcam_width": meta["width"],
                "navcam_height": meta["height"],
                "navcam_bands": meta["bands"],
                "navcam_black_fraction": format_number(image_meta["black_fraction"], 6),
                "navcam_mean_intensity": format_number(image_meta["mean_intensity"]),
                "navcam_contrast_std": format_number(image_meta["contrast_std"]),
                "navcam_instrument_azimuth_rover": format_number(meta["instrument_azimuth_rover"]),
                "navcam_instrument_elevation_rover": format_number(meta["instrument_elevation_rover"]),
                "navcam_instrument_azimuth_site": format_number(meta["instrument_azimuth_site"]),
                "navcam_instrument_elevation_site": format_number(meta["instrument_elevation_site"]),
                "split": "pds_navcam",
                "split_group_column": "loc_site",
                "split_group_id": meta["site"],
            }
            rows.append(row)
            stats["kept"] += 1
        except Exception as exc:
            stats["errors"] += 1
            if stats["errors"] <= 10:
                print(f"Errore su {xml_path.name}: {exc}")

    write_rows(rows, output_csv)
    print(f"Input XML: {len(xml_files)}")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Output CSV: {output_csv}")
    print(f"Output immagini: {output_image_dir}")
    print(f"Output crop: {output_crop_dir}")


if __name__ == "__main__":
    main()
