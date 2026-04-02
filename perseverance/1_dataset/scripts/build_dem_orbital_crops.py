from __future__ import annotations

import argparse
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


PDS_NS = {"p": "http://pds.nasa.gov/pds4/pds/v1"}


PDS_DTYPE_MAP = {
    "UnsignedByte": np.uint8,
    "SignedByte": np.int8,
    "UnsignedLSB2": "<u2",
    "UnsignedMSB2": ">u2",
    "SignedLSB2": "<i2",
    "SignedMSB2": ">i2",
    "UnsignedLSB4": "<u4",
    "UnsignedMSB4": ">u4",
    "SignedLSB4": "<i4",
    "SignedMSB4": ">i4",
    "IEEE754LSBSingle": "<f4",
    "IEEE754MSBSingle": ">f4",
    "IEEE754LSBDouble": "<f8",
    "IEEE754MSBDouble": ">f8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate DEM-derived orbital crops, such as hillshade or normalized "
            "elevation, and write split CSVs compatible with the existing training scripts."
        )
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument(
        "--dem-raster",
        type=Path,
        required=True,
        help="DEM/DTM raster. GeoTIFF is supported via rasterio; PDS IMG needs --dem-label.",
    )
    parser.add_argument(
        "--dem-label",
        type=Path,
        default=None,
        help="PDS4 XML label for raw IMG DEM rasters.",
    )
    parser.add_argument("--root-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/dem_hillshade_2048"),
    )
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument(
        "--mode",
        choices=["hillshade", "elevation", "slope", "hillshade_elevation"],
        default="hillshade",
    )
    parser.add_argument(
        "--line-column",
        default="dem_pixel_line",
        help="CSV column used as DEM crop center line. Falls back to center_map_pixel_line if missing.",
    )
    parser.add_argument(
        "--sample-column",
        default="dem_pixel_sample",
        help="CSV column used as DEM crop center sample. Falls back to center_map_pixel_sample if missing.",
    )
    parser.add_argument(
        "--map-fallback-scale",
        type=float,
        default=1.0,
        help="Scale applied when falling back from map pixel centers to DEM pixel centers.",
    )
    parser.add_argument(
        "--path-column",
        default="crop_relpath",
        help="Output CSV image path column to replace, usually crop_relpath or cache_relpath.",
    )
    parser.add_argument(
        "--id-column",
        default="crop_id",
        help="Column used to name crops. If missing, row index is used.",
    )
    parser.add_argument("--meters-per-pixel", type=float, default=0.25)
    parser.add_argument("--azimuth", type=float, default=315.0)
    parser.add_argument("--altitude", type=float, default=45.0)
    parser.add_argument(
        "--percentile-low",
        type=float,
        default=2.0,
        help="Low percentile for per-crop elevation normalization.",
    )
    parser.add_argument(
        "--percentile-high",
        type=float,
        default=98.0,
        help="High percentile for per-crop elevation normalization.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return path.resolve().relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def parse_float(value: str | None) -> float | None:
    try:
        number = float(value) if value not in (None, "") else float("nan")
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def parse_pds_raster_label(label_path: Path) -> tuple[int, int, int, np.dtype]:
    root = ET.parse(label_path).getroot()
    array = root.find(".//p:Array_2D_Image", PDS_NS)
    bands = 1
    if array is None:
        array = root.find(".//p:Array_3D_Image", PDS_NS)
    if array is None:
        raise RuntimeError(f"No Array_2D_Image or Array_3D_Image found in {label_path}")

    offset = int(array.findtext("p:offset", namespaces=PDS_NS) or "0")
    data_type = array.findtext("p:Element_Array/p:data_type", namespaces=PDS_NS) or ""
    dtype = PDS_DTYPE_MAP.get(data_type)
    if dtype is None:
        raise RuntimeError(f"Unsupported PDS data_type={data_type}")

    axes = {
        axis.findtext("p:axis_name", namespaces=PDS_NS): int(
            axis.findtext("p:elements", namespaces=PDS_NS) or "0"
        )
        for axis in array.findall("p:Axis_Array", PDS_NS)
    }
    width = axes.get("Sample", 0)
    height = axes.get("Line", 0)
    bands = axes.get("Band", bands)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid raster shape: width={width}, height={height}")
    return offset, width, height, np.dtype(dtype)


class DemRaster:
    def __init__(self, raster_path: Path, label_path: Path | None = None):
        self.raster_path = raster_path
        self.dataset = None
        self.data = None

        if raster_path.suffix.lower() in {".tif", ".tiff"}:
            try:
                import rasterio  # noqa: PLC0415
            except ImportError as exc:
                raise RuntimeError("GeoTIFF DEM support requires rasterio.") from exc
            self.dataset = rasterio.open(raster_path)
            self.height = self.dataset.height
            self.width = self.dataset.width
            self.nodata = self.dataset.nodata
            return

        if label_path is None:
            raise ValueError("Raw PDS DEM rasters require --dem-label.")

        offset, width, height, dtype = parse_pds_raster_label(label_path)
        self.width = width
        self.height = height
        self.nodata = None
        self.data = np.memmap(
            raster_path,
            dtype=dtype,
            mode="r",
            offset=offset,
            shape=(height, width),
        )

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

        crop = np.full((crop_size, crop_size), np.nan, dtype=np.float32)
        paste_x = read_x_min - x_min
        paste_y = read_y_min - y_min

        if self.dataset is not None:
            window = ((read_y_min, read_y_max), (read_x_min, read_x_max))
            data = self.dataset.read(1, window=window).astype(np.float32)
        else:
            data = np.asarray(
                self.data[read_y_min:read_y_max, read_x_min:read_x_max],
                dtype=np.float32,
            )

        if self.nodata is not None:
            data[data == self.nodata] = np.nan
        crop[paste_y : paste_y + read_height, paste_x : paste_x + read_width] = data
        return crop


def fill_nan_with_median(values: np.ndarray) -> np.ndarray:
    filled = values.astype(np.float32, copy=True)
    valid = np.isfinite(filled)
    if not valid.any():
        return np.zeros_like(filled, dtype=np.float32)
    median = float(np.nanmedian(filled))
    filled[~valid] = median
    return filled


def normalize_to_uint8(values: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    filled = fill_nan_with_median(values)
    valid = np.isfinite(values)
    reference = values[valid] if valid.any() else filled.reshape(-1)
    low = float(np.percentile(reference, p_low))
    high = float(np.percentile(reference, p_high))
    if high <= low:
        high = low + 1.0
    scaled = (filled - low) / (high - low)
    return (np.clip(scaled, 0.0, 1.0) * 255.0).astype(np.uint8)


def hillshade(values: np.ndarray, meters_per_pixel: float, azimuth: float, altitude: float) -> np.ndarray:
    elevation = fill_nan_with_median(values)
    grad_y, grad_x = np.gradient(elevation, meters_per_pixel, meters_per_pixel)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(grad_x * grad_x + grad_y * grad_y))
    aspect = np.arctan2(-grad_x, grad_y)

    azimuth_rad = np.deg2rad(360.0 - azimuth + 90.0)
    altitude_rad = np.deg2rad(altitude)
    shaded = (
        np.sin(altitude_rad) * np.sin(slope)
        + np.cos(altitude_rad) * np.cos(slope) * np.cos(azimuth_rad - aspect)
    )
    return (np.clip(shaded, 0.0, 1.0) * 255.0).astype(np.uint8)


def slope_map(values: np.ndarray, meters_per_pixel: float) -> np.ndarray:
    elevation = fill_nan_with_median(values)
    grad_y, grad_x = np.gradient(elevation, meters_per_pixel, meters_per_pixel)
    slope = np.sqrt(grad_x * grad_x + grad_y * grad_y)
    return normalize_to_uint8(slope, 2.0, 98.0)


def render_dem_crop(values: np.ndarray, args: argparse.Namespace) -> Image.Image:
    if args.mode == "hillshade":
        image = hillshade(values, args.meters_per_pixel, args.azimuth, args.altitude)
        return Image.fromarray(np.stack([image, image, image], axis=-1), mode="RGB")

    if args.mode == "elevation":
        image = normalize_to_uint8(values, args.percentile_low, args.percentile_high)
        return Image.fromarray(np.stack([image, image, image], axis=-1), mode="RGB")

    if args.mode == "slope":
        image = slope_map(values, args.meters_per_pixel)
        return Image.fromarray(np.stack([image, image, image], axis=-1), mode="RGB")

    shade = hillshade(values, args.meters_per_pixel, args.azimuth, args.altitude)
    elev = normalize_to_uint8(values, args.percentile_low, args.percentile_high)
    slope = slope_map(values, args.meters_per_pixel)
    return Image.fromarray(np.stack([shade, elev, slope], axis=-1), mode="RGB")


def read_rows(csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV: {csv_path}")
        return list(reader), list(reader.fieldnames)


def write_rows(rows: list[dict[str, str]], fieldnames: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def get_center(
    row: dict[str, str],
    line_column: str,
    sample_column: str,
    map_fallback_scale: float,
) -> tuple[float | None, float | None, str]:
    line = parse_float(row.get(line_column))
    sample = parse_float(row.get(sample_column))
    source = "dem"
    if line is None or sample is None:
        line = parse_float(row.get("center_map_pixel_line"))
        sample = parse_float(row.get("center_map_pixel_sample"))
        source = "map_fallback"
        if line is not None:
            line *= map_fallback_scale
        if sample is not None:
            sample *= map_fallback_scale
    return line, sample, source


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    input_csv = (root_dir / args.input_csv).resolve()
    output_csv = (root_dir / args.output_csv).resolve()
    output_dir = (root_dir / args.output_dir).resolve()
    dem_raster_path = (root_dir / args.dem_raster).resolve()
    dem_label_path = (root_dir / args.dem_label).resolve() if args.dem_label else None

    rows, fieldnames = read_rows(input_csv)
    output_dir.mkdir(parents=True, exist_ok=True)
    dem = DemRaster(dem_raster_path, dem_label_path)

    extra_fields = [
        "crop_exists",
        "crop_size_px",
        "dem_crop_relpath",
        "dem_source_raster",
        "dem_render_mode",
        "dem_center_source",
        "dem_crop_error",
    ]
    output_fieldnames = list(fieldnames)
    for field in extra_fields:
        if field not in output_fieldnames:
            output_fieldnames.append(field)

    created = 0
    skipped_existing = 0
    skipped_error = 0
    output_rows: list[dict[str, str]] = []

    for index, row in enumerate(tqdm(rows, desc="Build DEM crops")):
        output_row = dict(row)
        line, sample, center_source = get_center(
            row,
            args.line_column,
            args.sample_column,
            args.map_fallback_scale,
        )

        if line is None or sample is None:
            output_row["dem_crop_error"] = "missing_center"
            skipped_error += 1
            output_rows.append(output_row)
            continue

        crop_id = row.get(args.id_column) or f"row_{index:06d}"
        crop_name = f"{safe_name(crop_id)}_{args.mode}_crop{args.crop_size}.png"
        crop_path = output_dir / crop_name

        try:
            if crop_path.exists() and not args.overwrite:
                skipped_existing += 1
            else:
                dem_crop = dem.read_crop(sample, line, args.crop_size)
                render_dem_crop(dem_crop, args).save(crop_path)
                created += 1
            relpath = relative_to_root(crop_path, root_dir)
            output_row[args.path_column] = relpath
            output_row["crop_exists"] = "1"
            output_row["crop_size_px"] = str(args.crop_size)
            output_row["dem_crop_relpath"] = relpath
            output_row["dem_source_raster"] = relative_to_root(dem_raster_path, root_dir)
            output_row["dem_render_mode"] = args.mode
            output_row["dem_center_source"] = center_source
            output_row["dem_crop_error"] = ""
        except Exception as exc:  # noqa: BLE001
            output_row["dem_crop_error"] = str(exc)
            skipped_error += 1

        output_rows.append(output_row)

    write_rows(output_rows, output_fieldnames, output_csv)
    print(f"Input rows: {len(rows)}")
    print(f"Created crops: {created}")
    print(f"Skipped existing crops: {skipped_existing}")
    print(f"Rows with errors: {skipped_error}")
    print(f"Output CSV: {output_csv}")


if __name__ == "__main__":
    main()
