from __future__ import annotations

import argparse
import csv
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


PDS_NS = {"p": "http://pds.nasa.gov/pds4/pds/v1"}


def parse_raster_label(label_path: Path) -> tuple[int, int, int, int]:
    root = ET.parse(label_path).getroot()
    array = root.find(".//p:Array_3D_Image", PDS_NS)
    if array is None:
        raise RuntimeError(f"Array_3D_Image non trovato in: {label_path}")

    offset = int(array.findtext("p:offset", namespaces=PDS_NS) or "0")
    data_type = array.findtext("p:Element_Array/p:data_type", namespaces=PDS_NS) or ""
    axes = {
        axis.findtext("p:axis_name", namespaces=PDS_NS): int(
            axis.findtext("p:elements", namespaces=PDS_NS) or "0"
        )
        for axis in array.findall("p:Axis_Array", PDS_NS)
    }
    width = axes.get("Sample", 0)
    height = axes.get("Line", 0)
    bands = axes.get("Band", 0)
    if data_type != "UnsignedByte" or width <= 0 or height <= 0 or bands != 3:
        raise RuntimeError(
            f"Raster non supportato: data_type={data_type}, "
            f"width={width}, height={height}, bands={bands}"
        )
    return offset, width, height, bands


class PdsRgbRaster:
    def __init__(self, raster_path: Path, label_path: Path) -> None:
        offset, width, height, bands = parse_raster_label(label_path)
        self.width = width
        self.height = height
        self.bands = bands
        self.data = np.memmap(
            raster_path,
            dtype=np.uint8,
            mode="r",
            offset=offset,
            shape=(bands, height, width),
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

        crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        data = self.data[:, read_y_min:read_y_max, read_x_min:read_x_max]
        data = np.moveaxis(np.asarray(data), 0, -1)

        paste_x = read_x_min - x_min
        paste_y = read_y_min - y_min
        crop[paste_y : paste_y + read_height, paste_x : paste_x + read_width, :] = data
        return crop


def read_csv_rows(csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV vuoto o senza header: {csv_path}")
        return list(reader), list(reader.fieldnames)


def write_csv_rows(rows: list[dict[str, str]], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return path.relative_to(root_dir).as_posix()
    except ValueError:
        return path.as_posix()


def parse_float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def hard_negative_id(base_crop_id: str, index: int, distance_m: float, angle_rad: float) -> str:
    distance_key = int(round(distance_m))
    angle_key = int(round(math.degrees(angle_rad))) % 360
    return f"{base_crop_id}_hardneg_{index:02d}_d{distance_key:04d}_a{angle_key:03d}"


def sample_offset(
    rng: random.Random,
    min_distance_m: float,
    max_distance_m: float,
    meters_per_pixel: float,
) -> tuple[float, float, float, float]:
    distance_m = rng.uniform(min_distance_m, max_distance_m)
    angle_rad = rng.uniform(0.0, 2.0 * math.pi)
    distance_px = distance_m / meters_per_pixel

    # line cresce verso il basso, sample verso destra: per l'hard negative conta la distanza.
    offset_line = math.sin(angle_rad) * distance_px
    offset_sample = math.cos(angle_rad) * distance_px
    return offset_line, offset_sample, distance_m, angle_rad


def parse_distance_bands(value: str | None) -> list[tuple[float, float]]:
    if value is None or not value.strip():
        return []

    bands = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                "--distance-bands must use min:max ranges, for example 10:25,25:50"
            )
        lower, upper = part.split(":", 1)
        min_distance = float(lower)
        max_distance = float(upper)
        if min_distance < 0 or max_distance <= min_distance:
            raise ValueError(f"Invalid distance band: {part}")
        bands.append((min_distance, max_distance))
    if not bands:
        raise ValueError("--distance-bands did not contain any valid band")
    return bands


def build_multi_negative_fields(negatives: list[dict[str, str]]) -> dict[str, str]:
    first = negatives[0]
    fields = dict(first)
    fields.update(
        {
            "hard_negative_count": str(len(negatives)),
            "hard_negative_crop_ids": "|".join(
                negative["hard_negative_crop_id"] for negative in negatives
            ),
            "hard_negative_crop_relpaths": "|".join(
                negative["hard_negative_crop_relpath"] for negative in negatives
            ),
            "hard_negative_distances_m": "|".join(
                negative["hard_negative_distance_m"] for negative in negatives
            ),
            "hard_negative_center_map_pixel_lines": "|".join(
                negative["hard_negative_center_map_pixel_line"] for negative in negatives
            ),
            "hard_negative_center_map_pixel_samples": "|".join(
                negative["hard_negative_center_map_pixel_sample"] for negative in negatives
            ),
            "hard_negative_offset_line_pxs": "|".join(
                negative["hard_negative_offset_line_px"] for negative in negatives
            ),
            "hard_negative_offset_sample_pxs": "|".join(
                negative["hard_negative_offset_sample_px"] for negative in negatives
            ),
        }
    )
    return fields


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate precomputed hard negative orbital crops for Perseverance."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/perseverance_splits/train.csv"),
        help="Input split CSV with positive rover/orbital pairs.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("perseverance/1_dataset/mapping/perseverance_splits/train_hardneg.csv"),
        help="Output CSV with hard negative crop columns.",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("."),
        help="Project root used to write relative paths.",
    )
    parser.add_argument(
        "--raster",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"),
        help="Full orbital PDS IMG raster.",
    )
    parser.add_argument(
        "--raster-label",
        type=Path,
        default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"),
        help="PDS label for the full orbital raster.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("perseverance/orbit_perseverance/crops/hard_negatives_2048"),
        help="Directory where hard negative PNG crops are saved.",
    )
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument(
        "--crop-format",
        choices=["png", "jpg"],
        default="png",
        help="Image format for generated hard-negative crops.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--negatives-per-row", type=int, default=1)
    parser.add_argument(
        "--distance-bands",
        default=None,
        help=(
            "Comma-separated min:max distance bands in meters. When set, the "
            "script writes one CSV row per positive with pipe-separated "
            "hard_negative_crop_relpaths, one crop per band."
        ),
    )
    parser.add_argument("--min-distance-m", type=float, default=100.0)
    parser.add_argument("--max-distance-m", type=float, default=1000.0)
    parser.add_argument(
        "--max-sampling-attempts",
        type=int,
        default=100,
        help="Maximum random offsets tried for each hard negative before skipping it.",
    )
    parser.add_argument(
        "--meters-per-pixel",
        type=float,
        default=0.25,
        help="Orbital map scale. Estimated from manifest as about 0.25 m/px.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--unique-by-crop-id",
        action="store_true",
        help=(
            "Generate/reuse one set of hard negatives per crop_id instead of one "
            "new crop per CSV row. This is much smaller for datasets with many "
            "Navcam observations at the same rover pose."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    input_csv = (root_dir / args.input_csv).resolve()
    output_csv = (root_dir / args.output_csv).resolve()
    output_dir = (root_dir / args.output_dir).resolve()
    raster_path = (root_dir / args.raster).resolve()
    raster_label = (root_dir / args.raster_label).resolve()

    rows, fieldnames = read_csv_rows(input_csv)
    raster = PdsRgbRaster(raster_path, raster_label)
    rng = random.Random(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    distance_bands = parse_distance_bands(args.distance_bands)

    extra_fields = [
        "hard_negative_crop_id",
        "hard_negative_crop_relpath",
        "hard_negative_distance_m",
        "hard_negative_center_map_pixel_line",
        "hard_negative_center_map_pixel_sample",
        "hard_negative_offset_line_px",
        "hard_negative_offset_sample_px",
        "hard_negative_count",
        "hard_negative_crop_ids",
        "hard_negative_crop_relpaths",
        "hard_negative_distances_m",
        "hard_negative_center_map_pixel_lines",
        "hard_negative_center_map_pixel_samples",
        "hard_negative_offset_line_pxs",
        "hard_negative_offset_sample_pxs",
    ]
    output_fieldnames = list(fieldnames)
    for field in extra_fields:
        if field not in output_fieldnames:
            output_fieldnames.append(field)

    generated = 0
    skipped_rows = 0
    output_rows: list[dict[str, str]] = []
    cached_negatives: dict[str, list[dict[str, str]]] = {}
    extension = "jpg" if args.crop_format == "jpg" else "png"

    for row_index, row in enumerate(tqdm(rows, desc="Generate hard negatives")):
        center_line = parse_float(row.get("center_map_pixel_line", ""))
        center_sample = parse_float(row.get("center_map_pixel_sample", ""))
        base_crop_id = row.get("crop_id") or f"row_{row_index:06d}"
        if center_line is None or center_sample is None:
            skipped_rows += 1
            if not distance_bands:
                output_rows.append(row)
            continue

        if args.unique_by_crop_id and base_crop_id in cached_negatives:
            for cached_negative in cached_negatives[base_crop_id]:
                output_row = dict(row)
                output_row.update(cached_negative)
                output_rows.append(output_row)
            continue

        if distance_bands:
            output_row = dict(row)
            generated_for_crop_id = []

            for negative_index, (min_distance_m, max_distance_m) in enumerate(
                distance_bands
            ):
                sampled_negative = None

                for _ in range(args.max_sampling_attempts):
                    offset_line, offset_sample, distance_m, angle_rad = sample_offset(
                        rng=rng,
                        min_distance_m=min_distance_m,
                        max_distance_m=max_distance_m,
                        meters_per_pixel=args.meters_per_pixel,
                    )
                    negative_line = center_line + offset_line
                    negative_sample = center_sample + offset_sample
                    negative_id = hard_negative_id(
                        base_crop_id=base_crop_id,
                        index=negative_index,
                        distance_m=distance_m,
                        angle_rad=angle_rad,
                    )
                    crop_path = (
                        output_dir / f"{negative_id}_crop{args.crop_size}.{extension}"
                    )

                    try:
                        crop = raster.read_crop(
                            center_sample=negative_sample,
                            center_line=negative_line,
                            crop_size=args.crop_size,
                        )
                    except ValueError:
                        continue

                    sampled_negative = (
                        offset_line,
                        offset_sample,
                        distance_m,
                        negative_line,
                        negative_sample,
                        negative_id,
                        crop_path,
                        crop,
                    )
                    break

                if sampled_negative is None:
                    skipped_rows += 1
                    generated_for_crop_id = []
                    break

                (
                    offset_line,
                    offset_sample,
                    distance_m,
                    negative_line,
                    negative_sample,
                    negative_id,
                    crop_path,
                    crop,
                ) = sampled_negative

                if args.overwrite or not crop_path.exists():
                    image = Image.fromarray(crop, mode="RGB")
                    if args.crop_format == "jpg":
                        image.save(crop_path, quality=args.jpeg_quality)
                    else:
                        image.save(crop_path, format="PNG", compress_level=6)
                    generated += 1

                generated_for_crop_id.append(
                    {
                        "hard_negative_crop_id": negative_id,
                        "hard_negative_crop_relpath": relative_to_root(
                            crop_path,
                            root_dir,
                        ),
                        "hard_negative_distance_m": f"{distance_m:.3f}",
                        "hard_negative_center_map_pixel_line": f"{negative_line:.3f}",
                        "hard_negative_center_map_pixel_sample": (
                            f"{negative_sample:.3f}"
                        ),
                        "hard_negative_offset_line_px": f"{offset_line:.3f}",
                        "hard_negative_offset_sample_px": f"{offset_sample:.3f}",
                    }
                )

            if not generated_for_crop_id:
                continue

            negative_fields = build_multi_negative_fields(generated_for_crop_id)
            output_row.update(negative_fields)
            output_rows.append(output_row)
            if args.unique_by_crop_id:
                cached_negatives[base_crop_id] = [negative_fields]
            continue

        generated_for_crop_id: list[dict[str, str]] = []
        for negative_index in range(args.negatives_per_row):
            output_row = dict(row)
            sampled_negative = None

            for _ in range(args.max_sampling_attempts):
                offset_line, offset_sample, distance_m, angle_rad = sample_offset(
                    rng=rng,
                    min_distance_m=args.min_distance_m,
                    max_distance_m=args.max_distance_m,
                    meters_per_pixel=args.meters_per_pixel,
                )
                negative_line = center_line + offset_line
                negative_sample = center_sample + offset_sample
                negative_id = hard_negative_id(
                    base_crop_id=base_crop_id,
                    index=negative_index,
                    distance_m=distance_m,
                    angle_rad=angle_rad,
                )
                crop_path = output_dir / f"{negative_id}_crop{args.crop_size}.{extension}"

                try:
                    crop = raster.read_crop(
                        center_sample=negative_sample,
                        center_line=negative_line,
                        crop_size=args.crop_size,
                    )
                except ValueError:
                    continue

                sampled_negative = (
                    offset_line,
                    offset_sample,
                    distance_m,
                    negative_line,
                    negative_sample,
                    negative_id,
                    crop_path,
                    crop,
                )
                break

            if sampled_negative is None:
                skipped_rows += 1
                output_rows.append(row)
                continue

            (
                offset_line,
                offset_sample,
                distance_m,
                negative_line,
                negative_sample,
                negative_id,
                crop_path,
                crop,
            ) = sampled_negative

            if args.overwrite or not crop_path.exists():
                image = Image.fromarray(crop, mode="RGB")
                if args.crop_format == "jpg":
                    image.save(crop_path, quality=args.jpeg_quality)
                else:
                    image.save(crop_path, format="PNG", compress_level=6)
                generated += 1

            negative_fields = {
                "hard_negative_crop_id": negative_id,
                "hard_negative_crop_relpath": relative_to_root(crop_path, root_dir),
                "hard_negative_distance_m": f"{distance_m:.3f}",
                "hard_negative_center_map_pixel_line": f"{negative_line:.3f}",
                "hard_negative_center_map_pixel_sample": f"{negative_sample:.3f}",
                "hard_negative_offset_line_px": f"{offset_line:.3f}",
                "hard_negative_offset_sample_px": f"{offset_sample:.3f}",
            }
            output_row.update(negative_fields)
            generated_for_crop_id.append(negative_fields)
            output_rows.append(output_row)

        if args.unique_by_crop_id and generated_for_crop_id:
            cached_negatives[base_crop_id] = generated_for_crop_id

    write_csv_rows(output_rows, output_csv, output_fieldnames)
    print(f"Input rows: {len(rows)}")
    print(f"Output rows: {len(output_rows)}")
    print(f"Skipped rows without map center: {skipped_rows}")
    print(f"Hard negative crops generated: {generated}")
    print(f"Unique crop IDs with cached negatives: {len(cached_negatives)}")
    print(f"Output CSV: {output_csv}")
    print(f"Output crops: {output_dir}")


if __name__ == "__main__":
    main()
