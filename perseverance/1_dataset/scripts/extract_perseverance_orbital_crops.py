from __future__ import annotations

import argparse
import csv
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


PROGRESS_EVERY = 50

PDS_NS = {
    "p": "http://pds.nasa.gov/pds4/pds/v1",
    "geom": "http://pds.nasa.gov/pds4/geom/v1",
    "mars2020": "http://pds.nasa.gov/pds4/mission/mars2020/v1",
    "msn": "http://pds.nasa.gov/pds4/msn/v1",
}


def print_status(message: str) -> None:
    print(message, flush=True)


def parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def format_float(value: Optional[float], digits: int = 6) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(rows: list[dict[str, str]], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def relative_to_workspace(path: Path, workspace_root: Path) -> str:
    try:
        return path.relative_to(workspace_root).as_posix()
    except ValueError:
        return path.as_posix()


def parse_raster_label(label_path: Path) -> tuple[int, int, int, int, str]:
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
            f"Raster non supportato: data_type={data_type}, width={width}, height={height}, bands={bands}"
        )
    return offset, width, height, bands, data_type


class PdsRgbRaster:
    def __init__(self, raster_path: Path, label_path: Path) -> None:
        offset, width, height, bands, _ = parse_raster_label(label_path)
        self.raster_path = raster_path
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
        crop[paste_y:paste_y + read_height, paste_x:paste_x + read_width, :] = data
        return crop


def parse_rover_frame(root: ET.Element) -> Optional[tuple[int, int, int]]:
    for indexed in root.findall(".//geom:Coordinate_Space_Indexed", PDS_NS):
        frame_type = indexed.findtext("geom:coordinate_space_frame_type", namespaces=PDS_NS)
        values: dict[str, str] = {}
        for index in indexed.findall("geom:Coordinate_Space_Index", PDS_NS):
            index_id = index.findtext("geom:index_id", namespaces=PDS_NS)
            index_value = index.findtext("geom:index_value_number", namespaces=PDS_NS)
            if index_id and index_value is not None:
                values[index_id] = index_value
        if frame_type == "ROVER_NAV_FRAME" and {"SITE", "DRIVE", "POSE"} <= set(values):
            return int(values["SITE"]), int(values["DRIVE"]), int(values["POSE"])
    return None


def parse_rover_offset(root: ET.Element, frame: tuple[int, int, int]) -> Optional[tuple[float, float, float]]:
    site, drive, pose = frame
    expected_id = f"ROVER_NAV_FRAME_{site}_{drive}_{pose}"
    fallback: Optional[tuple[float, float, float]] = None

    for definition in root.findall(".//geom:Coordinate_Space_Definition", PDS_NS):
        local_id = definition.findtext("p:local_identifier", namespaces=PDS_NS) or ""
        if not local_id.startswith("ROVER_NAV_FRAME_"):
            continue
        offset = definition.find("geom:Vector_Origin_Offset", PDS_NS)
        if offset is None:
            continue
        values = []
        for name in ("x_position", "y_position", "z_position"):
            text = offset.findtext(f"geom:{name}", namespaces=PDS_NS)
            if text is None:
                break
            values.append(float(text))
        if len(values) != 3:
            continue
        parsed = values[0], values[1], values[2]
        if local_id == expected_id:
            return parsed
        if fallback is None:
            fallback = parsed

    return fallback


def parse_rover_xml(xml_path: Path) -> dict[str, object]:
    root = ET.parse(xml_path).getroot()
    frame = parse_rover_frame(root)
    if frame is None:
        raise ValueError("missing_rover_nav_frame")

    offset = parse_rover_offset(root, frame)
    sclk_start = parse_float(
        root.findtext(".//mars2020:spacecraft_clock_start", namespaces=PDS_NS)
        or root.findtext(".//msn:spacecraft_clock_start", namespaces=PDS_NS)
    )
    sclk_stop = parse_float(
        root.findtext(".//mars2020:spacecraft_clock_stop", namespaces=PDS_NS)
        or root.findtext(".//msn:spacecraft_clock_stop", namespaces=PDS_NS)
    )
    sol_text = root.findtext(".//msn:start_sol_number", namespaces=PDS_NS)
    sol = int(sol_text) if sol_text and sol_text.strip().isdigit() else None
    logical_id = root.findtext(".//p:logical_identifier", namespaces=PDS_NS) or ""
    alternate_id = root.findtext(".//p:alternate_id", namespaces=PDS_NS) or ""
    start_time = root.findtext(".//p:start_date_time", namespaces=PDS_NS) or ""
    stop_time = root.findtext(".//p:stop_date_time", namespaces=PDS_NS) or ""

    return {
        "site": frame[0],
        "drive": frame[1],
        "pose": frame[2],
        "offset": offset,
        "sclk_start": sclk_start,
        "sclk_stop": sclk_stop,
        "sol": sol,
        "logical_id": logical_id,
        "alternate_id": alternate_id,
        "start_time": start_time,
        "stop_time": stop_time,
    }


def build_best_interp_indexes(
    rows: list[dict[str, str]],
) -> tuple[dict[tuple[int, int], list[dict[str, str]]], dict[int, dict[str, str]], tuple[np.ndarray, np.ndarray]]:
    rover_by_site_drive: dict[tuple[int, int], list[dict[str, str]]] = defaultdict(list)
    site_rows: dict[int, dict[str, str]] = {}
    affine_rows: list[tuple[float, float, float, float]] = []

    for row in rows:
        frame = row.get("frame", "")
        site = int(row["site"])
        drive = int(row["drive"])
        if frame == "ROVER":
            rover_by_site_drive[(site, drive)].append(row)
        elif frame == "SITE":
            site_rows[site] = row
        landing_x = parse_float(row.get("landing_x"))
        landing_y = parse_float(row.get("landing_y"))
        map_line = parse_float(row.get("map_pixel_line"))
        map_sample = parse_float(row.get("map_pixel_sample"))
        if None not in (landing_x, landing_y, map_line, map_sample):
            affine_rows.append((landing_x, landing_y, map_line, map_sample))

    for candidates in rover_by_site_drive.values():
        candidates.sort(key=lambda row: parse_float(row.get("sclk")) or 0.0)

    if len(affine_rows) < 3:
        raise RuntimeError("Righe insufficienti in best_interp.csv per stimare landing_x/y -> pixel map")

    design = np.array([[1.0, x, y] for x, y, _, _ in affine_rows], dtype=np.float64)
    lines = np.array([line for _, _, line, _ in affine_rows], dtype=np.float64)
    samples = np.array([sample for _, _, _, sample in affine_rows], dtype=np.float64)
    line_coeff = np.linalg.lstsq(design, lines, rcond=None)[0]
    sample_coeff = np.linalg.lstsq(design, samples, rcond=None)[0]
    return rover_by_site_drive, site_rows, (line_coeff, sample_coeff)


def pixel_from_landing_xy(
    landing_x: float,
    landing_y: float,
    affine: tuple[np.ndarray, np.ndarray],
) -> tuple[float, float]:
    vector = np.array([1.0, landing_x, landing_y], dtype=np.float64)
    line = float(vector @ affine[0])
    sample = float(vector @ affine[1])
    return line, sample


def choose_nearest_sclk(candidates: list[dict[str, str]], sclk_start: Optional[float]) -> dict[str, str]:
    if sclk_start is None:
        return candidates[0]
    return min(candidates, key=lambda row: abs((parse_float(row.get("sclk")) or 0.0) - sclk_start))


def localize_image(
    xml_info: dict[str, object],
    rover_by_site_drive: dict[tuple[int, int], list[dict[str, str]]],
    site_rows: dict[int, dict[str, str]],
    affine: tuple[np.ndarray, np.ndarray],
) -> dict[str, object]:
    site = int(xml_info["site"])
    drive = int(xml_info["drive"])
    pose = int(xml_info["pose"])
    sclk_start = xml_info["sclk_start"]
    candidates = rover_by_site_drive.get((site, drive), [])

    if candidates:
        best_row = choose_nearest_sclk(candidates, sclk_start if isinstance(sclk_start, float) else None)
        center_line = parse_float(best_row.get("map_pixel_line"))
        center_sample = parse_float(best_row.get("map_pixel_sample"))
        if center_line is None or center_sample is None:
            raise ValueError("best_interp_rover_missing_map_pixel")
        best_sclk = parse_float(best_row.get("sclk"))
        delta = abs(best_sclk - sclk_start) if best_sclk is not None and isinstance(sclk_start, float) else None
        return {
            "ok": True,
            "position_precise": True,
            "position_source": "best_interp_rover_site_drive",
            "position_reason": "site_drive_match_in_best_interp",
            "center_line": center_line,
            "center_sample": center_sample,
            "landing_x": parse_float(best_row.get("landing_x")),
            "landing_y": parse_float(best_row.get("landing_y")),
            "landing_z": parse_float(best_row.get("landing_z")),
            "northing": parse_float(best_row.get("northing")),
            "easting": parse_float(best_row.get("easting")),
            "planetocentric_latitude": parse_float(best_row.get("planetocentric_latitude")),
            "planetodetic_latitude": parse_float(best_row.get("planetodetic_latitude")),
            "longitude": parse_float(best_row.get("longitude")),
            "elevation": parse_float(best_row.get("elevation")),
            "matched_frame": "ROVER",
            "matched_site": site,
            "matched_drive": drive,
            "matched_pose": int(best_row.get("pose", "-1")),
            "matched_sclk": best_sclk,
            "sclk_delta_seconds": delta,
        }

    site_row = site_rows.get(site)
    offset = xml_info.get("offset")
    if site_row is None:
        raise ValueError("missing_site_in_best_interp")
    if offset is None:
        raise ValueError("missing_rover_offset_in_xml")

    offset_x, offset_y, offset_z = offset  # type: ignore[misc]
    site_x = parse_float(site_row.get("landing_x"))
    site_y = parse_float(site_row.get("landing_y"))
    site_z = parse_float(site_row.get("landing_z"))
    if site_x is None or site_y is None:
        raise ValueError("best_interp_site_missing_landing_xy")

    landing_x = site_x + float(offset_x)
    landing_y = site_y + float(offset_y)
    landing_z = (site_z or 0.0) + float(offset_z)
    center_line, center_sample = pixel_from_landing_xy(landing_x, landing_y, affine)

    return {
        "ok": True,
        "position_precise": False,
        "position_source": "best_interp_site_plus_xml_rover_offset",
        "position_reason": "site_drive_missing_in_best_interp",
        "center_line": center_line,
        "center_sample": center_sample,
        "landing_x": landing_x,
        "landing_y": landing_y,
        "landing_z": landing_z,
        "northing": "",
        "easting": "",
        "planetocentric_latitude": "",
        "planetodetic_latitude": "",
        "longitude": "",
        "elevation": parse_float(site_row.get("elevation")),
        "matched_frame": "SITE",
        "matched_site": site,
        "matched_drive": -1,
        "matched_pose": -1,
        "matched_sclk": parse_float(site_row.get("sclk")),
        "sclk_delta_seconds": "",
    }


def crop_id(site: int, drive: int, pose: int, center_line: float, center_sample: float, source: str) -> str:
    source_key = "precise" if source == "best_interp_rover_site_drive" else "derived"
    line_key = int(round(center_line * 100))
    sample_key = int(round(center_sample * 100))
    return f"site_{site}_drive_{drive}_pose_{pose}_{source_key}_l{line_key}_s{sample_key}"


def discover_image_xml_pairs(rover_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for image_path in sorted(rover_dir.glob("*.png")):
        xml_path = image_path.with_suffix(".xml")
        if xml_path.exists():
            pairs.append((image_path, xml_path))
    return pairs


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[3]  # repo root (dati condivisi)
    parser = argparse.ArgumentParser(
        description="Estrae crop orbitali 2048x2048 per le immagini Perseverance Navcam mosaic."
    )
    parser.add_argument("--rover-dir", type=Path, default=workspace_root / "rover_perseverance")
    parser.add_argument(
        "--best-interp",
        type=Path,
        default=workspace_root / "perseverance/1_dataset/mapping/manifests/best_interp.csv",
    )
    parser.add_argument("--raster", type=Path, default=workspace_root / "perseverance/orbit_perseverance" / "m20_orbital_map.img")
    parser.add_argument("--raster-label", type=Path, default=workspace_root / "perseverance/orbit_perseverance" / "m20_orbital_map.xml")
    parser.add_argument("--crop-size", type=int, default=2048)
    parser.add_argument(
        "--crops-dir",
        type=Path,
        default=workspace_root / "perseverance/orbit_perseverance" / "crops" / "orbital_map_2048",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "mapping" / "manifests" / "perseverance_rover_orbital_2048_manifest.csv",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[3]  # repo root (dati condivisi)

    if not args.rover_dir.exists():
        raise SystemExit(f"Cartella rover non trovata: {args.rover_dir}")
    if not args.best_interp.exists():
        raise SystemExit(f"best_interp.csv non trovato: {args.best_interp}")
    if not args.raster.exists():
        raise SystemExit(f"Raster orbitale non trovato: {args.raster}")
    if not args.raster_label.exists():
        raise SystemExit(f"Label raster orbitale non trovato: {args.raster_label}")

    image_xml_pairs = discover_image_xml_pairs(args.rover_dir)
    if not image_xml_pairs:
        raise SystemExit(f"Nessuna coppia PNG/XML trovata in: {args.rover_dir}")

    best_rows = read_csv_rows(args.best_interp)
    rover_by_site_drive, site_rows, affine = build_best_interp_indexes(best_rows)

    args.crops_dir.mkdir(parents=True, exist_ok=True)
    raster = PdsRgbRaster(args.raster, args.raster_label)
    print_status(f"Coppie PNG/XML trovate: {len(image_xml_pairs)}")
    print_status(f"Raster orbitale: {raster.width} x {raster.height} x {raster.bands}")
    print_status(f"Crop size: {args.crop_size}")

    crop_cache: dict[str, Path] = {}
    manifest_rows: list[dict[str, str]] = []
    precise_count = 0
    fallback_count = 0
    error_count = 0

    for index, (image_path, xml_path) in enumerate(image_xml_pairs, start=1):
        row: dict[str, str] = {
            "image_name": image_path.name,
            "image_relpath": relative_to_workspace(image_path, workspace_root),
            "xml_name": xml_path.name,
            "xml_relpath": relative_to_workspace(xml_path, workspace_root),
            "crop_relpath": "",
            "crop_exists": "0",
            "crop_size_px": str(args.crop_size),
            "position_precise": "0",
            "localization_precise": "0",
            "position_source": "",
            "position_reason": "",
            "overhead_error": "",
        }

        try:
            xml_info = parse_rover_xml(xml_path)
            loc = localize_image(xml_info, rover_by_site_drive, site_rows, affine)
            site = int(xml_info["site"])
            drive = int(xml_info["drive"])
            pose = int(xml_info["pose"])
            center_line = float(loc["center_line"])
            center_sample = float(loc["center_sample"])
            source = str(loc["position_source"])

            cid = crop_id(site, drive, pose, center_line, center_sample, source)
            crop_path = args.crops_dir / f"{cid}_crop{args.crop_size}.png"

            if cid not in crop_cache:
                if args.overwrite or not crop_path.exists():
                    crop = raster.read_crop(center_sample=center_sample, center_line=center_line, crop_size=args.crop_size)
                    Image.fromarray(crop, mode="RGB").save(crop_path, format="PNG", compress_level=6)
                crop_cache[cid] = crop_path

            crop_relpath = relative_to_workspace(crop_cache[cid], workspace_root)
            is_precise = bool(loc["position_precise"])
            precise_count += 1 if is_precise else 0
            fallback_count += 0 if is_precise else 1

            row.update(
                {
                    "crop_relpath": crop_relpath,
                    "crop_exists": "1" if crop_cache[cid].exists() else "0",
                    "crop_id": cid,
                    "loc_site": str(site),
                    "loc_drive": str(drive),
                    "loc_pose": str(pose),
                    "xml_sclk_start": format_float(xml_info["sclk_start"], 3),  # type: ignore[arg-type]
                    "xml_sclk_stop": format_float(xml_info["sclk_stop"], 3),  # type: ignore[arg-type]
                    "xml_sol": "" if xml_info["sol"] is None else str(xml_info["sol"]),
                    "xml_start_time": str(xml_info["start_time"]),
                    "xml_stop_time": str(xml_info["stop_time"]),
                    "xml_logical_id": str(xml_info["logical_id"]),
                    "xml_alternate_id": str(xml_info["alternate_id"]),
                    "position_precise": "1" if is_precise else "0",
                    "localization_precise": "1" if is_precise else "0",
                    "position_source": source,
                    "position_reason": str(loc["position_reason"]),
                    "center_map_pixel_line": format_float(center_line, 3),
                    "center_map_pixel_sample": format_float(center_sample, 3),
                    "landing_x": format_float(loc["landing_x"], 3),  # type: ignore[arg-type]
                    "landing_y": format_float(loc["landing_y"], 3),  # type: ignore[arg-type]
                    "landing_z": format_float(loc["landing_z"], 3),  # type: ignore[arg-type]
                    "northing": format_float(loc["northing"], 3) if isinstance(loc["northing"], float) else "",
                    "easting": format_float(loc["easting"], 3) if isinstance(loc["easting"], float) else "",
                    "planetocentric_latitude": format_float(loc["planetocentric_latitude"], 9)
                    if isinstance(loc["planetocentric_latitude"], float)
                    else "",
                    "planetodetic_latitude": format_float(loc["planetodetic_latitude"], 9)
                    if isinstance(loc["planetodetic_latitude"], float)
                    else "",
                    "longitude": format_float(loc["longitude"], 9) if isinstance(loc["longitude"], float) else "",
                    "elevation": format_float(loc["elevation"], 3) if isinstance(loc["elevation"], float) else "",
                    "matched_frame": str(loc["matched_frame"]),
                    "matched_site": str(loc["matched_site"]),
                    "matched_drive": str(loc["matched_drive"]),
                    "matched_pose": str(loc["matched_pose"]),
                    "matched_sclk": format_float(loc["matched_sclk"], 3)
                    if isinstance(loc["matched_sclk"], float)
                    else "",
                    "sclk_delta_seconds": format_float(loc["sclk_delta_seconds"], 3)
                    if isinstance(loc["sclk_delta_seconds"], float)
                    else "",
                    "overhead_source_raster": relative_to_workspace(args.raster, workspace_root),
                }
            )
        except Exception as exc:
            error_count += 1
            row["overhead_error"] = str(exc)

        manifest_rows.append(row)
        if index == 1 or index % PROGRESS_EVERY == 0 or index == len(image_xml_pairs):
            print_status(
                f"Processate {index}/{len(image_xml_pairs)} immagini; "
                f"crop unici={len(crop_cache)}, precise={precise_count}, fallback={fallback_count}, errori={error_count}"
            )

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
        "overhead_source_raster",
        "overhead_error",
    ]
    write_csv_rows(manifest_rows, args.manifest, fieldnames)
    print_status(f"Manifest salvato in: {args.manifest}")
    print_status(f"Crop unici creati/riutilizzati: {len(crop_cache)}")
    print_status(f"Posizioni precise da best_interp ROVER site+drive: {precise_count}")
    print_status(f"Posizioni fallback SITE+offset XML: {fallback_count}")
    print_status(f"Errori: {error_count}")


if __name__ == "__main__":
    main()
