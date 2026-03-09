from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

try:
    import rasterio
except ImportError:
    rasterio = None

try:
    from osgeo import gdal
except ImportError:
    gdal = None


PROGRESS_EVERY = 100


def print_status(message: str) -> None:
    print(message, flush=True)


def pose_key(row: dict[str, str]) -> str:
    site = row.get("loc_site", "").strip()
    drive = row.get("loc_drive", "").strip()
    pose = row.get("loc_pose", "").strip()
    return f"{site}|{drive}|{pose}"


def pose_id_from_key(key: str) -> str:
    site, drive, pose = key.split("|")
    return f"site_{site}_drive_{drive}_pose_{pose}"


def parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    value = value.strip().strip('"')
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(rows: list[dict[str, str]], output_path: Path, fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def discover_manifest_paths(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob("*.csv") if path.is_file())


class RasterReader:
    def __init__(self, raster_path: Path) -> None:
        self.raster_path = raster_path
        self.backend = ""
        self.dataset: Any = None
        self.width = 0
        self.height = 0

        if rasterio is not None:
            self.dataset = rasterio.open(raster_path)
            self.backend = "rasterio"
            self.width = self.dataset.width
            self.height = self.dataset.height
            return

        if gdal is not None:
            dataset = gdal.Open(str(raster_path))
            if dataset is None:
                raise RuntimeError(f"Impossibile aprire il raster con GDAL: {raster_path}")
            self.dataset = dataset
            self.backend = "gdal"
            self.width = dataset.RasterXSize
            self.height = dataset.RasterYSize
            return

        raise RuntimeError(
            "Nessun backend raster disponibile. Installa rasterio oppure usa il Python di QGIS/GDAL."
        )

    def close(self) -> None:
        if self.backend == "rasterio" and self.dataset is not None:
            self.dataset.close()
        self.dataset = None

    def read_crop(self, center_x: float, center_y: float, crop_size: int) -> np.ndarray:
        if crop_size <= 0:
            raise ValueError("crop_size deve essere positivo")

        center_col = int(round(center_x))
        center_row = int(round(center_y))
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

        if self.backend == "rasterio":
            window = ((read_y_min, read_y_max), (read_x_min, read_x_max))
            data = self.dataset.read(1, window=window)
        else:
            data = self.dataset.ReadAsArray(read_x_min, read_y_min, read_width, read_height)

        crop = np.zeros((crop_size, crop_size), dtype=np.uint8)
        paste_x = read_x_min - x_min
        paste_y = read_y_min - y_min

        crop[paste_y:paste_y + read_height, paste_x:paste_x + read_width] = data.astype(np.uint8)
        return crop


def build_pose_index(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    pose_rows: dict[str, dict[str, str]] = {}
    for row in rows:
        key = pose_key(row)
        if not key or "||" in key or key.startswith("||"):
            continue
        if key not in pose_rows:
            pose_rows[key] = row
    return pose_rows


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description="Estrae crop orbitale per posa e aggiorna i CSV finali con il path overhead."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=workspace_root / "mapping" / "final_splits",
        help="Cartella con i CSV finali gia' separati.",
    )
    parser.add_argument(
        "--raster",
        type=Path,
        default=workspace_root / "visual_orbit" / "msl_orbital_map.img",
        help="Raster orbitale PLACES da cui estrarre i crop.",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=1024,
        help="Dimensione del crop in pixel.",
    )
    parser.add_argument(
        "--crops-dir",
        type=Path,
        default=workspace_root / "visual_orbit" / "crops" / "orbital_map_1024",
        help="Cartella di output per i crop overhead.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace_root / "mapping" / "final_splits_with_overhead",
        help="Cartella in cui salvare i CSV aggiornati con i path overhead.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input_dir.exists():
        raise SystemExit(f"Cartella input non trovata: {args.input_dir}")
    if not args.raster.exists():
        raise SystemExit(f"Raster orbitale non trovato: {args.raster}")

    manifest_paths = discover_manifest_paths(args.input_dir)
    if not manifest_paths:
        raise SystemExit(f"Nessun CSV trovato in: {args.input_dir}")

    print_status(f"CSV trovati: {len(manifest_paths)}")
    all_rows: list[dict[str, str]] = []
    manifest_rows: dict[Path, list[dict[str, str]]] = {}
    for path in manifest_paths:
        rows = read_csv_rows(path)
        manifest_rows[path] = rows
        all_rows.extend(rows)

    pose_rows = build_pose_index(all_rows)
    total_poses = len(pose_rows)
    print_status(f"Pose uniche da processare: {total_poses}")

    crop_dir = args.crops_dir
    crop_dir.mkdir(parents=True, exist_ok=True)

    reader = RasterReader(args.raster)
    print_status(f"Raster aperto con backend: {reader.backend}")
    print_status(f"Dimensioni raster: {reader.width} x {reader.height}")

    pose_to_crop_relpath: dict[str, str] = {}
    failed_poses: dict[str, str] = {}

    try:
        for index, (key, row) in enumerate(sorted(pose_rows.items()), start=1):
            center_y = parse_float(row.get("loc_map_pixel_line"))
            center_x = parse_float(row.get("loc_map_pixel_sample"))
            pose_id = pose_id_from_key(key)

            if center_x is None or center_y is None:
                failed_poses[key] = "missing_map_pixel"
                continue

            crop_filename = f"{pose_id}_crop{args.crop_size}.png"
            crop_path = crop_dir / crop_filename

            try:
                if not crop_path.exists():
                    crop = reader.read_crop(center_x=center_x, center_y=center_y, crop_size=args.crop_size)
                    Image.fromarray(crop, mode="L").save(crop_path)
                pose_to_crop_relpath[key] = crop_path.relative_to(Path(__file__).resolve().parents[1]).as_posix()
            except Exception as exc:
                failed_poses[key] = str(exc)

            if index == 1 or index % PROGRESS_EVERY == 0 or index == total_poses:
                percent = (index / total_poses) * 100 if total_poses else 100.0
                print_status(f"Estrazione crop: {index}/{total_poses} ({percent:.1f}%)")
    finally:
        reader.close()

    print_status(f"Crop creati o riutilizzati: {len(pose_to_crop_relpath)}")
    print_status(f"Pose con errore crop: {len(failed_poses)}")

    for manifest_path, rows in manifest_rows.items():
        if not rows:
            continue

        updated_rows: list[dict[str, str]] = []
        extra_fields = [
            "pose_id",
            "overhead_relpath",
            "overhead_exists",
            "overhead_source_raster",
            "overhead_crop_size_px",
            "overhead_error",
        ]
        fieldnames = list(rows[0].keys())
        for field in extra_fields:
            if field not in fieldnames:
                fieldnames.append(field)

        for row in rows:
            enriched = dict(row)
            key = pose_key(row)
            enriched["pose_id"] = pose_id_from_key(key) if key and "||" not in key else ""
            enriched["overhead_source_raster"] = args.raster.relative_to(Path(__file__).resolve().parents[1]).as_posix()
            enriched["overhead_crop_size_px"] = str(args.crop_size)

            crop_relpath = pose_to_crop_relpath.get(key)
            if crop_relpath:
                enriched["overhead_relpath"] = crop_relpath
                enriched["overhead_exists"] = "1"
                enriched["overhead_error"] = ""
            else:
                enriched["overhead_relpath"] = ""
                enriched["overhead_exists"] = "0"
                enriched["overhead_error"] = failed_poses.get(key, "pose_not_processed")

            updated_rows.append(enriched)

        output_path = args.output_dir / manifest_path.name
        write_csv_rows(updated_rows, output_path, fieldnames)

    print_status(f"CSV aggiornati salvati in: {args.output_dir}")


if __name__ == "__main__":
    main()
