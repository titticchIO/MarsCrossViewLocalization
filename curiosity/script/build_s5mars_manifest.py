from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

LABEL_PROGRESS_EVERY = 10000
IMAGE_PROGRESS_EVERY = 1000


@dataclass(frozen=True)
class ManifestRow:
    image_id: str
    split_orig: str
    image_name: str
    image_relpath: str
    mask_name: str
    mask_relpath: str
    has_mask: bool
    lbl_name: str
    lbl_relpath: str
    has_lbl: bool


def extract_image_id(filename: str) -> str:
    stem = Path(filename).stem
    if "_" not in stem:
        raise ValueError(f"Nome file inatteso: {filename}")
    return stem.rsplit("_", 1)[0]


def relpath_str(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def print_progress(prefix: str, current: int, total: int) -> None:
    percent = (current / total) * 100 if total else 100.0
    print(f"{prefix}: {current}/{total} ({percent:.1f}%)")


def index_labels(labels_root: Path, workspace_root: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    labels_by_image_id: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    label_paths = sorted(labels_root.rglob("*.LBL"))
    total_labels = len(label_paths)

    print(f"Avvio indicizzazione label da {labels_root}")
    print(f"File .LBL trovati: {total_labels}")

    for index, lbl_path in enumerate(label_paths, start=1):
        image_id = extract_image_id(lbl_path.name)
        if image_id in labels_by_image_id:
            duplicates.setdefault(image_id, [labels_by_image_id[image_id]]).append(lbl_path)
        else:
            labels_by_image_id[image_id] = lbl_path

        if index == 1 or index % LABEL_PROGRESS_EVERY == 0 or index == total_labels:
            print_progress("Indicizzazione label", index, total_labels)

    print(f"Label indicizzati: {len(labels_by_image_id)}")
    if duplicates:
        print(f"Image ID duplicati tra i label: {len(duplicates)}")
        sample_id = next(iter(sorted(duplicates)))
        sample_paths = ", ".join(relpath_str(path, workspace_root) for path in duplicates[sample_id][:3])
        print(f"Esempio duplicato {sample_id}: {sample_paths}")

    return labels_by_image_id, duplicates


def build_rows(
    s5mars_root: Path,
    labels_by_image_id: dict[str, Path],
    workspace_root: Path,
) -> list[ManifestRow]:
    rows: list[ManifestRow] = []

    for split_dir in sorted((s5mars_root / "data").iterdir()):
        if not split_dir.is_dir():
            continue

        images_dir = split_dir / "images"
        masks_dir = split_dir / "masks"
        if not images_dir.exists():
            continue

        image_paths = sorted(path for path in images_dir.glob("*") if path.is_file())
        total_images = len(image_paths)

        print(f"\nSplit {split_dir.name}: avvio indicizzazione immagini")
        print(f"Immagini trovate in {split_dir.name}: {total_images}")

        mask_by_stem = {
            path.stem: path
            for path in sorted(masks_dir.glob("*"))
            if path.is_file()
        }

        for index, image_path in enumerate(image_paths, start=1):
            image_id = extract_image_id(image_path.name)
            image_stem = image_path.stem
            mask_path = mask_by_stem.get(image_stem)
            lbl_path = labels_by_image_id.get(image_id)

            rows.append(
                ManifestRow(
                    image_id=image_id,
                    split_orig=split_dir.name,
                    image_name=image_path.name,
                    image_relpath=relpath_str(image_path, workspace_root),
                    mask_name=mask_path.name if mask_path else "",
                    mask_relpath=relpath_str(mask_path, workspace_root) if mask_path else "",
                    has_mask=mask_path is not None,
                    lbl_name=lbl_path.name if lbl_path else "",
                    lbl_relpath=relpath_str(lbl_path, workspace_root) if lbl_path else "",
                    has_lbl=lbl_path is not None,
                )
            )

            if index == 1 or index % IMAGE_PROGRESS_EVERY == 0 or index == total_images:
                print_progress(f"Indicizzazione immagini {split_dir.name}", index, total_images)

        print(f"Split {split_dir.name} completato: {total_images} immagini")

    return rows


def write_manifest(rows: list[ManifestRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "image_id",
        "split_orig",
        "image_name",
        "image_relpath",
        "mask_name",
        "mask_relpath",
        "has_mask",
        "lbl_name",
        "lbl_relpath",
        "has_lbl",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "image_id": row.image_id,
                    "split_orig": row.split_orig,
                    "image_name": row.image_name,
                    "image_relpath": row.image_relpath,
                    "mask_name": row.mask_name,
                    "mask_relpath": row.mask_relpath,
                    "has_mask": int(row.has_mask),
                    "lbl_name": row.lbl_name,
                    "lbl_relpath": row.lbl_relpath,
                    "has_lbl": int(row.has_lbl),
                }
            )


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    mapping_root = workspace_root / "mapping"

    parser = argparse.ArgumentParser(
        description="Indicizza immagini S5Mars, mask e label MSL in un manifest CSV."
    )
    parser.add_argument(
        "--s5mars-root",
        type=Path,
        default=workspace_root / "s5mars",
        help="Radice del dataset S5Mars locale.",
    )
    parser.add_argument(
        "--labels-root",
        type=Path,
        default=workspace_root / "pds_msl_labels",
        help="Radice dei label .LBL scaricati.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage1.csv",
        help="CSV di output del manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[1]

    if not args.s5mars_root.exists():
        raise SystemExit(f"Dataset S5Mars non trovato: {args.s5mars_root}")
    if not args.labels_root.exists():
        raise SystemExit(f"Cartella label non trovata: {args.labels_root}")

    labels_by_image_id, duplicates = index_labels(args.labels_root, workspace_root)
    rows = build_rows(args.s5mars_root, labels_by_image_id, workspace_root)
    write_manifest(rows, args.output)

    total_rows = len(rows)
    rows_with_masks = sum(row.has_mask for row in rows)
    rows_with_labels = sum(row.has_lbl for row in rows)

    print(f"Immagini indicizzate: {total_rows}")
    print(f"Immagini con mask: {rows_with_masks}")
    print(f"Immagini con label: {rows_with_labels}")
    print(f"Immagini senza label: {total_rows - rows_with_labels}")
    print(f"Manifest salvato in: {args.output}")

    if duplicates:
        print("Attenzione: ci sono image_id duplicati nei label; il manifest usa il primo trovato.")


if __name__ == "__main__":
    main()
