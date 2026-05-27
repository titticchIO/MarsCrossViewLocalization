from __future__ import annotations

import csv
import math
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

Image.MAX_IMAGE_PIXELS = None


def get_transgeo_transform(
    image_size: int = 256,
    is_train: bool = False,
    normalize_imagenet: bool = True,
    augmentation_preset: str = "basic",
    modality: str = "shared",
):
    if augmentation_preset not in {"basic", "pds_light", "pds_strong"}:
        raise ValueError("augmentation_preset must be basic, pds_light or pds_strong")
    if modality not in {"shared", "ground", "aerial"}:
        raise ValueError("modality must be shared, ground or aerial")

    transform_steps = []
    if is_train:
        if augmentation_preset == "basic":
            transform_steps.append(transforms.Resize((image_size, image_size)))
            transform_steps.append(
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10,
                    hue=0.02,
                )
            )
        elif augmentation_preset == "pds_light":
            if modality == "aerial":
                transform_steps.append(
                    transforms.RandomAffine(
                        degrees=10,
                        translate=(0.05, 0.05),
                        scale=(0.95, 1.08),
                        interpolation=InterpolationMode.BILINEAR,
                        fill=(128, 128, 128),
                    )
                )
            transform_steps.append(transforms.Resize((image_size, image_size)))
            transform_steps.extend(
                [
                    transforms.RandomApply(
                        [
                            transforms.ColorJitter(
                                brightness=0.20,
                                contrast=0.25,
                                saturation=0.08,
                                hue=0.02,
                            )
                        ],
                        p=0.80,
                    ),
                    transforms.RandomGrayscale(p=0.08 if modality != "aerial" else 0.04),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
                        p=0.15,
                    ),
                ]
            )
        else:  # pds_strong
            if modality == "aerial":
                transform_steps.append(
                    transforms.RandomAffine(
                        degrees=20,
                        translate=(0.10, 0.10),
                        scale=(0.88, 1.15),
                        shear=(-4, 4),
                        interpolation=InterpolationMode.BILINEAR,
                        fill=(128, 128, 128),
                    )
                )
            transform_steps.append(transforms.Resize((image_size, image_size)))
            if modality == "ground":
                transform_steps.append(
                    transforms.RandomPerspective(distortion_scale=0.12, p=0.25)
                )
            transform_steps.extend(
                [
                    transforms.RandomApply(
                        [
                            transforms.ColorJitter(
                                brightness=0.30,
                                contrast=0.35,
                                saturation=0.12,
                                hue=0.03,
                            )
                        ],
                        p=0.90,
                    ),
                    transforms.RandomGrayscale(p=0.12 if modality != "aerial" else 0.06),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.8))],
                        p=0.25,
                    ),
                ]
            )
    else:
        transform_steps.append(transforms.Resize((image_size, image_size)))

    transform_steps.append(transforms.ToTensor())
    if normalize_imagenet:
        transform_steps.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        )
    if is_train and augmentation_preset == "pds_strong":
        transform_steps.append(
            transforms.RandomErasing(
                p=0.10 if modality == "ground" else 0.05,
                scale=(0.01, 0.05),
                ratio=(0.3, 3.3),
                value="random",
            )
        )
    return transforms.Compose(transform_steps)


# ---------------------------------------------------------------------------
# Multi-patch utilities (ported from Retrieval.dataset_best_retrieval)
# ---------------------------------------------------------------------------

def extract_ground_patches(
    image,
    num_patches=5,
    top_ratio=0.10,
    bottom_ratio=0.95,
    patch_aspect_ratio=1.6,
):
    """Split a wide panoramic mosaic into overlapping vertical patches."""
    if num_patches < 1:
        raise ValueError("num_patches must be >= 1")

    width, height = image.size
    top = int(height * top_ratio)
    bottom = int(height * bottom_ratio)
    top = max(0, min(top, height - 1))
    bottom = max(top + 1, min(bottom, height))

    vertical_crop = image.crop((0, top, width, bottom))
    crop_width, crop_height = vertical_crop.size
    patch_width = int(crop_height * patch_aspect_ratio)
    patch_width = max(1, min(patch_width, crop_width))

    if num_patches == 1 or crop_width == patch_width:
        left_positions = [max(0, (crop_width - patch_width) // 2)] * num_patches
    else:
        max_left = crop_width - patch_width
        left_positions = [
            round(max_left * i / (num_patches - 1))
            for i in range(num_patches)
        ]

    patches = []
    for left in left_positions:
        right = left + patch_width
        patches.append(vertical_crop.crop((left, 0, right, crop_height)))
    return patches


def _float_matches(left, right, tolerance=1e-6):
    return abs(float(left) - float(right)) <= tolerance


def load_ground_patch_manifest(
    ground_patch_manifest,
    num_patches=None,
    top_ratio=None,
    bottom_ratio=None,
    patch_aspect_ratio=None,
):
    """Load pre-computed ground patch manifest CSV."""
    if not ground_patch_manifest:
        return {}

    patch_groups = {}
    with open(ground_patch_manifest, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if num_patches is not None and int(row["num_patches"]) != num_patches:
                continue
            if top_ratio is not None and not _float_matches(row["top_ratio"], top_ratio):
                continue
            if bottom_ratio is not None and not _float_matches(row["bottom_ratio"], bottom_ratio):
                continue
            if patch_aspect_ratio is not None and not _float_matches(
                row["patch_aspect_ratio"], patch_aspect_ratio
            ):
                continue

            patch_relpath = row.get("patch_relpath") or row.get("cache_relpath")
            if not patch_relpath:
                continue

            original_relpath = row["original_relpath"]
            patch_index = int(row["patch_index"])
            patch_groups.setdefault(original_relpath, []).append(
                (patch_index, patch_relpath)
            )

    patch_paths = {}
    for original_relpath, patches in patch_groups.items():
        patches = sorted(patches, key=lambda item: item[0])
        if num_patches is not None and len(patches) != num_patches:
            continue
        patch_paths[original_relpath] = [p for _, p in patches]
    return patch_paths


# ---------------------------------------------------------------------------
# Cache manifest utility
# ---------------------------------------------------------------------------

def _load_cache_manifest(cache_manifest):
    """Map original relpaths to pre-resized cached images."""
    if not cache_manifest:
        return {}
    cache_paths = {}
    with open(cache_manifest, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            cache_paths[row["original_relpath"]] = row["cache_relpath"]
    return cache_paths


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PairCsvDataset(Dataset):
    def __init__(
        self,
        csv_file: str | Path,
        root_dir: str | Path = ".",
        image_size: int = 256,
        is_train: bool = False,
        # Multi-patch ground support
        ground_mode: str = "single",
        num_ground_patches: int = 5,
        ground_patch_top: float = 0.10,
        ground_patch_bottom: float = 0.95,
        ground_patch_aspect_ratio: float = 1.6,
        ground_patch_manifest: str | None = None,
        # Cache manifest for pre-resized images
        cache_manifest: str | None = None,
        augmentation_preset: str = "basic",
    ) -> None:
        self.csv_file = Path(csv_file)
        self.root_dir = Path(root_dir)
        self.data = normalise_pair_dataframe(pd.read_csv(self.csv_file))
        required_columns = {"pair_id", "ground_relpath", "aerial_relpath"}
        missing = required_columns - set(self.data.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {sorted(missing)}")
        self.ground_transform = get_transgeo_transform(
            image_size=image_size,
            is_train=is_train,
            augmentation_preset=augmentation_preset,
            modality="ground",
        )
        self.aerial_transform = get_transgeo_transform(
            image_size=image_size,
            is_train=is_train,
            augmentation_preset=augmentation_preset,
            modality="aerial",
        )

        # Ground mode
        if ground_mode not in {"single", "multipatch"}:
            raise ValueError("ground_mode must be 'single' or 'multipatch'.")
        self.ground_mode = ground_mode
        self.num_ground_patches = num_ground_patches
        self.ground_patch_top = ground_patch_top
        self.ground_patch_bottom = ground_patch_bottom
        self.ground_patch_aspect_ratio = ground_patch_aspect_ratio

        # Pre-computed patch paths
        self.ground_patch_paths = load_ground_patch_manifest(
            ground_patch_manifest=ground_patch_manifest,
            num_patches=num_ground_patches,
            top_ratio=ground_patch_top,
            bottom_ratio=ground_patch_bottom,
            patch_aspect_ratio=ground_patch_aspect_ratio,
        )

        # Cache manifest
        self.cache_paths = _load_cache_manifest(cache_manifest)
        self.hard_negative_multi_column = (
            "hard_negative_crop_relpaths"
            if "hard_negative_crop_relpaths" in self.data.columns
            else None
        )
        self.hard_negative_column = (
            "hard_negative_crop_relpath"
            if "hard_negative_crop_relpath" in self.data.columns
            else None
        )
        self.hard_negative_distance_multi_column = (
            "hard_negative_distances_m"
            if "hard_negative_distances_m" in self.data.columns
            else None
        )
        self.hard_negative_distance_column = (
            "hard_negative_distance_m"
            if "hard_negative_distance_m" in self.data.columns
            else None
        )
        self.local_candidate_relpaths_column = (
            "local_candidate_crop_relpaths"
            if "local_candidate_crop_relpaths" in self.data.columns
            else None
        )
        self.local_candidate_distances_column = (
            "local_candidate_distances_m"
            if "local_candidate_distances_m" in self.data.columns
            else None
        )

    def __len__(self) -> int:
        return len(self.data)

    def _resolve(self, relpath: str) -> Path:
        # Check cache first
        if relpath in self.cache_paths:
            return Path(self.cache_paths[relpath])
        path = Path(relpath)
        if path.is_absolute():
            return path
        return self.root_dir / path

    def _load_ground_tensor(self, relpath: str):
        """Load ground image, returning tensor and path info."""
        if self.ground_mode == "single":
            ground_path = self._resolve(relpath)
            with Image.open(ground_path) as img:
                return self.ground_transform(img.convert("RGB")), str(ground_path)

        # Multi-patch mode
        cached_patch_paths = self.ground_patch_paths.get(relpath)
        if cached_patch_paths:
            patch_tensors = []
            for patch_relpath in cached_patch_paths:
                patch_path = self.root_dir / patch_relpath
                with Image.open(patch_path) as img:
                    patch_tensors.append(self.ground_transform(img.convert("RGB")))
            return torch.stack(patch_tensors, dim=0), "|".join(cached_patch_paths)

        # Extract patches on the fly
        ground_path = self.root_dir / relpath
        with Image.open(ground_path) as img:
            patches = extract_ground_patches(
                image=img.convert("RGB"),
                num_patches=self.num_ground_patches,
                top_ratio=self.ground_patch_top,
                bottom_ratio=self.ground_patch_bottom,
                patch_aspect_ratio=self.ground_patch_aspect_ratio,
            )
        patch_tensors = [self.ground_transform(patch) for patch in patches]
        return torch.stack(patch_tensors, dim=0), str(ground_path)

    @staticmethod
    def _split_relpaths(value) -> list[str]:
        if not isinstance(value, str) or not value.strip():
            return []
        return [part.strip() for part in value.split("|") if part.strip()]

    def _hard_negative_relpaths(self, row) -> list[str]:
        relpaths = []
        if self.hard_negative_multi_column is not None:
            relpaths.extend(self._split_relpaths(row.get(self.hard_negative_multi_column, "")))
        if not relpaths and self.hard_negative_column is not None:
            relpaths.extend(self._split_relpaths(row.get(self.hard_negative_column, "")))
        return relpaths

    @staticmethod
    def _split_floats(value) -> list[float]:
        if not isinstance(value, str) or not value.strip():
            return []
        parsed = []
        for part in value.split("|"):
            part = part.strip()
            if not part:
                continue
            try:
                parsed.append(float(part))
            except ValueError:
                parsed.append(float("nan"))
        return parsed

    def _hard_negative_distances(self, row) -> list[float]:
        distances = []
        if self.hard_negative_distance_multi_column is not None:
            distances.extend(
                self._split_floats(
                    row.get(self.hard_negative_distance_multi_column, "")
                )
            )
        if not distances and self.hard_negative_distance_column is not None:
            try:
                distances.append(float(row.get(self.hard_negative_distance_column)))
            except (TypeError, ValueError):
                distances.append(float("nan"))
        return distances

    def _load_hard_negative_tensors(
        self,
        relpaths: list[str],
        distances_m: list[float],
        reference_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        if not relpaths:
            return (
                torch.zeros((1, *reference_tensor.shape), dtype=reference_tensor.dtype),
                torch.zeros(1, dtype=torch.bool),
                torch.full((1,), float("nan"), dtype=torch.float32),
                "",
            )

        tensors = []
        masks = []
        distances = []
        for index, relpath in enumerate(relpaths):
            hard_negative_path = self._resolve(relpath)
            if hard_negative_path.exists():
                with Image.open(hard_negative_path) as hard_negative_img:
                    tensors.append(
                        self.aerial_transform(hard_negative_img.convert("RGB"))
                    )
                masks.append(True)
            else:
                tensors.append(torch.zeros_like(reference_tensor))
                masks.append(False)
            distances.append(
                distances_m[index] if index < len(distances_m) else float("nan")
            )

        return (
            torch.stack(tensors, dim=0),
            torch.tensor(masks, dtype=torch.bool),
            torch.tensor(distances, dtype=torch.float32),
            "|".join(relpaths),
        )

    def _local_candidate_relpaths(self, row) -> list[str]:
        if self.local_candidate_relpaths_column is None:
            return []
        return self._split_relpaths(row.get(self.local_candidate_relpaths_column, ""))

    def _local_candidate_distances(self, row) -> list[float]:
        if self.local_candidate_distances_column is None:
            return []
        return self._split_floats(row.get(self.local_candidate_distances_column, ""))

    def _load_local_candidate_tensors(
        self,
        relpaths: list[str],
        distances_m: list[float],
        reference_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        if not relpaths:
            return (
                torch.zeros((1, *reference_tensor.shape), dtype=reference_tensor.dtype),
                torch.zeros(1, dtype=torch.bool),
                torch.full((1,), float("nan"), dtype=torch.float32),
                "",
            )

        tensors = []
        masks = []
        distances = []
        for index, relpath in enumerate(relpaths):
            candidate_path = self._resolve(relpath)
            if candidate_path.exists():
                with Image.open(candidate_path) as candidate_img:
                    tensors.append(self.aerial_transform(candidate_img.convert("RGB")))
                masks.append(True)
            else:
                tensors.append(torch.zeros_like(reference_tensor))
                masks.append(False)
            distances.append(
                distances_m[index] if index < len(distances_m) else float("nan")
            )

        return (
            torch.stack(tensors, dim=0),
            torch.tensor(masks, dtype=torch.bool),
            torch.tensor(distances, dtype=torch.float32),
            "|".join(relpaths),
        )

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.data.iloc[index]
        ground, ground_path = self._load_ground_tensor(row["ground_relpath"])
        with Image.open(self._resolve(row["aerial_relpath"])) as aerial_img:
            aerial = self.aerial_transform(aerial_img.convert("RGB"))
        hard_negative, hard_negative_mask, hard_negative_distance_m, hard_negative_relpath = (
            self._load_hard_negative_tensors(
                relpaths=self._hard_negative_relpaths(row),
                distances_m=self._hard_negative_distances(row),
                reference_tensor=aerial,
            )
        )
        local_candidate, local_candidate_mask, local_candidate_distance_m, local_candidate_relpath = (
            self._load_local_candidate_tensors(
                relpaths=self._local_candidate_relpaths(row),
                distances_m=self._local_candidate_distances(row),
                reference_tensor=aerial,
            )
        )
        return {
            "ground": ground,
            "aerial": aerial,
            "hard_negative_aerial": hard_negative,
            "hard_negative_mask": hard_negative_mask,
            "hard_negative_distance_m": hard_negative_distance_m,
            "local_candidate_aerial": local_candidate,
            "local_candidate_mask": local_candidate_mask,
            "local_candidate_distance_m": local_candidate_distance_m,
            "pair_id": str(row["pair_id"]),
            "ground_relpath": row["ground_relpath"],
            "aerial_relpath": row["aerial_relpath"],
            "hard_negative_relpath": hard_negative_relpath,
            "local_candidate_relpath": local_candidate_relpath,
            "center_map_pixel_line": float(row.get("center_map_pixel_line", float("nan"))),
            "center_map_pixel_sample": float(row.get("center_map_pixel_sample", float("nan"))),
        }


def write_pair_manifest(
    pair_roots: list[Path],
    output_csv: Path,
    root_dir: Path,
) -> int:
    rows = []
    for pair_root in pair_roots:
        for ground_path in sorted(pair_root.rglob("*-ground.png")):
            aerial_path = ground_path.with_name(
                ground_path.name.replace("-ground.png", "-aerial.png")
            )
            if not aerial_path.exists():
                continue
            pair_id = ground_path.stem.removesuffix("-ground")
            split = ground_path.parent.name
            rows.append(
                {
                    "pair_id": pair_id,
                    "split": split,
                    "ground_relpath": _relative_to_root(ground_path, root_dir),
                    "aerial_relpath": _relative_to_root(aerial_path, root_dir),
                    "source_root": _relative_to_root(pair_root, root_dir),
                }
            )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "pair_id",
            "split",
            "ground_relpath",
            "aerial_relpath",
            "source_root",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def normalise_pair_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    if "ground_relpath" not in data.columns and "image_relpath" in data.columns:
        data["ground_relpath"] = data["image_relpath"]
    if "aerial_relpath" not in data.columns and "crop_relpath" in data.columns:
        data["aerial_relpath"] = data["crop_relpath"]
    if "pair_id" not in data.columns:
        if "crop_id" in data.columns:
            data["pair_id"] = data["crop_id"].astype(str)
        else:
            data["pair_id"] = [f"pair_{index:06d}" for index in range(len(data))]
    return data


def _relative_to_root(path: Path, root_dir: Path) -> str:
    try:
        return path.resolve().relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()
