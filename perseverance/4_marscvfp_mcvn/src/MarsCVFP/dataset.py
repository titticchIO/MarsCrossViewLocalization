from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF


class ORRMCVLDDataset(Dataset):
    def __init__(
        self,
        csv_path: Path | str,
        image_size: int = 400,
        train: bool = True,
        augmentation_preset: str = "safe",
        use_multicrop: bool = False,
        global_crops: int = 2,
        local_crops: int = 6,
    ) -> None:
        self.csv_path = Path(csv_path)
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            self.rows = list(csv.DictReader(handle))
        self.root = Path(".").resolve()
        self.train = train
        self.use_multicrop = bool(train and use_multicrop)
        self.global_crops = max(0, int(global_crops))
        self.local_crops = max(0, int(local_crops))
        self.image_size = int(image_size)
        self.augmentation_preset = augmentation_preset
        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        if train and augmentation_preset == "safe":
            self.crop_scale = (0.90, 1.0)
            self.crop_ratio = (0.98, 1.02)
            self.rotation_degrees = 0.0
            self.color_jitter = transforms.ColorJitter(brightness=0.15, contrast=0.15)
            self.erase_p = 0.0
        elif train and augmentation_preset == "paper":
            self.crop_scale = (0.80, 1.0)
            self.crop_ratio = (0.95, 1.05)
            self.rotation_degrees = 180.0
            self.color_jitter = transforms.ColorJitter(brightness=0.25, contrast=0.25)
            self.erase_p = 0.35
        elif train and augmentation_preset == "none":
            self.crop_scale = None
            self.crop_ratio = None
            self.rotation_degrees = 0.0
            self.color_jitter = None
            self.erase_p = 0.0
        elif train:
            raise ValueError("augmentation_preset must be one of: safe, paper, none")
        else:
            self.crop_scale = None
            self.crop_ratio = None
            self.rotation_degrees = 0.0
            self.color_jitter = None
            self.erase_p = 0.0
        self.global_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.50, 1.0), ratio=(0.90, 1.10)),
                transforms.ColorJitter(brightness=0.25, contrast=0.25),
                transforms.ToTensor(),
                self.normalize,
            ]
        )
        self.local_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.18, 0.50), ratio=(0.75, 1.33)),
                transforms.ColorJitter(brightness=0.30, contrast=0.30),
                transforms.ToTensor(),
                self.normalize,
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve(self, path_text: str) -> Path:
        path = Path(path_text)
        return path if path.is_absolute() else self.root / path

    def _open_rgb(self, path_text: str) -> Image.Image:
        return Image.open(self._resolve(path_text)).convert("RGB")

    def _open_mask(self, path_text: str) -> Image.Image:
        return Image.open(self._resolve(path_text)).convert("L")

    def _sample_geometry(self, image: Image.Image) -> tuple[int, int, int, int, float]:
        if self.train and self.crop_scale is not None and self.crop_ratio is not None:
            top, left, height, width = transforms.RandomResizedCrop.get_params(image, self.crop_scale, self.crop_ratio)
        else:
            top, left, height, width = 0, 0, image.height, image.width
        angle = 0.0
        if self.train and self.rotation_degrees > 0:
            angle = transforms.RandomRotation.get_params((-self.rotation_degrees, self.rotation_degrees))
        return top, left, height, width, angle

    def _apply_geometry(self, image: Image.Image, params: tuple[int, int, int, int, float], is_mask: bool = False) -> Image.Image:
        top, left, height, width, angle = params
        interpolation = InterpolationMode.NEAREST if is_mask else InterpolationMode.BILINEAR
        output = TF.resized_crop(
            image,
            top,
            left,
            height,
            width,
            size=[self.image_size, self.image_size],
            interpolation=interpolation,
        )
        if angle:
            output = TF.rotate(output, angle, interpolation=interpolation, fill=0)
        return output

    def _to_image_tensor(self, image: Image.Image) -> torch.Tensor:
        if self.train and self.color_jitter is not None:
            image = self.color_jitter(image)
        return TF.to_tensor(image)

    def _sample_erase_rect(self, height: int, width: int) -> tuple[int, int, int, int] | None:
        if not self.train or self.erase_p <= 0 or random.random() >= self.erase_p:
            return None
        area = height * width
        for _ in range(10):
            target_area = random.uniform(0.02, 0.12) * area
            aspect_ratio = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
            erase_h = int(round(math.sqrt(target_area * aspect_ratio)))
            erase_w = int(round(math.sqrt(target_area / aspect_ratio)))
            if 0 < erase_h < height and 0 < erase_w < width:
                top = random.randint(0, height - erase_h)
                left = random.randint(0, width - erase_w)
                return top, left, erase_h, erase_w
        return None

    def _apply_shared_erasing(self, tensors: list[torch.Tensor], mask: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        rect = self._sample_erase_rect(mask.shape[-2], mask.shape[-1])
        if rect is None:
            return tensors, mask
        top, left, height, width = rect
        tensors = [tensor.clone() for tensor in tensors]
        mask = mask.clone()
        for tensor in tensors:
            tensor[:, top : top + height, left : left + width] = 0.0
        mask[:, top : top + height, left : left + width] = 0.0
        return tensors, mask

    def _load_aligned_sample(
        self,
        rover_path: str,
        positive_path: str,
        negative_paths: list[str],
        mask_path: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rover_image = self._open_rgb(rover_path)
        positive_image = self._open_rgb(positive_path)
        negative_images = [self._open_rgb(path) for path in negative_paths]
        mask_image = self._open_mask(mask_path)
        geometry = self._sample_geometry(rover_image)
        rover_image = self._apply_geometry(rover_image, geometry)
        positive_image = self._apply_geometry(positive_image, geometry)
        negative_images = [self._apply_geometry(image, geometry) for image in negative_images]
        mask_image = self._apply_geometry(mask_image, geometry, is_mask=True)
        image_tensors = [self._to_image_tensor(image) for image in [rover_image, positive_image, *negative_images]]
        mask = (TF.to_tensor(mask_image) > 0.5).float()
        image_tensors, mask = self._apply_shared_erasing(image_tensors, mask)
        image_tensors = [self.normalize(tensor) for tensor in image_tensors]
        rover = image_tensors[0]
        positive = image_tensors[1]
        negatives = torch.stack(image_tensors[2:], dim=0)
        return rover, positive, negatives, mask

    def _load_multicrop(self, path_text: str) -> tuple[torch.Tensor, torch.Tensor]:
        image = self._open_rgb(path_text)
        global_views = [self.global_transform(image) for _ in range(self.global_crops)]
        local_views = [self.local_transform(image) for _ in range(self.local_crops)]
        if not global_views:
            global_views = [self.normalize(TF.to_tensor(TF.resize(image, [self.image_size, self.image_size])))]
        if not local_views:
            local_views = [self.normalize(TF.to_tensor(TF.resize(image, [self.image_size, self.image_size])))]
        return torch.stack(global_views, dim=0), torch.stack(local_views, dim=0)

    @staticmethod
    def _parse_negative_distances(value: str, count: int) -> torch.Tensor:
        distances: list[float] = []
        for item in str(value or "").split("|"):
            if not item:
                continue
            parts = item.split(":")
            if len(parts) != 3:
                continue
            try:
                offset_sample = float(parts[1])
                offset_line = float(parts[2])
            except ValueError:
                continue
            distances.append(math.hypot(offset_sample, offset_line))
        if len(distances) < count:
            distances.extend([1.0] * (count - len(distances)))
        return torch.tensor(distances[:count], dtype=torch.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | float]:
        row = self.rows[index]
        negative_paths = [item for item in row["hirise_negative_paths"].split("|") if item]
        rover, positive, negatives, mask = self._load_aligned_sample(
            row["rover_dom_path"],
            row["hirise_positive_path"],
            negative_paths,
            row["valid_mask_path"],
        )
        sample = {
            "rover": rover,
            "positive": positive,
            "negatives": negatives,
            "mask": mask,
            "negative_distances_m": self._parse_negative_distances(
                row.get("negative_offsets_ratio_sample_line_m", ""),
                negatives.shape[0],
            ),
            "sample_id": row["sample_id"],
            "site": row["site"],
            "drive": row["drive"],
        }
        if self.use_multicrop:
            rover_global, rover_local = self._load_multicrop(row["rover_dom_path"])
            positive_global, positive_local = self._load_multicrop(row["hirise_positive_path"])
            sample.update(
                {
                    "rover_global_views": rover_global,
                    "rover_local_views": rover_local,
                    "positive_global_views": positive_global,
                    "positive_local_views": positive_local,
                }
            )
        return sample
