from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@dataclass
class RockMaskConfig:
    llmdet_model: str = "iSEE-Laboratory/llmdet_large"
    sam2_model: str = "facebook/sam2-hiera-large"
    prompt: str = "rock ."
    box_threshold: float = 0.2
    text_threshold: float = 0.2
    min_area_fraction: float = 0.0005
    max_area_fraction: float = 0.80
    points_per_side: int = 32
    pred_iou_thresh: float = 0.95
    stability_score_thresh: float = 0.97
    box_nms_thresh: float = 0.95
    crop_n_layers: int = 0


class LLMDetSAM2RockSegmenter:
    """Paper-style rock segmentation: LLMDet boxes followed by SAM2 masks."""

    def __init__(
        self,
        config: RockMaskConfig | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.config = config or RockMaskConfig()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._processor = None
        self._detector = None
        self._sam_predictor = None

    def predict_mask(self, image: Image.Image) -> np.ndarray:
        image_rgb = image.convert("RGB")
        boxes = self.detect_boxes(image_rgb)
        if not boxes:
            return np.zeros((image_rgb.height, image_rgb.width), dtype=np.uint8)
        return self.segment_boxes(image_rgb, boxes)

    def detect_boxes(self, image: Image.Image) -> list[list[float]]:
        self._load_llmdet()
        labels = _prompt_to_labels(self.config.prompt)
        inputs = self._processor(
            images=image,
            text=[labels],
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            outputs = self._detector(**inputs)
        target_sizes = [(image.height, image.width)]
        try:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                threshold=self.config.box_threshold,
                text_threshold=self.config.text_threshold,
                target_sizes=target_sizes,
            )
        except TypeError:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                threshold=self.config.box_threshold,
                target_sizes=target_sizes,
            )
        return [box.tolist() for box in results[0]["boxes"].detach().cpu()]

    def segment_boxes(self, image: Image.Image, boxes: list[list[float]]) -> np.ndarray:
        self._load_sam2_predictor()
        image_np = np.asarray(image.convert("RGB"))
        self._sam_predictor.set_image(image_np)
        masks = []
        for box in boxes:
            box_array = np.asarray(box, dtype=np.float32)
            with torch.inference_mode():
                mask, scores, _ = self._sam_predictor.predict(
                    box=box_array,
                    multimask_output=True,
                )
            best_index = int(np.argmax(scores))
            masks.append(mask[best_index].astype(bool))
        return union_and_filter_masks(masks, image_np.shape[:2], self.config)

    def _load_llmdet(self) -> None:
        if self._detector is not None:
            return
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "LLMDet mask generation requires transformers>=4.55. "
                "Install it with: .\\.conda\\python.exe -m pip install transformers"
            ) from exc
        self._processor = AutoProcessor.from_pretrained(self.config.llmdet_model)
        self._detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.config.llmdet_model
        ).to(self.device)
        self._detector.eval()

    def _load_sam2_predictor(self) -> None:
        if self._sam_predictor is not None:
            return
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise ImportError(
                "SAM2 mask generation requires the sam2 package. "
                "Install it with: .\\.conda\\python.exe -m pip install sam2"
            ) from exc
        self._sam_predictor = SAM2ImagePredictor.from_pretrained(self.config.sam2_model)


class SAM2GridRockSegmenter:
    """Paper baseline: SAM2 automatic masks from a 32x32 point grid."""

    def __init__(
        self,
        config: RockMaskConfig | None = None,
        device: str | torch.device = "auto",
    ) -> None:
        self.config = config or RockMaskConfig()
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self._generator = None

    def predict_mask(self, image: Image.Image) -> np.ndarray:
        self._load_generator()
        image_np = np.asarray(image.convert("RGB"))
        with torch.inference_mode():
            generated = self._generator.generate(image_np)
        masks = [item["segmentation"].astype(bool) for item in generated]
        return union_and_filter_masks(masks, image_np.shape[:2], self.config)

    def _load_generator(self) -> None:
        if self._generator is not None:
            return
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        except ImportError as exc:
            raise ImportError(
                "SAM2 grid mask generation requires the sam2 package. "
                "Install it with: .\\.conda\\python.exe -m pip install sam2"
            ) from exc
        self._generator = SAM2AutomaticMaskGenerator.from_pretrained(
            self.config.sam2_model,
            points_per_side=self.config.points_per_side,
            pred_iou_thresh=self.config.pred_iou_thresh,
            stability_score_thresh=self.config.stability_score_thresh,
            box_nms_thresh=self.config.box_nms_thresh,
            crop_n_layers=self.config.crop_n_layers,
        )


def union_and_filter_masks(
    masks: list[np.ndarray],
    image_shape: tuple[int, int],
    config: RockMaskConfig,
) -> np.ndarray:
    height, width = image_shape
    min_area = config.min_area_fraction * height * width
    max_area = config.max_area_fraction * height * width
    union = np.zeros((height, width), dtype=bool)
    for mask in masks:
        area = float(mask.sum())
        if area < min_area or area > max_area:
            continue
        union |= mask.astype(bool)
    return (union.astype(np.uint8) * 255)


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path)


def _prompt_to_labels(prompt: str) -> list[str]:
    labels = [part.strip() for part in prompt.split(".") if part.strip()]
    return labels or ["rock"]
