from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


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


def iter_named(root: ET.Element, name: str):
    for node in root.iter():
        if local_name(node.tag) == name:
            yield node


def first_text(root: ET.Element, name: str) -> str:
    for node in iter_named(root, name):
        if node.text is not None:
            return node.text.strip()
    return ""


def child_text(node: ET.Element | None, name: str) -> str | None:
    if node is None:
        return None
    for child in list(node):
        if local_name(child.tag) == name and child.text:
            return child.text.strip()
    return None


def parse_array_metadata(root: ET.Element) -> dict[str, Any]:
    array = None
    for name in ("Array_3D_Image", "Array_2D_Image"):
        array = next(iter_named(root, name), None)
        if array is not None:
            break
    if array is None:
        raise ValueError("Array_2D_Image/Array_3D_Image not found")
    offset = int(child_text(array, "offset") or "0")
    element_array = next((child for child in list(array) if local_name(child.tag) == "Element_Array"), None)
    data_type = child_text(element_array, "data_type") or ""
    dtype = DTYPE_MAP.get(data_type)
    if dtype is None:
        raise ValueError(f"Unsupported PDS data_type: {data_type}")
    scaling_factor = float(child_text(element_array, "scaling_factor") or "1.0")
    value_offset = float(child_text(element_array, "value_offset") or "0.0")
    axis_names: list[str] = []
    axis_sizes: list[int] = []
    for axis in [child for child in list(array) if local_name(child.tag) == "Axis_Array"]:
        axis_name = child_text(axis, "axis_name")
        elements = child_text(axis, "elements")
        if axis_name and elements:
            axis_names.append(axis_name)
            axis_sizes.append(int(elements))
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


def parse_pixel_origin(root: ET.Element, width: int, height: int) -> tuple[float, float]:
    origin = next(iter_named(root, "Pixel_Position_Origin"), None)
    if origin is not None:
        line = child_text(origin, "line")
        sample = child_text(origin, "sample")
        if line and sample:
            return float(line) - 1.0, float(sample) - 1.0
    return (height - 1) / 2.0, (width - 1) / 2.0


def parse_pixel_resolution(root: ET.Element, default: float = 0.01) -> float:
    for key in ("pixel_resolution_x", "pixel_resolution"):
        value = first_text(root, key)
        if value:
            return float(value)
    return default


def _axis_indices(meta: dict[str, Any]) -> tuple[int, int, int | None]:
    lower = [name.lower() for name in meta["axis_names"]]
    line_axis = lower.index("line")
    sample_axis = lower.index("sample")
    band_axis = lower.index("band") if "band" in lower else None
    return line_axis, sample_axis, band_axis


def read_centered_product_crop(
    img_path: Path,
    xml_path: Path,
    output_size: int,
    output_mpp: float,
    resample: int = Image.Resampling.BILINEAR,
) -> tuple[np.ndarray, dict[str, Any]]:
    root = ET.parse(xml_path).getroot()
    meta = parse_array_metadata(root)
    source_mpp = parse_pixel_resolution(root)
    center_line, center_sample = parse_pixel_origin(root, meta["width"], meta["height"])
    source_size = max(1, int(round(output_size * output_mpp / source_mpp)))
    half = source_size // 2
    y0 = int(round(center_line)) - half
    x0 = int(round(center_sample)) - half
    y1 = y0 + source_size
    x1 = x0 + source_size
    line_axis, sample_axis, band_axis = _axis_indices(meta)
    data = np.memmap(img_path, dtype=meta["dtype"], mode="r", offset=meta["offset"], shape=tuple(meta["axis_sizes"]))
    slices = [slice(None)] * data.ndim
    slices[line_axis] = slice(max(0, y0), min(meta["height"], y1))
    slices[sample_axis] = slice(max(0, x0), min(meta["width"], x1))
    crop = np.asarray(data[tuple(slices)]).astype(np.float32)
    crop = crop * float(meta["scaling_factor"]) + float(meta["value_offset"])
    if band_axis is not None:
        crop = np.moveaxis(crop, [line_axis, sample_axis, band_axis], [0, 1, 2])
    else:
        crop = np.moveaxis(crop, [line_axis, sample_axis], [0, 1])
    full_shape = (source_size, source_size) if crop.ndim == 2 else (source_size, source_size, crop.shape[2])
    full = np.zeros(full_shape, dtype=np.float32)
    py0 = max(0, -y0)
    px0 = max(0, -x0)
    full[py0 : py0 + crop.shape[0], px0 : px0 + crop.shape[1], ...] = crop
    image = normalize_to_uint8(full)
    if image.ndim == 2:
        pil = Image.fromarray(image, mode="L")
    else:
        pil = Image.fromarray(image[:, :, :3], mode="RGB")
    resized = pil.resize((output_size, output_size), resample)
    return np.asarray(resized), {"source_mpp": source_mpp, "source_size_px": source_size, **meta}


def normalize_to_uint8(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    if array.ndim == 2:
        channels = [array]
    else:
        channels = [array[:, :, idx] for idx in range(array.shape[2])]
    out = []
    for channel in channels:
        finite = np.isfinite(channel)
        if not finite.any():
            out.append(np.zeros(channel.shape, dtype=np.uint8))
            continue
        values = channel[finite]
        lo = float(np.percentile(values, low))
        hi = float(np.percentile(values, high))
        if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
            lo, hi = float(values.min()), float(values.max())
        if hi <= lo:
            out.append(np.zeros(channel.shape, dtype=np.uint8))
            continue
        out.append((np.clip((channel - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8))
    if array.ndim == 2:
        return out[0]
    result = np.stack(out, axis=-1)
    if result.shape[2] == 1:
        result = np.repeat(result, 3, axis=2)
    return result


class PdsRgbRaster:
    def __init__(self, raster_path: Path, label_path: Path) -> None:
        root = ET.parse(label_path).getroot()
        meta = parse_array_metadata(root)
        if meta["data_type"] != "UnsignedByte" or meta["bands"] not in (1, 3):
            raise RuntimeError(f"Unsupported orbital raster: {meta['data_type']} bands={meta['bands']}")
        self.bands = meta["bands"]
        self.width = meta["width"]
        self.height = meta["height"]
        self.data = np.memmap(raster_path, dtype=np.uint8, mode="r", offset=meta["offset"], shape=tuple(meta["axis_sizes"]))
        self.line_axis, self.sample_axis, self.band_axis = _axis_indices(meta)

    def read_crop(self, center_sample: float, center_line: float, crop_size: int) -> np.ndarray:
        center_col = int(round(center_sample))
        center_row = int(round(center_line))
        half = crop_size // 2
        x0, y0 = center_col - half, center_row - half
        x1, y1 = x0 + crop_size, y0 + crop_size
        rx0, ry0 = max(0, x0), max(0, y0)
        rx1, ry1 = min(self.width, x1), min(self.height, y1)
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError("crop_outside_raster")
        slices = [slice(None)] * self.data.ndim
        slices[self.line_axis] = slice(ry0, ry1)
        slices[self.sample_axis] = slice(rx0, rx1)
        data = np.asarray(self.data[tuple(slices)])
        if self.band_axis is not None:
            data = np.moveaxis(data, [self.line_axis, self.sample_axis, self.band_axis], [0, 1, 2])
        else:
            # Single-band (grayscale) orbital basemap, e.g. the Gale HiRISE mosaic.
            data = np.moveaxis(data, [self.line_axis, self.sample_axis], [0, 1])[:, :, None]
        if data.shape[2] == 1:
            data = np.repeat(data, 3, axis=2)
        crop = np.zeros((crop_size, crop_size, 3), dtype=np.uint8)
        crop[ry0 - y0 : ry0 - y0 + data.shape[0], rx0 - x0 : rx0 - x0 + data.shape[1]] = data
        return crop


def read_hirise_crop_upsampled(
    raster: PdsRgbRaster,
    center_sample: float,
    center_line: float,
    output_size: int,
    output_mpp: float,
    source_mpp: float,
) -> np.ndarray:
    source_size = max(1, int(round(output_size * output_mpp / source_mpp)))
    crop = raster.read_crop(center_sample, center_line, source_size)
    return np.asarray(Image.fromarray(crop, mode="RGB").resize((output_size, output_size), Image.Resampling.BICUBIC))
