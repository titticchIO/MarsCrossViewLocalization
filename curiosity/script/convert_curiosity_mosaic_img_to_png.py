import argparse
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


PDS_NS = {"pds": "http://pds.nasa.gov/pds4/pds/v1"}


def clean_cell(value):
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return str(value).strip()


def text_of(node, path):
    found = node.find(path, PDS_NS)
    return found.text.strip() if found is not None and found.text is not None else None


def parse_image_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    image = root.find(".//pds:Array_2D_Image", PDS_NS)
    if image is None:
        raise ValueError(f"Array_2D_Image non trovato in {xml_path}")

    offset = int(text_of(image, "pds:offset"))
    data_type = text_of(image, "pds:Element_Array/pds:data_type")
    scaling_factor = float(text_of(image, "pds:Element_Array/pds:scaling_factor") or 1.0)
    value_offset = float(text_of(image, "pds:Element_Array/pds:value_offset") or 0.0)

    axes = {}
    for axis in image.findall("pds:Axis_Array", PDS_NS):
        name = text_of(axis, "pds:axis_name")
        elements = int(text_of(axis, "pds:elements"))
        axes[name.lower()] = elements

    lines = axes.get("line")
    samples = axes.get("sample")
    if lines is None or samples is None:
        raise ValueError(f"Dimensioni Line/Sample non trovate in {xml_path}")

    dtype_map = {
        "SignedMSB2": ">i2",
        "UnsignedMSB2": ">u2",
        "SignedLSB2": "<i2",
        "UnsignedLSB2": "<u2",
        "IEEE754MSBSingle": ">f4",
        "IEEE754LSBSingle": "<f4",
    }
    if data_type not in dtype_map:
        raise ValueError(f"Data type non supportato {data_type} in {xml_path}")

    return {
        "offset": offset,
        "lines": lines,
        "samples": samples,
        "dtype": np.dtype(dtype_map[data_type]),
        "data_type": data_type,
        "scaling_factor": scaling_factor,
        "value_offset": value_offset,
    }


def normalize_to_uint8(array, low_percentile, high_percentile):
    finite = np.isfinite(array)
    if not finite.any():
        return np.zeros(array.shape, dtype=np.uint8)

    values = array[finite]
    lo = np.percentile(values, low_percentile)
    hi = np.percentile(values, high_percentile)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo = float(values.min())
        hi = float(values.max())
    if hi <= lo:
        return np.zeros(array.shape, dtype=np.uint8)

    scaled = (array - lo) / (hi - lo)
    scaled = np.clip(scaled, 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def convert_one(img_path, xml_path, output_path, low_percentile, high_percentile):
    meta = parse_image_xml(xml_path)
    expected = meta["lines"] * meta["samples"]

    with open(img_path, "rb") as handle:
        handle.seek(meta["offset"])
        data = np.fromfile(handle, dtype=meta["dtype"], count=expected)

    if data.size != expected:
        raise ValueError(
            f"Dimensione dati non valida per {img_path}: letti {data.size}, attesi {expected}"
        )

    image = data.reshape(meta["lines"], meta["samples"]).astype(np.float32)
    image = image * meta["scaling_factor"] + meta["value_offset"]
    png = normalize_to_uint8(image, low_percentile, high_percentile)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(png, mode="L").save(output_path)
    return meta


def make_contact_sheet(rows, output_path, root_dir, max_images=30, thumb_width=320):
    selected = rows[:max_images]
    if not selected:
        return

    thumbs = []
    for row in selected:
        path = root_dir / row["png_relpath"]
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / img.width
        thumb_height = max(1, int(img.height * ratio))
        img = img.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (thumb_width, thumb_height + 34), "white")
        canvas.paste(img, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, thumb_height + 4), f"sol {row.get('sol', '')}", fill=(0, 0, 0))
        thumbs.append(canvas)

    cols = 3
    rows_n = int(np.ceil(len(thumbs) / cols))
    cell_w = thumb_width
    cell_h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cols * cell_w, rows_n * cell_h), "white")
    for idx, thumb in enumerate(thumbs):
        x = (idx % cols) * cell_w
        y = (idx // cols) * cell_h
        sheet.paste(thumb, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Converte i mosaici Curiosity PDS .IMG in PNG leggendo metadati da XML."
    )
    parser.add_argument("--manifest", default="curiosity/mapping/curiosity_navcam_mosaic_xilt_cyl_manifest.csv")
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="downloads/pds_curiosity_navcam_mosaic/xilt_cyl_png")
    parser.add_argument("--output-manifest", default="curiosity/mapping/curiosity_navcam_mosaic_xilt_cyl_png_manifest.csv")
    parser.add_argument("--contact-sheet", default="curiosity/mapping/curiosity_navcam_mosaic_xilt_cyl_png_contact_sheet.jpg")
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    input_manifest = root_dir / args.manifest
    output_dir = root_dir / args.output_dir
    output_manifest = root_dir / args.output_manifest

    df = pd.read_csv(input_manifest)
    rows = []
    errors = 0

    for row in tqdm(df.to_dict("records"), desc="Convert Curiosity mosaics"):
        img_relpath = clean_cell(row.get("img_relpath", ""))
        xml_relpath = clean_cell(row.get("xml_relpath", ""))
        if not img_relpath or not xml_relpath:
            errors += 1
            out_row = dict(row)
            out_row["png_relpath"] = ""
            out_row["convert_error"] = "img_relpath o xml_relpath mancante"
            rows.append(out_row)
            continue

        img_path = root_dir / img_relpath
        xml_path = root_dir / xml_relpath
        output_path = output_dir / Path(img_relpath).with_suffix(".png").name

        out_row = dict(row)
        out_row["png_relpath"] = output_path.relative_to(root_dir).as_posix()

        try:
            if args.overwrite or not output_path.exists():
                meta = convert_one(
                    img_path,
                    xml_path,
                    output_path,
                    args.low_percentile,
                    args.high_percentile,
                )
            else:
                meta = parse_image_xml(xml_path)
            out_row.update(
                {
                    "image_lines": meta["lines"],
                    "image_samples": meta["samples"],
                    "image_data_type": meta["data_type"],
                    "image_offset": meta["offset"],
                    "convert_error": "",
                }
            )
        except Exception as exc:
            errors += 1
            out_row["convert_error"] = str(exc)

        rows.append(out_row)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    valid_rows = [row for row in rows if not row.get("convert_error")]
    if args.contact_sheet:
        make_contact_sheet(valid_rows, root_dir / args.contact_sheet, root_dir)

    print(f"Input rows: {len(df)}")
    print(f"Converted/available PNG: {len(valid_rows)}")
    print(f"Errors: {errors}")
    print(f"Manifest: {output_manifest}")
    if args.contact_sheet:
        print(f"Contact sheet: {root_dir / args.contact_sheet}")


if __name__ == "__main__":
    main()
