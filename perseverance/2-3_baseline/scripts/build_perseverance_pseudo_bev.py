import argparse
import csv
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


Image.MAX_IMAGE_PIXELS = None


def relative_to_root(path, root_dir):
    return path.resolve().relative_to(root_dir.resolve()).as_posix()


def stable_name(relpath, suffix):
    digest = hashlib.sha1(relpath.encode("utf-8")).hexdigest()[:12]
    stem = Path(relpath).stem
    return f"{stem}_{digest}_{suffix}.png"


def clamp_ratio(value):
    return max(0.0, min(1.0, float(value)))


def build_pseudo_bev(
    image,
    top_ratio,
    bottom_ratio,
    top_inset_ratio,
    output_width,
    output_height,
):
    width, height = image.size
    top_ratio = clamp_ratio(top_ratio)
    bottom_ratio = clamp_ratio(bottom_ratio)
    if bottom_ratio <= top_ratio:
        raise ValueError("bottom_ratio deve essere maggiore di top_ratio")

    top = int(round(height * top_ratio))
    bottom = int(round(height * bottom_ratio))
    top = max(0, min(top, height - 2))
    bottom = max(top + 1, min(bottom, height))

    top_inset = int(round(width * top_inset_ratio))
    top_left = max(0, min(top_inset, width - 2))
    top_right = max(top_left + 1, min(width - top_inset, width))

    # PIL QUAD indica da quali quattro punti dell'immagine sorgente campionare
    # i quattro angoli dell'immagine di output.
    source_quad = (
        top_left,
        top,
        top_right,
        top,
        width,
        bottom,
        0,
        bottom,
    )
    return image.transform(
        (output_width, output_height),
        Image.Transform.QUAD,
        source_quad,
        resample=Image.Resampling.BICUBIC,
    )


def make_contact_sheet(rows, root_dir, output_path, max_images=30, thumb_width=320):
    rows = rows[:max_images]
    if not rows:
        return

    thumbs = []
    for row in rows:
        path = root_dir / row["pseudo_bev_relpath"]
        image = Image.open(path).convert("RGB")
        ratio = thumb_width / image.width
        thumb_height = max(1, int(image.height * ratio))
        image = image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (thumb_width, thumb_height + 36), "white")
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        label = f"{Path(row['original_image_relpath']).stem[:36]}"
        draw.text((6, thumb_height + 5), label, fill=(0, 0, 0))
        thumbs.append(canvas)

    cols = 3
    cell_w = thumb_width
    cell_h = max(thumb.height for thumb in thumbs)
    sheet_h = ((len(thumbs) + cols - 1) // cols) * cell_h
    sheet = Image.new("RGB", (cols * cell_w, sheet_h), "white")
    for index, thumb in enumerate(thumbs):
        x = (index % cols) * cell_w
        y = (index // cols) * cell_h
        sheet.paste(thumb, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Genera pseudo-BEV dai mosaic Perseverance e produce CSV compatibili "
            "sostituendo image_relpath."
        )
    )
    parser.add_argument("--csv", action="append", required=True, help="CSV da convertire. Ripetibile.")
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", default="cache/perseverance_pseudo_bev")
    parser.add_argument(
        "--output-csv-suffix",
        default="_pseudo_bev",
        help="Suffisso aggiunto al nome dei CSV prodotti.",
    )
    parser.add_argument("--top-ratio", type=float, default=0.38)
    parser.add_argument("--bottom-ratio", type=float, default=0.98)
    parser.add_argument(
        "--top-inset-ratio",
        type=float,
        default=0.22,
        help="Quanto stringere il bordo alto del trapezio. Valori alti aumentano l'effetto prospettico.",
    )
    parser.add_argument("--output-width", type=int, default=1024)
    parser.add_argument("--output-height", type=int, default=512)
    parser.add_argument("--contact-sheet", default="perseverance/1_dataset/mapping/manifests/perseverance_pseudo_bev_contact_sheet.jpg")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    output_dir = root_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = [Path(path) for path in args.csv]
    dataframes = []
    unique_relpaths = []
    seen = set()

    for csv_path in csv_paths:
        df = pd.read_csv(root_dir / csv_path)
        if "image_relpath" not in df.columns:
            raise ValueError(f"{csv_path} non contiene image_relpath")
        dataframes.append((csv_path, df))
        for relpath in df["image_relpath"].dropna().astype(str):
            if relpath not in seen:
                seen.add(relpath)
                unique_relpaths.append(relpath)

    relpath_map = {}
    manifest_rows = []
    suffix = (
        f"bev_t{args.top_ratio:.2f}_b{args.bottom_ratio:.2f}_"
        f"in{args.top_inset_ratio:.2f}_{args.output_width}x{args.output_height}"
    ).replace(".", "")

    for relpath in tqdm(unique_relpaths, desc="Build pseudo-BEV"):
        input_path = root_dir / relpath
        output_path = output_dir / stable_name(relpath, suffix)

        error = ""
        try:
            if args.overwrite or not output_path.exists():
                image = Image.open(input_path).convert("RGB")
                bev = build_pseudo_bev(
                    image=image,
                    top_ratio=args.top_ratio,
                    bottom_ratio=args.bottom_ratio,
                    top_inset_ratio=args.top_inset_ratio,
                    output_width=args.output_width,
                    output_height=args.output_height,
                )
                bev.save(output_path)
        except Exception as exc:
            error = str(exc)

        pseudo_relpath = relative_to_root(output_path, root_dir) if not error else ""
        if pseudo_relpath:
            relpath_map[relpath] = pseudo_relpath

        manifest_rows.append(
            {
                "original_image_relpath": relpath,
                "pseudo_bev_relpath": pseudo_relpath,
                "top_ratio": args.top_ratio,
                "bottom_ratio": args.bottom_ratio,
                "top_inset_ratio": args.top_inset_ratio,
                "output_width": args.output_width,
                "output_height": args.output_height,
                "error": error,
            }
        )

    output_csvs = []
    for csv_path, df in dataframes:
        output_df = df.copy()
        output_df["original_image_relpath"] = output_df["image_relpath"]
        output_df["image_relpath"] = output_df["image_relpath"].map(relpath_map)
        output_df["pseudo_bev_top_ratio"] = args.top_ratio
        output_df["pseudo_bev_bottom_ratio"] = args.bottom_ratio
        output_df["pseudo_bev_top_inset_ratio"] = args.top_inset_ratio

        missing = output_df["image_relpath"].isna() | (output_df["image_relpath"] == "")
        if missing.any():
            output_df = output_df.loc[~missing].copy()

        output_csv = csv_path.with_name(f"{csv_path.stem}{args.output_csv_suffix}{csv_path.suffix}")
        output_df.to_csv(root_dir / output_csv, index=False)
        output_csvs.append((output_csv, len(output_df)))

    manifest_path = output_dir / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    valid_rows = [row for row in manifest_rows if row["pseudo_bev_relpath"]]
    if args.contact_sheet:
        make_contact_sheet(valid_rows, root_dir, root_dir / args.contact_sheet)

    print(f"Input CSV: {len(csv_paths)}")
    print(f"Unique rover images: {len(unique_relpaths)}")
    print(f"Pseudo-BEV create/available: {len(valid_rows)}")
    print(f"Errors: {len(manifest_rows) - len(valid_rows)}")
    print(f"Manifest: {manifest_path}")
    for output_csv, row_count in output_csvs:
        print(f"Output CSV: {output_csv} ({row_count} rows)")
    if args.contact_sheet:
        print(f"Contact sheet: {root_dir / args.contact_sheet}")


if __name__ == "__main__":
    main()
