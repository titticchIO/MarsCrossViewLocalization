from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create manual-review contact sheets for PDS particle sequences."
    )
    parser.add_argument(
        "--sequence-csv",
        type=Path,
        required=True,
        help="Particle sequence CSV to review.",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("."),
        help="Repository root used to resolve relative image paths.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where contact sheets and summary.csv are written.",
    )
    parser.add_argument("--thumb-width", type=int, default=320)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional cap for quick smoke reviews.",
    )
    return parser.parse_args()


def finite_text(value, fmt: str = ".1f") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(number):
        return "nan"
    return format(number, fmt)


def load_thumb(path: Path, thumb_width: int) -> Image.Image:
    with Image.open(path) as image:
        image = image.convert("RGB")
    scale = thumb_width / max(1, image.width)
    thumb_height = max(1, round(image.height * scale))
    return image.resize((thumb_width, thumb_height), Image.Resampling.LANCZOS)


def make_label(row: pd.Series) -> list[str]:
    step = finite_text(row.get("step_from_prev_m"), ".1f")
    az = finite_text(row.get("navcam_instrument_azimuth_site"), ".1f")
    el = finite_text(row.get("navcam_instrument_elevation_site"), ".1f")
    black = finite_text(row.get("navcam_black_fraction"), ".3f")
    contrast = finite_text(row.get("navcam_contrast_std"), ".1f")
    return [
        f"pose {int(row['pose_index']):02d} obs {int(row['observation_index']):02d}",
        f"site {int(row['loc_site'])} drive {int(row['loc_drive'])}",
        f"step {step} m | az {az} | el {el}",
        f"black {black} | contrast {contrast}",
    ]


def make_contact_sheet(
    rows: pd.DataFrame,
    root_dir: Path,
    output_path: Path,
    thumb_width: int,
    columns: int,
) -> None:
    font = ImageFont.load_default()
    label_height = 58
    tiles = []
    for _, row in rows.iterrows():
        image_path = root_dir / str(row["image_relpath"])
        thumb = load_thumb(image_path, thumb_width)
        tile = Image.new("RGB", (thumb.width, thumb.height + label_height), "white")
        tile.paste(thumb, (0, 0))
        draw = ImageDraw.Draw(tile)
        y = thumb.height + 4
        for line in make_label(row):
            draw.text((6, y), line, fill=(20, 20, 20), font=font)
            y += 13
        tiles.append(tile)

    if not tiles:
        return

    tile_width = max(tile.width for tile in tiles)
    tile_height = max(tile.height for tile in tiles)
    rows_count = math.ceil(len(tiles) / columns)
    title_height = 26
    sheet = Image.new(
        "RGB",
        (columns * tile_width, title_height + rows_count * tile_height),
        (235, 235, 235),
    )
    draw = ImageDraw.Draw(sheet)
    sequence_id = str(rows.iloc[0]["sequence_id"])
    pose_count = int(rows["pose_index"].nunique())
    draw.text(
        (8, 8),
        f"{sequence_id} | {pose_count} poses | {len(rows)} observations",
        fill=(0, 0, 0),
        font=font,
    )
    for index, tile in enumerate(tiles):
        row_index, column_index = divmod(index, columns)
        x = column_index * tile_width
        y = title_height + row_index * tile_height
        sheet.paste(tile, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)


def build_summary(sequence_df: pd.DataFrame) -> pd.DataFrame:
    summaries = []
    for sequence_id, rows in sequence_df.groupby("sequence_id", sort=True):
        pose_rows = rows.sort_values(
            ["pose_index", "observation_index"]
        ).drop_duplicates("pose_index")
        summaries.append(
            {
                "sequence_id": sequence_id,
                "poses": int(rows["pose_index"].nunique()),
                "observations": int(len(rows)),
                "sites": "|".join(str(int(v)) for v in sorted(rows["loc_site"].unique())),
                "start_drive": int(pose_rows.iloc[0]["loc_drive"]),
                "end_drive": int(pose_rows.iloc[-1]["loc_drive"]),
                "mean_step_m": pose_rows["step_from_prev_m"].dropna().mean(),
                "max_step_m": pose_rows["step_from_prev_m"].dropna().max(),
                "mean_observations_per_pose": len(rows) / rows["pose_index"].nunique(),
                "mean_elevation_site_deg": rows[
                    "navcam_instrument_elevation_site"
                ].mean(),
                "mean_contrast_std": rows["navcam_contrast_std"].mean(),
            }
        )
    return pd.DataFrame(summaries)


def main() -> None:
    args = parse_args()
    sequence_df = pd.read_csv(args.sequence_csv)
    sequence_df = sequence_df.sort_values(
        ["sequence_id", "pose_index", "observation_index"]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_df = build_summary(sequence_df)
    if args.max_sequences is not None:
        keep_ids = summary_df["sequence_id"].head(args.max_sequences).tolist()
        sequence_df = sequence_df[sequence_df["sequence_id"].isin(keep_ids)]
        summary_df = summary_df[summary_df["sequence_id"].isin(keep_ids)]

    for sequence_id, rows in sequence_df.groupby("sequence_id", sort=True):
        make_contact_sheet(
            rows=rows,
            root_dir=args.root_dir,
            output_path=args.output_dir / f"{sequence_id}.jpg",
            thumb_width=args.thumb_width,
            columns=args.columns,
        )

    summary_path = args.output_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Sequences: {summary_df['sequence_id'].nunique()}")
    print(f"Saved contact sheets in: {args.output_dir}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
