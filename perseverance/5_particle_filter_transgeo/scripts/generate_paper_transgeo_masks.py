from __future__ import annotations
# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in sorted(_PERS.glob('*/src')) + sorted(_PERS.glob('*/scripts')):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---


import argparse
import csv
import sys
from pathlib import Path


import pandas as pd
from PIL import Image
from tqdm import tqdm

from PaperTransGeo.dataset import normalise_pair_dataframe
from PaperTransGeo.segmentation import (
    LLMDetSAM2RockSegmenter,
    RockMaskConfig,
    SAM2GridRockSegmenter,
    save_mask,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate paper-style rock masks with LLMDet+SAM2 or SAM2 grid."
    )
    parser.add_argument("--csv", required=True)
    parser.add_argument("--root-dir", default=".")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--mode", choices=["llmdet_sam2", "sam2_grid"], default="llmdet_sam2")
    parser.add_argument("--llmdet-model", default="iSEE-Laboratory/llmdet_large")
    parser.add_argument("--sam2-model", default="facebook/sam2-hiera-large")
    parser.add_argument("--prompt", default="rock .")
    parser.add_argument("--box-threshold", type=float, default=0.2)
    parser.add_argument("--text-threshold", type=float, default=0.2)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.95)
    parser.add_argument("--stability-score-thresh", type=float, default=0.97)
    parser.add_argument("--box-nms-thresh", type=float, default=0.95)
    parser.add_argument("--crop-n-layers", type=int, default=0)
    parser.add_argument("--min-area-fraction", type=float, default=0.0005)
    parser.add_argument("--max-area-fraction", type=float, default=0.80)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def resolve_path(path: str, root_dir: str | Path) -> Path:
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return Path(root_dir) / path_obj


def relative_to_root(path: Path, root_dir: str | Path) -> str:
    root_path = Path(root_dir).resolve()
    try:
        return path.resolve().relative_to(root_path).as_posix()
    except ValueError:
        return path.as_posix()


def main() -> None:
    args = parse_args()
    config = RockMaskConfig(
        llmdet_model=args.llmdet_model,
        sam2_model=args.sam2_model,
        prompt=args.prompt,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        min_area_fraction=args.min_area_fraction,
        max_area_fraction=args.max_area_fraction,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        crop_n_layers=args.crop_n_layers,
    )
    segmenter = (
        LLMDetSAM2RockSegmenter(config=config, device=args.device)
        if args.mode == "llmdet_sam2"
        else SAM2GridRockSegmenter(config=config, device=args.device)
    )

    df = normalise_pair_dataframe(pd.read_csv(args.csv))
    if args.max_samples is not None:
        df = df.head(args.max_samples)
    output_dir = Path(args.output_dir)
    rows = []

    for row in tqdm(df.to_dict("records"), desc="Mask pairs"):
        pair_id = str(row["pair_id"])
        ground_out = output_dir / f"{pair_id}-ground-mask.png"
        aerial_out = output_dir / f"{pair_id}-aerial-mask.png"
        if not (args.skip_existing and ground_out.exists()):
            with Image.open(resolve_path(row["ground_relpath"], args.root_dir)) as image:
                save_mask(segmenter.predict_mask(image), ground_out)
        if not (args.skip_existing and aerial_out.exists()):
            with Image.open(resolve_path(row["aerial_relpath"], args.root_dir)) as image:
                save_mask(segmenter.predict_mask(image), aerial_out)
        rows.append(
            {
                "pair_id": pair_id,
                "split": row.get("split", ""),
                "ground_relpath": relative_to_root(ground_out, args.root_dir),
                "aerial_relpath": relative_to_root(aerial_out, args.root_dir),
                "source_pair_id": pair_id,
                "mask_mode": args.mode,
            }
        )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "pair_id",
            "split",
            "ground_relpath",
            "aerial_relpath",
            "source_pair_id",
            "mask_mode",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved masks: {len(rows)} pairs")
    print(f"Saved manifest: {output_csv}")


if __name__ == "__main__":
    main()
