from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter ORR MCVLD CSV/splits by valid mask coverage.")
    parser.add_argument("--input-dir", type=Path, default=Path("perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/splits"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-mask-fraction", type=float, default=0.5)
    parser.add_argument("--files", default="train.csv,val.csv,test.csv")
    args = parser.parse_args()

    for name in [item.strip() for item in args.files.split(",") if item.strip()]:
        src = args.input_dir / name
        rows = read_rows(src)
        kept = [row for row in rows if float(row.get("mask_fraction", 0.0)) >= args.min_mask_fraction]
        write_rows(kept, args.output_dir / name)
        print(f"{name}: kept {len(kept)}/{len(rows)} with mask_fraction >= {args.min_mask_fraction}")


if __name__ == "__main__":
    main()
