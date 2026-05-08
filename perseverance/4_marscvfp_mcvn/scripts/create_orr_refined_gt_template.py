from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any


def parse_float(value: str | None, default: float = 0.0) -> float:
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def accepted_value(row: dict[str, str], auto_accept_max_error_m: float | None, accept_all: bool) -> str:
    if accept_all:
        return "1"
    if auto_accept_max_error_m is None:
        return "0"
    error = parse_float(row.get("best_error_m"), default=float("inf"))
    return "1" if error <= auto_accept_max_error_m else "0"


def convert_rows(
    rows: list[dict[str, str]],
    auto_accept_max_error_m: float | None,
    accept_all: bool,
    use_center: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        sample_offset = 0.0 if use_center else parse_float(row.get("best_offset_sample_m"))
        line_offset = 0.0 if use_center else parse_float(row.get("best_offset_line_m"))
        out.append(
            {
                "sample_id": row.get("sample_id", ""),
                "stem": row.get("stem", ""),
                "site": row.get("site", ""),
                "drive": row.get("drive", ""),
                "accepted": accepted_value(row, auto_accept_max_error_m, accept_all),
                "refined_offset_sample_m": f"{sample_offset:.3f}",
                "refined_offset_line_m": f"{line_offset:.3f}",
                "center_score": row.get("center_score", ""),
                "best_score": row.get("best_score", ""),
                "best_error_m": row.get("best_error_m", ""),
                "notes": "",
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a manual refined-GT template from an ORR alignment_summary.csv."
    )
    parser.add_argument("--alignment-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--auto-accept-max-error-m",
        type=float,
        default=None,
        help="Optional: pre-accept rows whose best_error_m is below this threshold. Default leaves all rejected.",
    )
    parser.add_argument("--accept-all", action="store_true", help="Mark every row as accepted.")
    parser.add_argument("--use-center", action="store_true", help="Use nominal center offsets 0,0 instead of best offsets.")
    args = parser.parse_args()

    with args.alignment_summary.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out = convert_rows(rows, args.auto_accept_max_error_m, args.accept_all, args.use_center)
    if not out:
        raise RuntimeError(f"No rows found in {args.alignment_summary}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)

    accepted = sum(1 for row in out if row["accepted"] == "1")
    print(f"Rows written: {len(out)}")
    print(f"Accepted by template: {accepted}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
