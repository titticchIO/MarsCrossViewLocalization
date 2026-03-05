from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Optional

PROGRESS_EVERY = 500


def print_status(message: str) -> None:
    print(message, flush=True)


def parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    value = value.strip().strip('"')
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    value = value.strip().strip('"')
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def extract_match(text: str, pattern: str) -> Optional[str]:
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    if match is None:
        return None
    return match.group(1).strip()


def parse_rover_motion_counter(text: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
    raw = extract_match(text, r"ROVER_MOTION_COUNTER\s*=\s*\((.*?)\)")
    if raw is None:
        return None, None, None

    compact = " ".join(line.strip() for line in raw.splitlines())
    tokens = [token.strip() for token in compact.split(",")]
    if len(tokens) < 3:
        return None, None, None

    return parse_int(tokens[0]), parse_int(tokens[1]), parse_int(tokens[2])


def parse_label_fields(lbl_path: Path) -> dict[str, str]:
    text = lbl_path.read_text(encoding="utf-8", errors="replace")

    site, drive, pose = parse_rover_motion_counter(text)
    sol = parse_int(extract_match(text, r"PLANET_DAY_NUMBER\s*=\s*([0-9]+)"))
    sclk_raw = extract_match(text, r'SPACECRAFT_CLOCK_START_COUNT\s*=\s*"([0-9.]+)"')
    azimuth = parse_float(extract_match(text, r"FIXED_INSTRUMENT_AZIMUTH\s*=\s*([-+]?[0-9]*\.?[0-9]+)"))
    elevation = parse_float(extract_match(text, r"FIXED_INSTRUMENT_ELEVATION\s*=\s*([-+]?[0-9]*\.?[0-9]+)"))

    sclk = None
    if sclk_raw:
        sclk = parse_int(sclk_raw.split(".", 1)[0])

    return {
        "lbl_site": "" if site is None else str(site),
        "lbl_drive": "" if drive is None else str(drive),
        "lbl_pose": "" if pose is None else str(pose),
        "lbl_sol": "" if sol is None else str(sol),
        "lbl_sclk_raw": "" if sclk_raw is None else sclk_raw,
        "lbl_sclk": "" if sclk is None else str(sclk),
        "lbl_fixed_instrument_azimuth": "" if azimuth is None else f"{azimuth:.6f}",
        "lbl_fixed_instrument_elevation": "" if elevation is None else f"{elevation:.6f}",
        "lbl_parse_ok": "1",
        "lbl_parse_error": "",
    }


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    mapping_root = workspace_root / "mapping"

    parser = argparse.ArgumentParser(
        description="Arricchisce il manifest base con i campi letti dai file .LBL."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage1.csv",
        help="Manifest CSV prodotto dallo stage 1.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage1_with_lbl.csv",
        help="CSV di output arricchito con i campi del label.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace_root = Path(__file__).resolve().parents[1]

    if not args.input.exists():
        raise SystemExit(f"Manifest di input non trovato: {args.input}")

    with args.input.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    total_rows = len(rows)
    print_status(f"Manifest letto: {args.input}")
    print_status(f"Righe da elaborare: {total_rows}")

    extra_fields = [
        "lbl_site",
        "lbl_drive",
        "lbl_pose",
        "lbl_sol",
        "lbl_sclk_raw",
        "lbl_sclk",
        "lbl_fixed_instrument_azimuth",
        "lbl_fixed_instrument_elevation",
        "lbl_parse_ok",
        "lbl_parse_error",
    ]

    enriched_rows: list[dict[str, str]] = []
    parsed_ok = 0
    missing_lbl = 0
    parse_errors = 0

    for index, row in enumerate(rows, start=1):
        enriched = dict(row)
        lbl_relpath = row.get("lbl_relpath", "").strip()
        has_lbl = row.get("has_lbl", "").strip() == "1"

        if not has_lbl or not lbl_relpath:
            missing_lbl += 1
            enriched.update(
                {
                    "lbl_site": "",
                    "lbl_drive": "",
                    "lbl_pose": "",
                    "lbl_sol": "",
                    "lbl_sclk_raw": "",
                    "lbl_sclk": "",
                    "lbl_fixed_instrument_azimuth": "",
                    "lbl_fixed_instrument_elevation": "",
                    "lbl_parse_ok": "0",
                    "lbl_parse_error": "missing_lbl",
                }
            )
        else:
            lbl_path = workspace_root / Path(lbl_relpath)
            if not lbl_path.exists():
                parse_errors += 1
                enriched.update(
                    {
                        "lbl_site": "",
                        "lbl_drive": "",
                        "lbl_pose": "",
                        "lbl_sol": "",
                        "lbl_sclk_raw": "",
                        "lbl_sclk": "",
                        "lbl_fixed_instrument_azimuth": "",
                        "lbl_fixed_instrument_elevation": "",
                        "lbl_parse_ok": "0",
                        "lbl_parse_error": "lbl_not_found",
                    }
                )
            else:
                try:
                    enriched.update(parse_label_fields(lbl_path))
                    parsed_ok += 1
                except Exception as exc:
                    parse_errors += 1
                    enriched.update(
                        {
                            "lbl_site": "",
                            "lbl_drive": "",
                            "lbl_pose": "",
                            "lbl_sol": "",
                            "lbl_sclk_raw": "",
                            "lbl_sclk": "",
                            "lbl_fixed_instrument_azimuth": "",
                            "lbl_fixed_instrument_elevation": "",
                            "lbl_parse_ok": "0",
                            "lbl_parse_error": str(exc),
                        }
                    )

        enriched_rows.append(enriched)

        if index == 1 or index % PROGRESS_EVERY == 0 or index == total_rows:
            percent = (index / total_rows) * 100 if total_rows else 100.0
            print_status(f"Parsing label: {index}/{total_rows} ({percent:.1f}%)")

    output_fieldnames = list(rows[0].keys()) + extra_fields if rows else extra_fields
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(enriched_rows)

    print_status(f"Parsing label completato.")
    print_status(f"Righe parse correttamente: {parsed_ok}")
    print_status(f"Righe senza label: {missing_lbl}")
    print_status(f"Righe con errore di parsing: {parse_errors}")
    print_status(f"Manifest salvato in: {args.output}")


if __name__ == "__main__":
    main()
