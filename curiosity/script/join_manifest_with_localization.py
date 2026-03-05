from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Optional

PROGRESS_EVERY = 500

LOCALIZATION_FIELDS = [
    "frame",
    "site",
    "drive",
    "pose",
    "landing_x",
    "landing_y",
    "landing_z",
    "northing",
    "easting",
    "planetocentric_latitude",
    "planetodetic_latitude",
    "longitude",
    "elevation",
    "map_pixel_line",
    "map_pixel_sample",
    "dem_pixel_line",
    "dem_pixel_sample",
    "roll",
    "pitch",
    "yaw",
    "quat_s",
    "quat_v1",
    "quat_v2",
    "quat_v3",
    "sclk",
    "sol",
]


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


def load_rover_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("frame", "").strip() == "ROVER"
        ]
    return rows


def build_index(
    rows: list[dict[str, str]],
    key_fields: tuple[str, ...],
) -> dict[tuple[str, ...], list[dict[str, str]]]:
    index: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(field, "").strip() for field in key_fields)
        if any(not value for value in key):
            continue
        index[key].append(row)
    return dict(index)


def choose_best_candidate(
    candidates: list[dict[str, str]],
    lbl_sclk: Optional[int],
    lbl_sol: Optional[int],
) -> tuple[dict[str, str], str, str]:
    if len(candidates) == 1:
        candidate = candidates[0]
        delta = compute_sclk_delta(lbl_sclk, parse_int(candidate.get("sclk")))
        return candidate, "" if delta is None else str(delta), "single_candidate"

    scored_candidates: list[tuple[tuple[float, float, float], dict[str, str]]] = []
    for row in candidates:
        row_sclk = parse_int(row.get("sclk"))
        row_sol = parse_int(row.get("sol"))

        sclk_score = float(abs(row_sclk - lbl_sclk)) if row_sclk is not None and lbl_sclk is not None else float("inf")
        sol_score = float(abs(row_sol - lbl_sol)) if row_sol is not None and lbl_sol is not None else float("inf")
        tie_breaker = float(row_sclk) if row_sclk is not None else float("inf")

        scored_candidates.append(((sclk_score, sol_score, tie_breaker), row))

    scored_candidates.sort(key=lambda item: item[0])
    best_row = scored_candidates[0][1]
    delta = compute_sclk_delta(lbl_sclk, parse_int(best_row.get("sclk")))

    if lbl_sclk is not None:
        reason = "nearest_sclk"
    elif lbl_sol is not None:
        reason = "nearest_sol"
    else:
        reason = "first_after_sort"

    return best_row, "" if delta is None else str(delta), reason


def compute_sclk_delta(lbl_sclk: Optional[int], loc_sclk: Optional[int]) -> Optional[int]:
    if lbl_sclk is None or loc_sclk is None:
        return None
    return abs(loc_sclk - lbl_sclk)


def localization_payload(row: Optional[dict[str, str]]) -> dict[str, str]:
    payload = {f"loc_{field}": "" for field in LOCALIZATION_FIELDS}
    if row is None:
        return payload

    for field in LOCALIZATION_FIELDS:
        payload[f"loc_{field}"] = row.get(field, "").strip()
    return payload


def classify_confidence(
    match_source: str,
    match_sclk_delta: str,
    interp_high_sclk_delta: int,
    interp_medium_sclk_delta: int,
) -> tuple[str, str, str]:
    if match_source == "missing":
        return "none", "0", "0"

    if match_source == "pos_exact":
        return "high", "1", "1"

    if match_source != "interp_sclk":
        return "low", "0", "0"

    delta = parse_int(match_sclk_delta)
    if delta is None:
        return "low", "0", "0"

    if delta <= interp_high_sclk_delta:
        return "high", "1", "0"
    if delta <= interp_medium_sclk_delta:
        return "medium", "1", "0"
    return "low", "0", "0"


def parse_args() -> argparse.Namespace:
    workspace_root = Path(__file__).resolve().parents[1]
    mapping_root = workspace_root / "mapping"
    utilities_root = workspace_root / "utilities"

    parser = argparse.ArgumentParser(
        description="Esegue il join tra manifest S5Mars arricchito con label e localizzazioni PLACES."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage1_with_lbl.csv",
        help="Manifest CSV arricchito con i campi letti dai .LBL.",
    )
    parser.add_argument(
        "--localized-pos",
        type=Path,
        default=utilities_root / "localized_pos.csv",
        help="CSV localized_pos del bundle PLACES.",
    )
    parser.add_argument(
        "--localized-interp",
        type=Path,
        default=utilities_root / "localized_interp.csv",
        help="CSV localized_interp del bundle PLACES.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=mapping_root / "s5mars_manifest_stage2_localized.csv",
        help="CSV di output con i campi di localizzazione aggiunti.",
    )
    parser.add_argument(
        "--interp-high-sclk-delta",
        type=int,
        default=10000,
        help="Soglia massima di delta SCLK per considerare high confidence un match interp_sclk.",
    )
    parser.add_argument(
        "--interp-medium-sclk-delta",
        type=int,
        default=100000,
        help="Soglia massima di delta SCLK per considerare medium confidence un match interp_sclk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    for required_path, label in [
        (args.input, "Manifest di input"),
        (args.localized_pos, "localized_pos"),
        (args.localized_interp, "localized_interp"),
    ]:
        if not required_path.exists():
            raise SystemExit(f"{label} non trovato: {required_path}")

    with args.input.open("r", newline="", encoding="utf-8") as handle:
        manifest_rows = list(csv.DictReader(handle))

    total_manifest_rows = len(manifest_rows)
    print_status(f"Manifest letto: {args.input}")
    print_status(f"Righe manifest: {total_manifest_rows}")

    pos_rows = load_rover_rows(args.localized_pos)
    interp_rows = load_rover_rows(args.localized_interp)
    pos_index = build_index(pos_rows, ("site", "drive", "pose"))
    interp_index = build_index(interp_rows, ("site", "drive"))

    print_status(f"Righe ROVER caricate da localized_pos: {len(pos_rows)}")
    print_status(f"Chiavi indicizzate in localized_pos (site,drive,pose): {len(pos_index)}")
    print_status(f"Righe ROVER caricate da localized_interp: {len(interp_rows)}")
    print_status(f"Chiavi indicizzate in localized_interp (site,drive): {len(interp_index)}")

    extra_fields = [
        "loc_match_ok",
        "loc_match_source",
        "loc_match_reason",
        "loc_match_error",
        "loc_match_candidate_count",
        "loc_match_sclk_delta",
        "loc_confidence_tier",
        "loc_recommended_for_train",
        "loc_recommended_for_eval",
    ] + [f"loc_{field}" for field in LOCALIZATION_FIELDS]

    output_rows: list[dict[str, str]] = []
    matched_pos = 0
    matched_interp = 0
    missing_match = 0
    skipped_due_lbl = 0
    confidence_counts = {
        "high": 0,
        "medium": 0,
        "low": 0,
        "none": 0,
    }

    for index, row in enumerate(manifest_rows, start=1):
        enriched = dict(row)
        lbl_parse_ok = row.get("lbl_parse_ok", "").strip() == "1"

        base_result = {
            "loc_match_ok": "0",
            "loc_match_source": "missing",
            "loc_match_reason": "",
            "loc_match_error": "",
            "loc_match_candidate_count": "0",
            "loc_match_sclk_delta": "",
            "loc_confidence_tier": "none",
            "loc_recommended_for_train": "0",
            "loc_recommended_for_eval": "0",
        }
        base_result.update(localization_payload(None))

        if not lbl_parse_ok:
            skipped_due_lbl += 1
            confidence_counts["none"] += 1
            base_result["loc_match_error"] = "lbl_parse_failed"
            enriched.update(base_result)
            output_rows.append(enriched)
            if index == 1 or index % PROGRESS_EVERY == 0 or index == total_manifest_rows:
                percent = (index / total_manifest_rows) * 100 if total_manifest_rows else 100.0
                print_status(f"Join localizzazione: {index}/{total_manifest_rows} ({percent:.1f}%)")
            continue

        lbl_site = row.get("lbl_site", "").strip()
        lbl_drive = row.get("lbl_drive", "").strip()
        lbl_pose = row.get("lbl_pose", "").strip()
        lbl_sclk = parse_int(row.get("lbl_sclk"))
        lbl_sol = parse_int(row.get("lbl_sol"))

        matched_row: Optional[dict[str, str]] = None
        match_source = "missing"
        match_reason = ""
        match_error = ""
        match_candidate_count = 0
        match_sclk_delta = ""

        if lbl_site and lbl_drive and lbl_pose:
            pos_candidates = pos_index.get((lbl_site, lbl_drive, lbl_pose), [])
            if pos_candidates:
                matched_row, match_sclk_delta, match_reason = choose_best_candidate(
                    pos_candidates,
                    lbl_sclk,
                    lbl_sol,
                )
                match_source = "pos_exact"
                match_candidate_count = len(pos_candidates)

        if matched_row is None and lbl_site and lbl_drive:
            interp_candidates = interp_index.get((lbl_site, lbl_drive), [])
            if interp_candidates:
                matched_row, match_sclk_delta, match_reason = choose_best_candidate(
                    interp_candidates,
                    lbl_sclk,
                    lbl_sol,
                )
                match_source = "interp_sclk"
                match_candidate_count = len(interp_candidates)

        if matched_row is None:
            missing_match += 1
            confidence_counts["none"] += 1
            if not lbl_site or not lbl_drive:
                match_error = "missing_lbl_site_drive"
            elif not lbl_pose:
                match_error = "missing_lbl_pose"
            else:
                match_error = "no_candidate_in_pos_or_interp"
            base_result.update(
                {
                    "loc_match_error": match_error,
                }
            )
            enriched.update(base_result)
        else:
            if match_source == "pos_exact":
                matched_pos += 1
            elif match_source == "interp_sclk":
                matched_interp += 1

            confidence_tier, recommended_for_train, recommended_for_eval = classify_confidence(
                match_source,
                match_sclk_delta,
                args.interp_high_sclk_delta,
                args.interp_medium_sclk_delta,
            )
            confidence_counts[confidence_tier] += 1

            enriched.update(
                {
                    "loc_match_ok": "1",
                    "loc_match_source": match_source,
                    "loc_match_reason": match_reason,
                    "loc_match_error": "",
                    "loc_match_candidate_count": str(match_candidate_count),
                    "loc_match_sclk_delta": match_sclk_delta,
                    "loc_confidence_tier": confidence_tier,
                    "loc_recommended_for_train": recommended_for_train,
                    "loc_recommended_for_eval": recommended_for_eval,
                }
            )
            enriched.update(localization_payload(matched_row))

        output_rows.append(enriched)

        if index == 1 or index % PROGRESS_EVERY == 0 or index == total_manifest_rows:
            percent = (index / total_manifest_rows) * 100 if total_manifest_rows else 100.0
            print_status(f"Join localizzazione: {index}/{total_manifest_rows} ({percent:.1f}%)")

    output_fieldnames = list(manifest_rows[0].keys()) + extra_fields if manifest_rows else extra_fields
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    total_matched = matched_pos + matched_interp
    print_status("Join localizzazione completato.")
    print_status(f"Match esatti con localized_pos: {matched_pos}")
    print_status(f"Match fallback con localized_interp: {matched_interp}")
    print_status(f"Righe senza match: {missing_match}")
    print_status(f"Righe saltate per problemi di parsing label: {skipped_due_lbl}")
    print_status(f"Righe con localizzazione assegnata: {total_matched}")
    print_status(f"Confidence high: {confidence_counts['high']}")
    print_status(f"Confidence medium: {confidence_counts['medium']}")
    print_status(f"Confidence low: {confidence_counts['low']}")
    print_status(f"Confidence none: {confidence_counts['none']}")
    print_status(f"Manifest salvato in: {args.output}")


if __name__ == "__main__":
    main()
