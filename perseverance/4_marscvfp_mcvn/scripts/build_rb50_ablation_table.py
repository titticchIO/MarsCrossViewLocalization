"""Assemble the localization ablation on a single fixed test split and aggregate it.

All methods are realigned onto the SAME test set (route_buffer50m/test, 83 samples)
to avoid the "each method on a different subset" pitfall. For methods whose runs are
split across the test_hard_complement (64) + test_structured (19) partition, the
source files are merged here. Each method is materialized as ablation_test/rb50_<method>.csv
(deduplicated per (sample_id, bias_m, search_m)) and a summary table is written.

Run from the repo root: python perseverance/4_marscvfp_mcvn/scripts/build_rb50_ablation_table.py
    ../../.conda/python.exe scripts/build_rb50_ablation_table.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

PHASE = Path(__file__).resolve().parents[1]
MAP = PHASE / "mapping" / "orr_mcvld"
ABL = PHASE / "ablation_test"
TEST_SPLIT = MAP / "splits_route_buffer50m" / "test.csv"

# method label -> list of source CSVs to merge (filtered to the test split, deduped).
SOURCES: dict[str, list[Path]] = {
    # All sources use the thesis protocol: 4 directions (E,N,NE,SE), grid step 1 m,
    # argmax decoding, on the route_buffer50m test (structured 19 + hard_complement 64).
    # NOTE: do NOT use ablation_test/cosine.csv here — it was run with directions
    # E,N,S,W and is therefore incompatible with the 4-dir route files / tab:orr-main.
    "mcvn_cosine_argmax": [
        MAP / "route_buffer50m_mcvn_supervised_test_hard_complement_localization.csv",
        MAP / "route_buffer50m_mcvn_supervised_test_structured_localization.csv",
    ],
    "rgb_highpass_argmax": [
        MAP / "route_buffer50m_rgb_test_hard_complement_localization.csv",
        MAP / "route_buffer50m_rgb_test_structured_localization.csv",
    ],
    "sift_argmax": [ABL / "rb50_sift_4dir.csv"],
    # Classical battery for the footnote; included automatically once each run lands.
    "orb_argmax": [ABL / "rb50_orb_4dir.csv"],
    "rgb_ncc_argmax": [ABL / "rb50_rgb_ncc_4dir.csv"],
    "rgb_hybrid_argmax": [ABL / "rb50_rgb_hybrid_4dir.csv"],
}

CONFIG_ORDER = ["5.000", "10.000", "20.000"]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sr(errors: list[float], thr: float) -> float:
    return sum(1 for e in errors if e <= thr) / len(errors) if errors else float("nan")


def main() -> None:
    test_ids = {r["sample_id"] for r in read_rows(TEST_SPLIT)}
    print(f"Test split: {TEST_SPLIT.relative_to(PHASE)} -> {len(test_ids)} samples\n")

    summary: list[dict[str, str]] = []
    for method, files in SOURCES.items():
        merged: dict[tuple[str, str, str], dict[str, str]] = {}
        present_files = [f for f in files if f.exists()]
        if not present_files:
            continue
        for path in present_files:
            for row in read_rows(path):
                if row["sample_id"] not in test_ids:
                    continue
                # Direction must be part of the key: the thesis protocol evaluates
                # each pose with the prior shifted in 4 directions (E,N,NE,SE), and
                # SR is averaged over all pose x direction probes.
                key = (row["sample_id"], row["bias_m"], row["search_m"], row.get("direction", ""))
                merged.setdefault(key, row)  # first source wins on overlap
        if not merged:
            continue

        # Only the aggregate rb50_summary.csv is written: the per-method raw rows
        # already live in their sources (rb50_<m>_4dir.csv for the classical battery,
        # route_buffer50m_* for MCVN/high-pass), so per-method files would duplicate them.
        rows = list(merged.values())

        by_cfg: dict[str, list[float]] = defaultdict(list)
        for key, row in merged.items():
            by_cfg[key[1]].append(float(row["error_m"]))

        print(f"=== {method}  ({len(rows)} rows) ===")
        for bias in CONFIG_ORDER:
            errs = by_cfg.get(bias)
            if not errs:
                continue
            row = {
                "method": method,
                "bias_m": bias,
                "n": len(errs),
                "median_m": f"{median(errs):.3f}",
                "mean_m": f"{mean(errs):.3f}",
                "sr_050": f"{sr(errs, 0.5):.3f}",
                "sr_075": f"{sr(errs, 0.75):.3f}",
                "sr_100": f"{sr(errs, 1.0):.3f}",
            }
            summary.append(row)
            print(f"  bias={bias:<7} n={row['n']:<3} median={row['median_m']:>7}m "
                  f"SR@0.75={row['sr_075']} SR@1={row['sr_100']}")
        print()

    summary_path = ABL / "rb50_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "bias_m", "n", "median_m", "mean_m", "sr_050", "sr_075", "sr_100"],
        )
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summary -> {summary_path.relative_to(PHASE)}")


if __name__ == "__main__":
    main()
