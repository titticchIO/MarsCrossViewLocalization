# curiosity/

Initial exploratory phase built on public **MSL Curiosity** data (**S5Mars** dataset + PLACES rover poses + orbital imagery), carried out before consolidating the full pipeline on **Perseverance** (`perseverance/`).

## Contents

- `script/` — S5Mars manifest builder, PDS label enrichment, PLACES pose join, mask visual quality scoring, spatial split generation, orbital crop extraction, NavCam mosaic download/conversion, and ORR feasibility check (`stream_build_curiosity_orr.py`).
- `final_splits_with_overhead/` — train/val/test splits (`general` and `horizon_strict`/`loose`) with relative orbital crop paths.
- `mapping/` — Curiosity NavCam mosaic inventories and ORR feasibility summaries.
- `DATASET_GUIDE.md` — Curiosity/S5Mars dataset structure notes.
- `PROJECT_PROGRESS_LOG.md` — technical log of the initial exploratory phase.
