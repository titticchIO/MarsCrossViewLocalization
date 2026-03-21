# curiosity/

Initial exploratory phase built on public **MSL Curiosity** data (**S5Mars** dataset + PLACES rover poses + orbital imagery).

## Contents

- `script/` — S5Mars manifest builder, PDS label enrichment, PLACES pose join, mask visual quality scoring, spatial split generation, orbital crop extraction, and NavCam mosaic download/conversion.
- `final_splits_with_overhead/` — train/val/test splits (`general` and `horizon_strict`/`loose`) with relative orbital crop paths.
- `mapping/` — Curiosity NavCam mosaic inventories and manifests.
- `DATASET_GUIDE.md` — Curiosity/S5Mars dataset structure notes.
- `PROJECT_PROGRESS_LOG.md` — technical log of the initial exploratory phase.
