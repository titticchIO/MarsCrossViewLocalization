# Local Data Layout

This repository tracks source code, CSV manifests/splits, experiment summaries, and thesis sources.
Large raw PDS products, raster mosaics, training caches, and model checkpoints are kept outside Git.

## In the Repository

- `perseverance/`: main thesis codebase and manifests organized by phase (`1_dataset/`, `2-3_baseline/`, `4_marscvfp_mcvn/`, `5_particle_filter_transgeo/`, `_shared/`).
- `perseverance/orbit_perseverance/`: local HiRISE orbital raster/DEM products and generated crops (gitignored).
- `curiosity/`: initial exploratory Curiosity/S5Mars pipeline, manifests, and ORR feasibility check.
- `docs/`: local data layout guide, key dataset/result figures (`docs/figures/`), and SVG architecture diagrams (`docs/diagrams/`).
- `local_data/raw_pds/`: optional local raw PDS products kept in a single ignored folder.

## External / Secondary Storage

Large local datasets and raw downloads can be kept on a secondary drive (e.g., `D:\MarsCrossViewLocalization_data`) and passed via script arguments:

- `rover_perseverance/`: downloaded Perseverance NavCam PNG/XML files.
- `cache/`: resized image caches and temporary pseudo-BEV renders.
- `raw_pds/`: downloaded PDS geometry and radiometrically calibrated product folders.
- `download_scripts/`: PDS Atlas `wget` scripts and mosaic helper scripts.
- `log/`: model checkpoints (`*.pt`) and per-epoch training histories.

## Notes

- `local_data/`, `cache/`, `tmp/`, `log/`, `rover_perseverance/`, `perseverance/orbit_perseverance/`, downloaded PDS folders, and checkpoints are ignored by Git.
