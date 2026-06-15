# Phase 2–3 — Siamese & Retrieval Baselines

Implementation of the shared-weight Siamese network (MobileNetV2, contrastive loss) inspired by *"Planetary Rover Localisation via Surface and Orbital Image Matching"* (Franchi & Ntagiou, 2022) and the subsequent dual-encoder Retrieval baseline (ResNet18, multi-patch, triplet/InfoNCE).

- **Inputs**: uses the Perseverance Dataset A splits under [`../../1_dataset/mapping/perseverance_splits/`](../../1_dataset/mapping/perseverance_splits/) (`train.csv`, `val.csv`, `test.csv` regenerated locally by `perseverance/1_dataset/scripts/create_perseverance_splits.py` and gitignored, along with versioned `*_hardneg*.csv`, `*_dem_hillshade.csv`, and `*_pseudo_bev.csv` variants).
- **Results**: retrieval and map-localization evaluation CSVs are stored under `results/`.
