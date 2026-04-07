# Phase 2 — Siamese Baseline

Implementation of the shared-weight Siamese network (MobileNetV2, contrastive loss) inspired by *"Planetary Rover Localisation via Surface and Orbital Image Matching"* (Franchi & Ntagiou, 2022).

- **Inputs**: uses the Perseverance Dataset A splits under [`../../1_dataset/mapping/perseverance_splits/`](../../1_dataset/mapping/perseverance_splits/) (`train.csv`, `val.csv`, `test.csv`, regenerated locally by `perseverance/1_dataset/scripts/create_perseverance_splits.py` and gitignored).
