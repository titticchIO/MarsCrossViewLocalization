# Mars Cross-View Localization

B.Sc. thesis project on cross-view localization of Mars rovers using public NASA PDS surface data and HiRISE orbital imagery.

## Current Progress

- `curiosity/`: initial exploratory pipeline on MSL Curiosity (S5Mars + PLACES + NavCam mosaics).
- `perseverance/1_dataset/`: Perseverance Dataset A construction (2,995 NavCam panoramas + 2048x2048 HiRISE orbital crops, site-level spatial splits, DEM hillshade, and image caches).
- `perseverance/2-3_baseline/`: Siamese baseline (MobileNetV2 with contrastive loss, distance-constrained negative sampling, and partial backbone freeze) and dual-encoder retrieval (ResNet18 multi-patch with triplet/InfoNCE and global-grid / local-probe evaluation).
- `docs/`: local data layout guide (`local_data_layout.md`).
