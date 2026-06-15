# perseverance/

Main codebase and experimental results for **Perseverance**, organized by **development phase**.
Within each phase, files are grouped by role (`mapping/`, `scripts/`, `src/`, `log/`).

## Phases

| Phase | Directory | Scope | `src/` |
|-------|-----------|-------|--------|
| 1 | `1_dataset/` | Perseverance Dataset A construction (NavCam + HiRISE): splits, crops, caches | — |
| 2–3 | `2-3_baseline/` | Siamese (MobileNetV2) + dual-encoder Retrieval (ResNet18) baselines | `Siamese`, `Retrieval` |
| 4 | `4_marscvfp_mcvn/` | Local supervised MCVN on ORR/RZS orthophotos (main contribution) + `ablation_test/` | `MarsCVFP` |
| 5 | `5_particle_filter_transgeo/` | Sequential extensions: Particle Filter & PaperTransGeo on PDS NavCam | `PaperTransGeo` |
| — | `_shared/` | Shared utilities (`src/training_history.py`) and generic PDS download helpers | `training_history` |

Subfolder layout inside each phase:
- `mapping/` — versioned CSV manifests, dataset splits, and evaluation tables
- `scripts/` — runnable entry points (dataset building, training, evaluation, plotting)
- `src/` — phase Python packages (imported as `from MarsCVFP...`, `from Retrieval...`, etc.)
- `log/` — training runs and checkpoints (gitignored)

## Local Binary Data (gitignored)

- `perseverance/orbit_perseverance/` — HiRISE orbital mosaic, DEM, and generated crops (gitignored).
- `rover_perseverance/`, `cache/` — local rover imagery and resized caches at repo root (or on secondary storage; see `docs/local_data_layout.md`), referenced by manifests using root-relative paths.

## Running Scripts

From the repository root with your Python environment active:

```powershell
python perseverance\4_marscvfp_mcvn\scripts\train_orr_local_supervised.py --help
```

Each entry-point script includes a lightweight `sys.path` bootstrap that adds all phase `*/src` and `*/scripts` directories (resolved from `perseverance/`), so cross-phase imports work directly without extra `PYTHONPATH` configuration.
