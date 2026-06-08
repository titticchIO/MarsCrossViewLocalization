# PaperTransGeo replica

This package implements the paper-style TransGeo setup used for the Zenodo
planetary cross-view dataset.

## Core training

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python -m PaperTransGeo.train_transgeo `
  --paper-preset `
  --train-csv zenodo_crossview_pairs\mapping\synthetic_rgb_train.csv `
  --val-csv zenodo_crossview_pairs\mapping\synthetic_rgb_val.csv `
  --num-workers 8 `
  --output-dir log\paper_transgeo_synthetic_rgb
```

The `--paper-preset` option sets:

- `--backbone transgeo_deit_small_distilled`
- `--loss soft_triplet_cosine`
- `--optimizer asam`
- `--sam-rho 0.05`
- `--sam-adaptive`
- `--epochs 500`
- `--batch-size 32`
- `--lr 1e-5`
- `--scheduler cosine`
- `--alpha 20`
- `--image-size 256`
- `--embedding-dim 32`

Train the real-only RGB baseline:

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python -m PaperTransGeo.train_transgeo `
  --paper-preset `
  --train-csv zenodo_crossview_pairs\mapping\real_rgb_train.csv `
  --val-csv zenodo_crossview_pairs\mapping\real_rgb_val.csv `
  --num-workers 8 `
  --output-dir log\paper_transgeo_real_rgb
```

Fine-tune the synthetic RGB model on real RGB, as described in the paper:

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python -m PaperTransGeo.train_transgeo `
  --paper-preset `
  --train-csv zenodo_crossview_pairs\mapping\real_rgb_train.csv `
  --val-csv zenodo_crossview_pairs\mapping\real_rgb_val.csv `
  --init-checkpoint log\paper_transgeo_synthetic_rgb\best_val_top1.pt `
  --num-workers 8 `
  --output-dir log\paper_transgeo_synthetic_rgb_finetune_real_rgb
```

Train the synthetic-mask model:

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python -m PaperTransGeo.train_transgeo `
  --paper-preset `
  --train-csv zenodo_crossview_pairs\mapping\synthetic_mask_train.csv `
  --val-csv zenodo_crossview_pairs\mapping\synthetic_mask_val.csv `
  --num-workers 8 `
  --output-dir log\paper_transgeo_synthetic_mask
```

## Paper table evaluation

After training the expected checkpoints, run:

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python .\perseverance\5_particle_filter_transgeo\scripts\evaluate_paper_transgeo_table.py
```

The script evaluates the same retrieval cases reported in the paper and writes a
summary CSV with top-1, top-5, top-1%, top-20%, MRR, mean rank, and mean
similarity separation.

## LLMDet + SAM2 masks

```powershell
python .\perseverance\5_particle_filter_transgeo\scripts\generate_paper_transgeo_masks.py `
  --csv zenodo_crossview_pairs\mapping\real_rgb_val.csv `
  --mode llmdet_sam2 `
  --output-dir zenodo_crossview_pairs\generated_masks\real_val_llmdet_sam2 `
  --output-csv zenodo_crossview_pairs\mapping\real_llmdet_sam2_val.csv
```

The defaults match the paper settings where specified: prompt `rock .`, LLMDet
thresholds `0.2`, SAM2 model `facebook/sam2-hiera-large`, and SAM2 grid baseline
parameters `32`, `0.95`, `0.97`, `0.95`, `0`.

## Raw data and particle filter

Download the validation raw configurations from Zenodo into `zenodo_crossview_pairs\raw\` and build or provide a trajectory CSV with columns:

```text
time,x_m,y_m,bearing_rad,ground_relpath
```

Run the particle-filter evaluator with a full rectified aerial map:

```powershell
$env:PYTHONPATH = "perseverance\5_particle_filter_transgeo\src"
python .\perseverance\5_particle_filter_transgeo\scripts\evaluate_paper_transgeo_particle_filter.py `
  --checkpoint log\paper_transgeo_synthetic_plus_real_rgb\best_val_top1.pt `
  --trajectory-csv mapping\paper_transgeo_trajectories\004_R01.csv `
  --aerial-map zenodo_crossview_pairs\raw\configuration-004\...\AES-rectified.png `
  --map-meters-per-pixel 0.001 `
  --output mapping\paper_transgeo_particle_filter\004_R01_known_start.csv
```
