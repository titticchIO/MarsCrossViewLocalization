# Mars Cross-View Localization

**Cross-view localization on Mars using rover orthophotos and orbital imagery**

B.Sc. Thesis Project in Computer Science — Sapienza University of Rome (2025/2026)  
**Author:** Flavio Mattoni · **Co-advisor:** Dr. Marco Raoul Marini

---

## Overview

Mars lacks a Global Navigation Satellite System (GNSS), and onboard visual odometry accumulates drift on the order of ${\sim}2\%$ of the distance traveled. To bound this drift, a rover must periodically re-localize against a known orbital reference map (the HiRISE mosaic of Jezero Crater, ${\sim}0.25\text{ m/px}$).

This repository contains the full codebase, dataset/split manifests, and experimental results, built entirely from **public NASA Planetary Data System (PDS) data** for the **Perseverance** rover (with an initial exploratory phase on **Curiosity / S5Mars**).

The experimental pipeline follows three main stages:

1. **Cross-view dataset construction** with anti-leakage spatial (*route-buffered*, 50 m) splits:
   - **Dataset A**: 2,995 perspective NavCam panoramas from Perseverance paired with HiRISE orbital crops ($2048\times 2048$ px).
   - **Dataset B**: 1,657 rover orthophotos (**ORR/RZS**, 552 unique poses along the Jezero traverse) already projected into nadir view, paired with HiRISE crops ($0.25\text{ m/px}$ upsampled $5\times$ to $0.05\text{ m/px}$, $400\times 400$ px).
2. **Preliminary baselines (perspective ground view → orbit)** — a **Siamese network** (MobileNetV2, contrastive loss) and a **dual-encoder retrieval** model (ResNet18, multi-patch, triplet/InfoNCE). These experiments isolate the bottleneck caused by the *perspective gap*: retrieval frequently identifies the right coarse region (Top-5 $0.48$, Top-10 $0.63$ across 77 distinct locations), yet in local search the mean selected position remains ${\sim}18.5\text{ m}$ away despite a candidate within ${\sim}2\text{ m}$.
3. **Main contribution (ORR/RZS orthophotos → HiRISE)** — the perspective gap is removed by operating on rover orthophotos and framing localization as a **local measurement model** around the odometric prior. The hybrid CNN+ViT backbone **MCVN** (inspired by MarsCVFP), trained in a **local supervised** regime with hard negatives at 5/10/15 m and evaluated via masked dense cosine similarity on a 1 m sliding-window grid, achieves **sub-meter** median accuracy and provides a **confidence score** to filter unreliable fixes.

![Example Dataset B triplet: rover orthophoto, validity mask, and HiRISE crop](docs/figures/example_triplet_B.png)

---

## Main Results (Dataset B — *route-buffered* test set, 83 poses)

Sliding-window evaluation (4 bias directions per pose, 1 m grid step, 996 total test cases):

| Method | 25 m window (5 m bias) SR@1 | 30 m window (10 m bias) SR@1 | 40 m window (20 m bias) SR@1 | Median error | Mean error |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Local supervised MCVN (proposed)** | **0.90** | **0.91** | **0.91** | **0.10–0.71 m** | **1.20–2.01 m** |
| Grayscale NCC | 0.41 | 0.41 | 0.38 | 7.22–10.63 m | 6.96–13.95 m |
| Hybrid classical (Census + High-Pass + Gradient) | 0.33 | 0.45 | 0.39 | 3.89–8.30 m | 6.71–13.43 m |
| High-Pass NCC | 0.08 | 0.14 | 0.09 | 9.54–19.71 m | 9.80–20.23 m |
| SIFT (keypoint matching) | 0.00 | 0.00 | 0.00 | 12.90–24.05 m | 12.46–23.77 m |

**Confidence filtering (`score_margin`, 996 aggregated estimates):**
- Full test set (100%): **SR@1 = 0.91** (mean error 1.49 m)
- Most confident top 75%: **SR@1 = 0.98** (mean error 0.38 m)
- Most confident top 50%: **SR@1 = 1.00** (mean error 0.10 m)

![Perseverance traverse and route-buffered spatial split coverage](docs/figures/coverage_map_line_splitB.png)

---

## Repository Structure

```text
MarsCrossViewLocalization/
├── perseverance/                     # Main codebase, manifests, and results (Perseverance)
│   ├── 1_dataset/                    # Dataset A construction (NavCam + HiRISE), splits, and cache
│   ├── 2-3_baseline/                 # Preliminary baselines: Siamese (MobileNetV2) and Retrieval (ResNet18)
│   ├── 4_marscvfp_mcvn/              # Main contribution: ORR/RZS, local supervised MCVN, ablations, confidence
│   ├── 5_particle_filter_transgeo/   # Sequential extensions: Particle Filter and PaperTransGeo on PDS NavCam
│   └── _shared/                      # Shared utilities (training history logger, PDS download helpers)
├── curiosity/                        # Initial exploratory phase on MSL Curiosity / S5Mars
├── docs/                             # Local data layout guide, key figures, and architecture diagrams
│   ├── figures/                      # Dataset examples, traverse split map, and baseline plots
│   └── diagrams/                     # Architecture SVG diagrams
├── requirements.txt                  # Python dependencies (core + optional)
└── README.md
```

For phase-level details, see [`perseverance/README.md`](perseverance/README.md), [`curiosity/README.md`](curiosity/README.md), and [`docs/local_data_layout.md`](docs/local_data_layout.md).

---

## Setup & Usage

### 1. Python Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Raw PDS raster products (`m20_orbital_map.img`, raw RZS orthophotos, rover images) and training checkpoints (`*.pt`) are excluded from Git due to size; their expected local layout is documented in [`docs/local_data_layout.md`](docs/local_data_layout.md).

### 2. Running Scripts

Every script under `perseverance/<phase>/scripts/` includes a `sys.path` bootstrap and can be executed directly from the repository root:

```powershell
# Local supervised MCVN training (Phase 4)
python perseverance\4_marscvfp_mcvn\scripts\train_orr_local_supervised.py --help

# Sliding-window localization evaluation (MCVN / classical baselines)
python perseverance\4_marscvfp_mcvn\scripts\evaluate_marscvfp_localization.py --help

# Confidence analysis on saved localization predictions
python perseverance\4_marscvfp_mcvn\scripts\analyze_localization_confidence.py --help

# Siamese / Retrieval baselines (Phases 2-3)
python perseverance\2-3_baseline\scripts\evaluate_retrieval_best.py --help
```

---

## Key References

- V. Franchi, E. Ntagiou, *Planetary Rover Localisation via Surface and Orbital Image Matching*, IEEE Aerospace Conference (AERO), 2022.
- Y. Kou et al., *Cross-View Localization Based on Few-Shot Learning for Mars Rover via MarsCVFP Guidance*, Remote Sensing 18(4):668, 2026.
- J. Nash et al., *Censible: A Robust and Practical Global Localization Framework for Planetary Surface Missions*, IEEE ICRA, 2024.
