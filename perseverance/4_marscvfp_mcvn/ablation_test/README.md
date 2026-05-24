# ablation_test — MCVN Localization & Classical Baselines (Phase 4)

Ablation runs for ORR orthophoto localization (`*_RZS_*_ORR_*`): each row logs localization error (`error_m`) and confidence indicators (`confidence_*`) across `score_mode` and `selection_mode` configurations.

| File | `score_mode` | `selection_mode` | Rows |
|------|--------------|------------------|------|
| `cosine.csv` | `mcvn_cosine` | `argmax` | 1326 |
| `smooth_argmax.csv` | `mcvn_census` | `smooth_argmax` | 3504 |
| `sift.csv` | `sift` | `argmax` | 1656 |

### Aligned Comparison on the *Route-Buffered* Split (`rb50_*`)

Aggregated by `perseverance/4_marscvfp_mcvn/scripts/build_rb50_ablation_table.py` on the same 83-pose test split (4 directions E/N/NE/SE, windows 25/30/40 m; proposed MCVN predictions are in `../mapping/orr_mcvld/rb83_cosine_argmax.csv`):

- `rb50_rgb_ncc_4dir.csv` — grayscale Normalized Cross-Correlation (NCC)
- `rb50_rgb_hybrid_4dir.csv` — classical hybrid baseline (Census + High-Pass + Gradient)
- `rb50_sift_4dir.csv` — SIFT keypoint matching
- `rb50_orb_4dir.csv` — ORB keypoint matching
- `rb50_summary.csv` — aggregated localization metrics (median, mean, SR@1)

Key columns: `error_m` (error in meters), `best_score`/`selected_score`, `*_offset_*_m` (estimated sample/line offsets), and `confidence_*` (`p_max`, `peakiness`, `entropy_norm`, `ess`, `score_margin`, `score_z`, `top2_distance_m`, `top5_spread_m`).
