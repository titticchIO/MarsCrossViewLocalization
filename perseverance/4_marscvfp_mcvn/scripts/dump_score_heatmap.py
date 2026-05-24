"""Figure tesi (Cap. 5): heatmap della griglia di score.

Per uno o piu' campioni del test route-buffered calcola la superficie di score
su una griglia regolare centrata sulla posa vera, con due funzioni di score:
  - coseno denso mascherato (MCVN)   -> superficie piccata sul positivo  (Fig. 5.x)
  - census piramidale di feature     -> superficie rumorosa              (Fig. 5.y, ablazione)

Produce (modalita' single-sample, default):
  - <out>_cosine.png      heatmap coseno per i campioni scelti (Fig. principale)
  - <out>_cos_vs_census.png  confronto coseno vs census sullo stesso campione (ablazione)

Modalita' --aggregate (figura RAPPRESENTATIVA, non aneddotica): media le superfici
di score su TUTTI i campioni del CSV (z-score per campione), e produce:
  - <out>_cosine_mean.png        superficie media del coseno (sez. 5.3)
  - <out>_cos_vs_census_mean.png coseno medio vs census medio, scala condivisa (sez. 5.4)

Riusa le funzioni di evaluate_marscvfp_localization.py.

Esempio (aggregato su tutto il test):
  python perseverance/4_marscvfp_mcvn/scripts/dump_score_heatmap.py \
      --csv  perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/splits_route_buffer50m/test.csv \
      --checkpoint perseverance/4_marscvfp_mcvn/log/orr_local_supervised_mcvn_s_allvariants_route_buffer50m/best_measurement.pt \
      --aggregate --out-dir docs/figures

Esempio (single-sample):
  python perseverance/4_marscvfp_mcvn/scripts/dump_score_heatmap.py \
      --csv  perseverance/4_marscvfp_mcvn/mapping/orr_mcvld_all_variants_streamed/splits_route_buffer50m/test_structured.csv \
      --checkpoint perseverance/4_marscvfp_mcvn/log/orr_local_supervised_mcvn_s_allvariants_route_buffer50m/best_measurement.pt \
      --samples 069_1054_NXLRGB_1429_RZS_0691054_ORR_L_45M01CMJ06,072_0542_NXLRGB_1477_RZS_0720542_ORR_L_45M01CMJ04 \
      --out-dir docs/figures
"""
from __future__ import annotations

# --- bootstrap: espone ogni src/ e scripts/ di fase su sys.path ---
import sys as _sys
from pathlib import Path as _Path
_PERS = _Path(__file__).resolve().parents[2]
for _d in (*_PERS.glob("*/src"), *_PERS.glob("*/scripts")):
    if str(_d) not in _sys.path:
        _sys.path.insert(0, str(_d))
# --- fine bootstrap ---

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

import evaluate_marscvfp_localization as ev
from MarsCVFP.pds import PdsRgbRaster, read_hirise_crop_upsampled


def build_grid(orbital, center_sample, center_line, radius_m, step_m, image_size, target_mpp, orbital_mpp):
    """Griglia simmetrica centrata sulla posa vera (offset 0,0 = posa corretta)."""
    values = np.arange(-radius_m, radius_m + 1e-6, step_m, dtype=np.float32)
    offsets = [(float(ds), float(dl)) for dl in values for ds in values]
    candidates = [
        read_hirise_crop_upsampled(
            orbital,
            center_sample=center_sample + ds / orbital_mpp,
            center_line=center_line + dl / orbital_mpp,
            output_size=image_size,
            output_mpp=target_mpp,
            source_mpp=orbital_mpp,
        )
        for ds, dl in offsets
    ]
    return offsets, candidates, values


def grid_image(scores, side):
    g = np.asarray(scores, dtype=np.float64).reshape(side, side)
    g[~np.isfinite(g)] = np.nan
    return g


def plot_heatmap(ax, grid, extent, title, cmap="inferno"):
    im = ax.imshow(grid, origin="lower", extent=extent, cmap=cmap, aspect="equal")
    # posa vera (centro) e posa stimata (argmax)
    flat = grid.copy()
    flat[~np.isfinite(flat)] = -np.inf
    iy, ix = np.unravel_index(int(np.argmax(flat)), flat.shape)
    side = grid.shape[0]
    xs = np.linspace(extent[0], extent[1], side)
    ys = np.linspace(extent[2], extent[3], side)
    ax.scatter([0], [0], marker="+", s=160, c="white", linewidths=2.0, label="posa vera")
    ax.scatter([xs[ix]], [ys[iy]], marker="o", s=70, facecolors="none",
               edgecolors="cyan", linewidths=2.0, label="argmax")
    ax.set_title(title)
    ax.set_xlabel("offset E-O (m)")
    ax.set_ylabel("offset N-S (m)")
    return im


def zscore_grid(grid):
    """Normalizza una griglia (z-score sui pixel validi) cosi' da renderla
    mediabile tra campioni con scale di score diverse: la media riflette la
    *forma* della superficie, non la sua ampiezza assoluta."""
    g = np.array(grid, dtype=np.float64)
    finite = np.isfinite(g)
    if finite.sum() < 2:
        return np.full_like(g, np.nan)
    mu = float(g[finite].mean())
    sd = float(g[finite].std())
    if sd < 1e-9:
        return np.full_like(g, np.nan)
    out = (g - mu) / sd
    out[~finite] = np.nan
    return out


def aggregate_surfaces(model, rows, orbital, transform, device, args, image_size, extent):
    """Media le superfici di score (coseno e census) su TUTTI i campioni del CSV.
    Ogni griglia e' allineata all'offset (0,0) = posa vera, quindi e' sommabile;
    la normalizzazione z-score per campione evita che i campioni ad alto contrasto
    dominino la media. Produce due figure rappresentative (non aneddotiche)."""
    rows_use = rows if args.max_samples <= 0 else rows[: args.max_samples]
    cos_stack, cen_stack = [], []
    for i, r in enumerate(rows_use, 1):
        sid = r["sample_id"]
        try:
            rover_tensor = ev.load_rgb(Path(r["rover_dom_path"]), transform)
            mask_tensor = ev.load_mask(Path(r["valid_mask_path"]), image_size)
            center_line = float(r["map_pixel_line"])
            center_sample = float(r["map_pixel_sample"])
            offsets, candidates, values = build_grid(
                orbital, center_sample, center_line, args.radius_m, args.step_m,
                image_size, args.target_mpp, args.orbital_mpp)
            side = len(values)
            cos = ev.score_with_model(model, rover_tensor, mask_tensor, candidates,
                                      transform, device, args.batch_size, "mcvn_cosine")
            cen = ev.score_with_model(model, rover_tensor, mask_tensor, candidates,
                                      transform, device, args.batch_size, "mcvn_census")
        except Exception as exc:  # campione difettoso: si salta, non si inquina la media
            print(f"[{i}/{len(rows_use)}] SKIP {sid}: {exc}")
            continue
        cos_stack.append(zscore_grid(grid_image(cos, side)))
        cen_stack.append(zscore_grid(grid_image(cen, side)))
        print(f"[{i}/{len(rows_use)}] {sid}")
    if not cos_stack:
        raise SystemExit("Nessun campione aggregato.")
    n = len(cos_stack)
    cos_mean = np.nanmean(np.stack(cos_stack), axis=0)
    cen_mean = np.nanmean(np.stack(cen_stack), axis=0)

    # --- Figura principale (sez. 5.3): superficie media del coseno ---
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = plot_heatmap(ax, cos_mean, extent,
                      f"coseno denso mascherato (media, n={n})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="score normalizzato (z-score) medio")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    out1 = args.out_dir / "score_heatmap_cosine_mean.png"
    fig.savefig(out1, dpi=200, bbox_inches="tight")
    print("Saved:", out1)

    # --- Figura ablazione (sez. 5.4): coseno medio vs census medio, scala condivisa ---
    fig2, (axc, axn) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    vmin = float(min(np.nanmin(cos_mean), np.nanmin(cen_mean)))
    vmax = float(max(np.nanmax(cos_mean), np.nanmax(cen_mean)))
    im_c = plot_heatmap(axc, cos_mean, extent, "(a) coseno denso mascherato")
    im_c.set_clim(vmin, vmax)
    im_n = plot_heatmap(axn, cen_mean, extent, "(b) census piramidale")
    im_n.set_clim(vmin, vmax)
    fig2.colorbar(im_n, ax=[axc, axn], fraction=0.046, pad=0.04,
                  label="score normalizzato (z-score) medio")
    axc.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig2.suptitle(f"Superfici di score medie su {n} campioni del test", y=1.02)
    out2 = args.out_dir / "score_heatmap_cos_vs_census_mean.png"
    fig2.savefig(out2, dpi=200, bbox_inches="tight")
    print("Saved:", out2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--samples", default="", help="sample_id separati da virgola; vuoto = primi N")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--radius-m", type=float, default=12.0)
    ap.add_argument("--step-m", type=float, default=1.0)
    ap.add_argument("--orbital-img", type=Path,
                    default=Path("perseverance/orbit_perseverance/m20_orbital_map.img"))
    ap.add_argument("--orbital-xml", type=Path,
                    default=Path("perseverance/orbit_perseverance/m20_orbital_map.xml"))
    ap.add_argument("--orbital-mpp", type=float, default=0.25)
    ap.add_argument("--target-mpp", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--aggregate", action="store_true",
                    help="media le superfici di score su TUTTI i campioni del CSV (figura rappresentativa)")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="se >0, limita il numero di campioni aggregati (per prove rapide)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_args = ev.load_checkpoint(args.checkpoint, device)
    image_size = int(ckpt_args.get("image_size", 400))
    transform = ev.image_transform(image_size)
    print(f"Loaded checkpoint {args.checkpoint} (image_size={image_size}, device={device})")

    rows = list(csv.DictReader(args.csv.open(newline="", encoding="utf-8")))
    by_id = {r["sample_id"]: r for r in rows}
    if args.samples.strip():
        wanted = [s.strip() for s in args.samples.split(",") if s.strip()]
        chosen = [by_id[s] for s in wanted if s in by_id]
    else:
        chosen = rows[: args.n]
    if not chosen:
        raise SystemExit("Nessun campione selezionato.")

    orbital = PdsRgbRaster(args.orbital_img, args.orbital_xml)
    extent = [-args.radius_m, args.radius_m, -args.radius_m, args.radius_m]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        aggregate_surfaces(model, rows, orbital, transform, device, args,
                           image_size, extent)
        return

    results = []  # (sample_id, cos_grid, census_grid)
    for r in chosen:
        sid = r["sample_id"]
        rover_path = Path(r["rover_dom_path"])
        mask_path = Path(r["valid_mask_path"])
        center_line = float(r["map_pixel_line"])
        center_sample = float(r["map_pixel_sample"])

        rover_np = np.asarray(Image.open(rover_path).convert("RGB").resize((image_size, image_size)))
        mask_np = np.asarray(Image.open(mask_path).convert("L").resize(
            (image_size, image_size), Image.Resampling.NEAREST)) > 127
        rover_tensor = ev.load_rgb(rover_path, transform)
        mask_tensor = ev.load_mask(mask_path, image_size)

        offsets, candidates, values = build_grid(
            orbital, center_sample, center_line, args.radius_m, args.step_m,
            image_size, args.target_mpp, args.orbital_mpp)
        side = len(values)
        print(f"[{sid}] griglia {side}x{side} = {len(candidates)} candidati")

        cos_scores = ev.score_with_model(
            model, rover_tensor, mask_tensor, candidates, transform, device,
            args.batch_size, "mcvn_cosine")
        cen_scores = ev.score_with_model(
            model, rover_tensor, mask_tensor, candidates, transform, device,
            args.batch_size, "mcvn_census")

        results.append((sid, grid_image(cos_scores, side), grid_image(cen_scores, side)))

    # --- Figura principale: heatmap coseno (una colonna per campione) ---
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.0), squeeze=False)
    for ax, (sid, cos_g, _) in zip(axes[0], results):
        im = plot_heatmap(ax, cos_g, extent, sid.split("_RZS_")[0])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="coseno mascherato")
    axes[0][0].legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig.suptitle("Superficie di score del coseno denso mascherato (picco sulla posa vera)", y=1.02)
    fig.tight_layout()
    out1 = args.out_dir / "score_heatmap_cosine.png"
    fig.savefig(out1, dpi=200, bbox_inches="tight")
    print("Saved:", out1)

    # --- Figura ablazione: coseno vs census sullo stesso campione ---
    sid, cos_g, cen_g = results[0]
    fig2, (axc, axn) = plt.subplots(1, 2, figsize=(9.2, 4.0))
    im_c = plot_heatmap(axc, cos_g, extent, "(a) coseno denso mascherato")
    fig2.colorbar(im_c, ax=axc, fraction=0.046, pad=0.04)
    im_n = plot_heatmap(axn, cen_g, extent, "(b) census piramidale")
    fig2.colorbar(im_n, ax=axn, fraction=0.046, pad=0.04)
    axc.legend(loc="upper right", fontsize=8, framealpha=0.85)
    fig2.suptitle(f"Confronto delle superfici di score ({sid.split('_RZS_')[0]})", y=1.02)
    fig2.tight_layout()
    out2 = args.out_dir / "score_heatmap_cos_vs_census.png"
    fig2.savefig(out2, dpi=200, bbox_inches="tight")
    print("Saved:", out2)


if __name__ == "__main__":
    main()
