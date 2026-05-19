"""Figura tesi (Cap. 5, sez. confidenza): curva confidenza -> accuratezza.

Ordina le stime per indicatore di confidenza decrescente e traccia SR@1 e
errore medio in funzione della frazione accettata, mettendo in pool tutte le
finestre del test route-buffered (coerente con la Tabella di sezione 5.5).

Uso (dalla root del repo):
    python perseverance/4_marscvfp_mcvn/scripts/plot_confidence_accuracy.py \
        --csv perseverance/4_marscvfp_mcvn/mapping/orr_mcvld/rb83_cosine_argmax.csv \
        --output docs/figures/confidence_accuracy.png

NB: usare rb83_cosine_argmax.csv (996 stime, SR@1 0,91), la stessa fonte della
Tabella di sezione 5.5. NON usare ablation_test/cosine.csv (eval diversa, SR@1 0,86).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METRICS = {
    "confidence_score_margin": "margine di punteggio",
    "confidence_p_max": r"$p_{\max}$",
    "confidence_score_z": "z-score",
}


def load(path: Path):
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))

    def col(key):
        out = []
        for r in rows:
            v = r.get(key, "")
            try:
                f = float(v)
            except (TypeError, ValueError):
                f = math.nan
            out.append(f)
        return np.asarray(out, dtype=float)

    error = col("error_m")
    metrics = {k: col(k) for k in METRICS}
    return error, metrics


def curve(error, conf, threshold=1.0, n=60):
    """SR@threshold e errore medio sulle frazioni piu' confidenti."""
    valid = np.isfinite(error) & np.isfinite(conf)
    error, conf = error[valid], conf[valid]
    order = np.argsort(conf)[::-1]
    error = error[order]
    fracs = np.linspace(1.0, 0.05, n)
    sr, mean_err = [], []
    total = error.size
    for f in fracs:
        keep = max(1, int(round(total * f)))
        sub = error[:keep]
        sr.append(float(np.mean(sub <= threshold)))
        mean_err.append(float(np.mean(sub)))
    return fracs, np.asarray(sr), np.asarray(mean_err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threshold-m", type=float, default=1.0)
    args = ap.parse_args()

    error, metrics = load(args.csv)

    fig, (ax_sr, ax_err) = plt.subplots(1, 2, figsize=(10, 4.0))
    colors = plt.cm.viridis(np.linspace(0.1, 0.75, len(METRICS)))

    for (key, label), c in zip(METRICS.items(), colors):
        fracs, sr, mean_err = curve(error, metrics[key], args.threshold_m)
        x = fracs * 100.0
        ax_sr.plot(x, sr, color=c, lw=2, label=label)
        ax_err.plot(x, mean_err, color=c, lw=2, label=label)

    # SR@1 complessivo (frazione 100%) come riferimento.
    sr_all = float(np.mean(error[np.isfinite(error)] <= args.threshold_m))

    ax_sr.axhline(sr_all, color="0.5", ls="--", lw=1)
    ax_sr.annotate(
        f"SR@1 = {sr_all:.2f} (tutte)",
        xy=(100, sr_all), xytext=(62, sr_all - 0.06),
        color="0.35", fontsize=9,
    )
    ax_sr.set_xlabel("frazione di stime accettate (%)")
    ax_sr.set_ylabel(f"SR@{args.threshold_m:g} m")
    ax_sr.set_ylim(min(sr_all - 0.05, 0.7), 1.005)
    ax_sr.set_title("(a) tasso di successo")
    ax_sr.grid(True, alpha=0.3)
    ax_sr.legend(loc="lower left", fontsize=9)

    ax_err.set_xlabel("frazione di stime accettate (%)")
    ax_err.set_ylabel("errore medio (m)")
    ax_err.set_title("(b) errore medio")
    ax_err.grid(True, alpha=0.3)
    ax_err.set_ylim(bottom=0)
    ax_err.legend(loc="upper left", fontsize=9)

    # 100% (tutte) a sinistra, selezione via via piu' stringente verso destra.
    for ax in (ax_sr, ax_err):
        ax.invert_xaxis()

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Saved: {args.output}  (SR@1 all = {sr_all:.3f})")


if __name__ == "__main__":
    main()
