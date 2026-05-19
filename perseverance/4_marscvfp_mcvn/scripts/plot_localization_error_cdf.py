"""Figura tesi (Cap. 5): CDF dell'errore di localizzazione sul test route-buffered.

Per ciascun metodo traccia la frazione di stime con errore <= x, mettendo in pool
tutte le pose, le tre finestre e le quattro direzioni del test del Dataset B (83 pose).
Il modello proposto usa il checkpoint ufficiale (rb83_cosine_argmax.csv); i baseline
non appresi vengono dai rispettivi run, filtrati allo stesso split di test.

Uso (dalla root del repo):
    python perseverance/4_marscvfp_mcvn/scripts/plot_localization_error_cdf.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
MAP = PHASE / "mapping" / "orr_mcvld"
ABL = PHASE / "ablation_test"
TEST_SPLIT = MAP / "splits_route_buffer50m" / "test.csv"
OUTPUT = PHASE.parents[1] / "docs" / "figures" / "orr_localization_error_cdf.png"

# label -> (file sorgente, ...); ordine = ordine in legenda.
SOURCES = {
    "Proposto": [MAP / "rb83_cosine_argmax.csv"],
    "NCC": [ABL / "rb50_rgb_ncc_4dir.csv"],
    "Ibrida": [ABL / "rb50_rgb_hybrid_4dir.csv"],
    "High-pass": [
        MAP / "route_buffer50m_rgb_test_hard_complement_localization.csv",
        MAP / "route_buffer50m_rgb_test_structured_localization.csv",
    ],
    "SIFT": [ABL / "rb50_sift_4dir.csv"],
}


def read_rows(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def errors_for(files, test_ids):
    merged = {}
    for path in files:
        for r in read_rows(path):
            if r["sample_id"] not in test_ids:
                continue
            key = (r["sample_id"], r["bias_m"], r["search_m"], r.get("direction", ""))
            try:
                merged.setdefault(key, float(r["error_m"]))
            except (TypeError, ValueError):
                continue
    return np.asarray(sorted(merged.values()), dtype=float)


# Stile per metodo: tutte le curve continue, distinte dal colore.
STYLES = {
    "Proposto":  dict(color="C0", ls="-", lw=2.4),
    "NCC":       dict(color="C1", ls="-", lw=1.8),
    "Ibrida":    dict(color="C2", ls="-", lw=1.8),
    "High-pass": dict(color="C3", ls="-", lw=1.8),
    "SIFT":      dict(color="C4", ls="-", lw=1.8),
}


def main():
    test_ids = {r["sample_id"] for r in read_rows(TEST_SPLIT)}
    fig, ax = plt.subplots(figsize=(7, 4.4))
    # Asse limitato alla regione metrica: la tesi riguarda l'errore <= 1 m, ed e'
    # li' che si concentra la salita del modello proposto. Gli errori grandi delle
    # baseline (mediane 7-24 m) sono gia' quantificati nella Tabella 5.1.
    xmax = 3.0
    x = np.linspace(0, xmax, 600)

    for label, files in SOURCES.items():
        e = errors_for(files, test_ids)
        if e.size == 0:
            print(f"[skip] {label}: nessun dato")
            continue
        cdf = np.searchsorted(e, x, side="right") / e.size
        ax.plot(x, cdf, label=label, **STYLES.get(label, {}))
        print(f"{label}: n={e.size}  SR@1={np.mean(e <= 1.0):.3f}")

    ax.axvline(1.0, color="0.6", ls="--", lw=1)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("errore di localizzazione $x$ (m)")
    ax.set_ylabel(r"frazione di stime con errore $\leq x$")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.005)
    ax.legend(loc="center right", fontsize=9)

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"), bbox_inches="tight")  # vettoriale per la tesi
    fig.savefig(OUTPUT, dpi=200, bbox_inches="tight")             # PNG di anteprima
    print(f"Saved: {OUTPUT.with_suffix('.pdf')} and {OUTPUT}")


if __name__ == "__main__":
    main()
