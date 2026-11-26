"""Figuras estáticas para o README (geradas a partir de reports/metrics.json).

Uso: python -m obesidade.figures
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import FIGURES_DIR, LEVEL_LABELS_PT, LEVELS, REPORTS_DIR  # noqa: E402

BG, PANEL, INK, MUTED, GRID = "#03070d", "#07111f", "#e2e8f0", "#94a3b8", "#1a2a42"
C_REAL, C_SINT = "#3987e5", "#d95926"


def _style(ax):
    ax.set_facecolor(BG)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def recall_real_vs_synthetic(m: dict, path):
    rec = {r["nivel"]: r for r in m["recall_por_nivel"]}
    labels = [LEVEL_LABELS_PT[lv] for lv in LEVELS]
    real = [rec[lv]["mean_real"] for lv in LEVELS]
    synt = [rec[lv]["mean_sintetico"] if rec[lv]["mean_sintetico"] == rec[lv]["mean_sintetico"] else np.nan
            for lv in LEVELS]
    x = np.arange(len(LEVELS))
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=BG)
    _style(ax)
    ax.bar(x - 0.2, real, 0.38, color=C_REAL, label="Registros reais")
    ax.bar(x + 0.2, synt, 0.38, color=C_SINT, label="Registros sintéticos")
    ax.set_xticks(x, labels, color=MUTED)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, labelcolor=INK, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
    ax.set_title("Recall por nível na validação cruzada", color=INK, loc="left", pad=28, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=BG)
    plt.close(fig)


def headline(m: dict, path):
    vals = [m["cv"]["geral"]["acuracia"], m["cv"]["sinteticos"]["acuracia"], m["cv"]["reais"]["acuracia"],
            m["somente_reais"]["acuracia_classe_majoritaria"]]
    names = ["Base inteira", "Só sintéticos", "Só reais", "Chute “peso normal”\n(nos reais)"]
    colors = [MUTED, C_SINT, C_REAL, GRID]
    fig, ax = plt.subplots(figsize=(9, 3.4), facecolor=BG)
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=colors, height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.01, yi, f"{v * 100:.1f}%".replace(".", ","), va="center", color=INK, fontsize=10)
    ax.set_yticks(y, names, color=INK)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Acurácia do Random Forest (7 níveis, validação cruzada)", color=INK, loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=BG)
    plt.close(fig)


def main():
    m = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    headline(m, FIGURES_DIR / "acuracia_real_vs_sintetico.png")
    recall_real_vs_synthetic(m, FIGURES_DIR / "recall_por_nivel.png")
    print(f"Figuras salvas em {FIGURES_DIR}")


if __name__ == "__main__":
    main()
