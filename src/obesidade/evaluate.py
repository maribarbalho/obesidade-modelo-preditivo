"""Avaliação do modelo, com recortes por registros reais e sintéticos."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import LEVELS


def multiclass_summary(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # Os níveis são ordenados: errar por um nível é diferente de errar por quatro.
        "acerto_ate_1_nivel": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    }


def binary_summary(y_true, y_pred, y_prob) -> dict:
    y_true = np.asarray(y_true)
    return {
        "n": int(len(y_true)),
        "prevalencia": float(y_true.mean()),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "acuracia_classe_majoritaria": float(max(y_true.mean(), 1 - y_true.mean())),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precisao": float(precision_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else None,
    }


def recall_by_level(y_true, y_pred, mask) -> pd.DataFrame:
    """Recall por nível, separado entre registros reais e sintéticos."""
    t = pd.DataFrame({"real": np.asarray(y_true), "pred": np.asarray(y_pred), "sintetico": np.asarray(mask)})
    t["acerto"] = t["real"] == t["pred"]
    out = (
        t.groupby(["real", "sintetico"])["acerto"].agg(["size", "mean"]).unstack("sintetico")
    )
    out.columns = [f"{m}_{'sintetico' if s else 'real'}" for m, s in out.columns]
    out.index = [LEVELS[i] for i in out.index]
    return out.reindex(LEVELS)


def confusion(y_true, y_pred, normalize="true") -> list[list[float]]:
    return confusion_matrix(y_true, y_pred, labels=range(len(LEVELS)), normalize=normalize).round(4).tolist()
