"""Treina, compara e audita os modelos. Gera `reports/metrics.json`.

Uso: python -m obesidade.train
"""

from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from .config import FEATURES, LEVELS, QUESTIONS_PT, REPORTS_DIR, SEED, TARGET
from .data import flag_synthetic, is_obese, load_raw, prepare
from .evaluate import binary_summary, confusion, multiclass_summary, recall_by_level
from .model import build_pipeline, candidates

warnings.filterwarnings("ignore", category=UserWarning)

# Hiperparâmetros escolhidos pelo GridSearch do estudo original.
RF_ORIGINAL = dict(
    n_estimators=400, max_depth=20, max_features="sqrt", min_samples_leaf=1,
    min_samples_split=2, bootstrap=False, random_state=SEED, n_jobs=-1,
)


def final_estimator():
    return RandomForestClassifier(**RF_ORIGINAL)


def load_xy():
    raw = load_raw()
    synthetic = flag_synthetic(raw)
    df = prepare(raw)
    X = df[FEATURES]
    y = df[TARGET].map(LEVELS.index).rename("nivel")
    return raw, X, y, synthetic


def compare_models(X, y, cv) -> list[dict]:
    rows = []
    models = {**candidates(), "Random Forest (parâmetros do estudo)": final_estimator()}
    for name, est in models.items():
        for smote in (False, True):
            r = cross_validate(
                build_pipeline(clone(est), smote), X, y, cv=cv,
                scoring=["accuracy", "balanced_accuracy", "f1_macro"], n_jobs=1,
            )
            rows.append({
                "modelo": name, "smote": smote,
                "acuracia_media": float(r["test_accuracy"].mean()),
                "acuracia_dp": float(r["test_accuracy"].std()),
                "acuracia_balanceada": float(r["test_balanced_accuracy"].mean()),
                "f1_macro": float(r["test_f1_macro"].mean()),
            })
            print(f"  {name:38s} smote={smote!s:5s} acc={rows[-1]['acuracia_media']:.3f}")
    return rows


def main() -> dict:
    t0 = time.time()
    raw, X, y, synthetic = load_xy()
    syn = synthetic.to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    m: dict = {"base": {
        "registros": int(len(raw)),
        "duplicados_exatos": int(raw.duplicated().sum()),
        "sinteticos": int(syn.sum()),
        "reais": int((~syn).sum()),
        "por_nivel": {
            lvl: {"reais": int(((raw[TARGET] == lvl) & ~synthetic).sum()),
                  "sinteticos": int(((raw[TARGET] == lvl) & synthetic).sum())}
            for lvl in LEVELS
        },
    }}

    # 1. Reprodução do estudo original: holdout 80/20 estratificado.
    X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
        X, y, syn, test_size=0.2, random_state=SEED, stratify=y)
    pipe = build_pipeline(final_estimator()).fit(X_tr, y_tr)
    p_te = pipe.predict(X_te)
    m["holdout"] = {
        "geral": multiclass_summary(y_te, p_te),
        "reais": multiclass_summary(y_te[~s_te], p_te[~s_te]),
        "sinteticos": multiclass_summary(y_te[s_te], p_te[s_te]),
    }

    # 2. Comparação de modelos com validação cruzada (SMOTE dentro de cada fold).
    print("Comparando modelos (CV 5 folds)...")
    m["comparacao"] = compare_models(X, y, cv)
    m["baseline_classe_majoritaria"] = float(
        cross_validate(build_pipeline(DummyClassifier()), X, y, cv=cv)["test_score"].mean())

    # 3. Auditoria: previsões fora da amostra separadas por real x sintético.
    pred = cross_val_predict(build_pipeline(final_estimator()), X, y, cv=cv)
    m["cv"] = {
        "geral": multiclass_summary(y, pred),
        "reais": multiclass_summary(y[~syn], pred[~syn]),
        "sinteticos": multiclass_summary(y[syn], pred[syn]),
    }
    m["recall_por_nivel"] = recall_by_level(y, pred, syn).round(4).reset_index(names="nivel").to_dict("records")
    m["matriz_confusao"] = {"geral": confusion(y, pred), "reais": confusion(y[~syn], pred[~syn])}

    # 3a. Só com os registros reais (3 folds: há níveis com 3 a 11 registros).
    cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    yr = y[~syn]
    keep = yr.map(yr.value_counts()) >= 3
    pr = cross_val_predict(build_pipeline(final_estimator()), X[~syn][keep], yr[keep], cv=cv3)
    m["somente_reais"] = {
        **multiclass_summary(yr[keep], pr),
        "acuracia_classe_majoritaria": float(yr[keep].value_counts(normalize=True).iloc[0]),
    }

    # 3b. Treino só com sintéticos, teste nos reais.
    p_sr = build_pipeline(final_estimator()).fit(X[syn], y[syn]).predict(X[~syn])
    m["treino_sintetico_teste_real"] = multiclass_summary(y[~syn], p_sr)

    # 3c. Um modelo consegue distinguir real de sintético a partir das variáveis?
    p_det = cross_val_predict(build_pipeline(final_estimator()), X, synthetic.astype(int), cv=cv,
                              method="predict_proba")[:, 1]
    from sklearn.metrics import roc_auc_score
    m["detector_sintetico_auc"] = float(roc_auc_score(syn, p_det))

    # 4. Pergunta do desafio em formato binário: obesidade (I a III) sim ou não.
    yb = is_obese(raw[TARGET]).to_numpy()
    prob_b = cross_val_predict(build_pipeline(final_estimator()), X, yb, cv=cv, method="predict_proba")[:, 1]
    pred_b = (prob_b >= 0.5).astype(int)
    m["binario"] = {
        "geral": binary_summary(yb, pred_b, prob_b),
        "reais": binary_summary(yb[~syn], pred_b[~syn], prob_b[~syn]),
        "sinteticos": binary_summary(yb[syn], pred_b[syn], prob_b[syn]),
    }

    # 5. Importância por permutação no holdout.
    imp = permutation_importance(pipe, X_te, y_te, n_repeats=20, random_state=SEED, scoring="accuracy")
    m["importancia"] = sorted(
        [{"variavel": f, "rotulo": QUESTIONS_PT[f], "queda_acuracia": float(v), "dp": float(s)}
         for f, v, s in zip(FEATURES, imp.importances_mean, imp.importances_std)],
        key=lambda d: -d["queda_acuracia"],
    )

    # 6. Sensibilidade: sem Gênero e FCVC, as variáveis com artefatos mais fortes
    #    (Obesidade III quase só com mulheres que "sempre" comem vegetais;
    #    Obesidade II quase só com homens).
    m["artefatos"] = {
        "genero_por_nivel": pd.crosstab(raw[TARGET], raw["Gender"]).reindex(LEVELS).to_dict("index"),
        "fcvc_sinteticos_obesidade_iii": prepare(raw).loc[
            synthetic & (raw[TARGET] == "Obesity_Type_III"), "FCVC"].value_counts().to_dict(),
    }
    abl_pipe = build_pipeline(final_estimator(), exclude=("Gender", "FCVC"))
    p_abl = cross_val_predict(abl_pipe, X, y, cv=cv)
    m["sem_genero_fcvc"] = {
        "geral": multiclass_summary(y, p_abl),
        "reais": multiclass_summary(y[~syn], p_abl[~syn]),
        "sinteticos": multiclass_summary(y[syn], p_abl[syn]),
    }
    m["artefatos"]["fcvc_sinteticos_obesidade_iii"] = {
        int(k): int(v) for k, v in m["artefatos"]["fcvc_sinteticos_obesidade_iii"].items()}

    m["niveis"] = LEVELS
    m["tempo_execucao_s"] = round(time.time() - t0, 1)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Métricas salvas em {REPORTS_DIR / 'metrics.json'} ({m['tempo_execucao_s']} s)")
    return m


if __name__ == "__main__":
    main()
