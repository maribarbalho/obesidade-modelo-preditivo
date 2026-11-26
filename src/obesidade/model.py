"""Pipeline de pré-processamento e modelos candidatos."""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import BINARY, NOMINAL, NUMERIC, ORDINAL, SEED


def build_preprocessor(exclude: tuple[str, ...] = ()) -> ColumnTransformer:
    """Substitui as cinco classes próprias do estudo original por um único
    ColumnTransformer: escala, codificação ordinal, binária e one-hot.
    `exclude` remove variáveis (usado no teste de sensibilidade)."""
    ordinal = {k: v for k, v in ORDINAL.items() if k not in exclude}
    binary = {k: v for k, v in BINARY.items() if k not in exclude}
    numeric = [c for c in NUMERIC if c not in exclude]
    nominal = [c for c in NOMINAL if c not in exclude]
    return ColumnTransformer(
        [
            ("num", MinMaxScaler(), numeric),
            ("ord", OrdinalEncoder(categories=list(ordinal.values())), list(ordinal)),
            ("bin", OrdinalEncoder(categories=list(binary.values())), list(binary)),
            ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def candidates() -> dict:
    return {
        "Regressão logística": LogisticRegression(max_iter=2000, random_state=SEED),
        "Árvore de decisão": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.9, eval_metric="mlogloss", random_state=SEED, n_jobs=-1,
        ),
    }


def build_pipeline(estimator, smote: bool = False, exclude: tuple[str, ...] = ()) -> Pipeline:
    """Pipeline completo. O SMOTE, quando usado, fica *dentro* do pipeline e
    roda só nos dados de treino de cada fold (no estudo original ele era
    aplicado antes da validação cruzada, o que vaza informação entre folds)."""
    steps = [("prep", build_preprocessor(exclude))]
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("model", estimator))
    return Pipeline(steps)
