"""Leitura e preparação da base."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_RAW, LEVELS, OBESITY_LEVELS, ORDINAL, SURVEY_SCALE_COLS, TARGET

EXPECTED_COLUMNS = [
    "Gender", "Age", "Height", "Weight", "family_history", "FAVC", "FCVC", "NCP",
    "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "TUE", "CALC", "MTRANS", TARGET,
]


def load_raw(path=DATA_RAW) -> pd.DataFrame:
    """Lê a base original (UCI, 2.111 registros) e valida o esquema."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes na base: {sorted(missing)}")
    if df[EXPECTED_COLUMNS].isna().any().any():
        raise ValueError("A base tem valores nulos inesperados.")
    unknown = set(df[TARGET]) - set(LEVELS)
    if unknown:
        raise ValueError(f"Níveis desconhecidos no alvo: {sorted(unknown)}")
    return df


def flag_synthetic(df: pd.DataFrame) -> pd.Series:
    """Marca os registros com indício de geração sintética.

    Segundo a documentação da UCI, 77% da base foi gerada com SMOTE (Weka) a
    partir de respostas reais. As respostas reais de escala e a idade são números
    inteiros; a interpolação do SMOTE produz frações. Um registro com qualquer
    uma dessas colunas fracionada é tratado como sintético. É uma heurística:
    um registro sintético que, por acaso, caia em valores inteiros não é detectado.
    """
    cols = SURVEY_SCALE_COLS + ["Age"]
    is_int = np.logical_and.reduce([np.isclose(df[c], df[c].round()) for c in cols])
    return pd.Series(~is_int, index=df.index, name="synthetic")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Arredonda as respostas de escala para as categorias do questionário.

    Mesmo tratamento do estudo original: os valores fracionados viram a resposta
    mais próxima (por exemplo, FCVC 2,4 vira 2, "às vezes").
    """
    out = df.copy()
    for col, cats in ORDINAL.items():
        if isinstance(cats[0], (int, np.integer)):
            out[col] = out[col].round().astype(int).clip(min(cats), max(cats))
    out["Age"] = out["Age"].round().astype(int)
    out["Height"] = out["Height"].round(2)
    return out


def bmi(df: pd.DataFrame) -> pd.Series:
    return (df["Weight"] / df["Height"] ** 2).rename("IMC")


def is_obese(y: pd.Series) -> pd.Series:
    """Alvo binário: obesidade (tipos I, II ou III) contra os demais níveis."""
    return y.isin(OBESITY_LEVELS).astype(int).rename("obesidade")
