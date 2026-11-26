import numpy as np
import pandas as pd
import pytest

from obesidade.config import FEATURES, LEVELS, TARGET
from obesidade.data import flag_synthetic, is_obese, load_raw, prepare
from obesidade.model import build_pipeline, candidates


@pytest.fixture(scope="module")
def raw():
    return load_raw()


def test_schema_and_size(raw):
    assert len(raw) == 2111
    assert set(raw[TARGET]) == set(LEVELS)


def test_weight_is_not_a_feature():
    # O alvo é derivado do IMC; peso como entrada vazaria a resposta.
    assert "Weight" not in FEATURES


def test_synthetic_flag(raw):
    syn = flag_synthetic(raw)
    assert syn.sum() == 1596
    # Nenhum registro de peso normal é sintético na base da UCI.
    assert not syn[raw[TARGET] == "Normal_Weight"].any()


def test_prepare_rounds_scales_to_questionnaire(raw):
    df = prepare(raw)
    assert set(df["FCVC"]) <= {1, 2, 3}
    assert set(df["NCP"]) <= {1, 2, 3, 4}
    assert set(df["FAF"]) <= {0, 1, 2, 3}
    assert df["Age"].dtype.kind == "i"


def test_load_raw_rejects_missing_column(tmp_path, raw):
    path = tmp_path / "bad.csv"
    raw.drop(columns=["Height"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Colunas ausentes"):
        load_raw(path)


def test_binary_target(raw):
    yb = is_obese(raw[TARGET])
    assert yb.sum() == (raw[TARGET].str.startswith("Obesity")).sum()


@pytest.mark.parametrize("smote", [False, True])
def test_pipeline_fits_and_predicts(raw, smote):
    df = prepare(raw).sample(600, random_state=0)
    y = df[TARGET].map(LEVELS.index)
    pipe = build_pipeline(candidates()["Random Forest"], smote=smote).fit(df[FEATURES], y)
    proba = pipe.predict_proba(df[FEATURES].head(5))
    assert proba.shape[1] == y.nunique()
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_pipeline_handles_single_row_input(raw):
    df = prepare(raw)
    y = df[TARGET].map(LEVELS.index)
    pipe = build_pipeline(candidates()["Árvore de decisão"]).fit(df[FEATURES], y)
    row = pd.DataFrame([df[FEATURES].iloc[0].to_dict()])
    assert pipe.predict(row).shape == (1,)
