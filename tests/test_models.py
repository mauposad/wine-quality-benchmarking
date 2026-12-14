import numpy as np
import pytest

from winebench.evaluate import score
from winebench.features import design_matrix, original_split
from winebench.models import MODEL_BY_KEY, MODELS, KerasMLP


def test_random_forest_reproduces_notebook_exactly(df):
    X, y = design_matrix(df)
    X_tr, X_te, y_tr, y_te = original_split(X, y)
    pred = MODEL_BY_KEY["rf_original"].build().fit(X_tr, y_tr).predict(X_te)
    assert round(score(y_te, pred)["accuracy"], 4) == 0.6424
    assert pred[:5].tolist() == [5, 5, 7, 7, 6]


def test_score_perfect_and_off_by_one():
    y = np.array([3, 5, 6, 9])
    perfect = score(y, y)
    assert perfect["accuracy"] == 1 and perfect["mae"] == 0 and perfect["qwk"] == 1
    off = score(y, y + 1)
    assert off["accuracy"] == 0 and off["within_one"] == 1 and off["mae"] == 1


def test_every_model_key_is_unique():
    assert len({m.key for m in MODELS}) == len(MODELS)


@pytest.mark.parametrize("key", [m.key for m in MODELS if not isinstance(m.build(), KerasMLP)])
def test_sklearn_models_fit_and_predict_valid_labels(df, key):
    # Drop the rare scores (3 and 9): a 400-row sample can hold a single example of one,
    # which a stratified internal validation split (HistGradientBoosting) cannot divide.
    X, y = design_matrix(df.filter(df["quality"].is_between(4, 8)).sample(600, seed=0))
    pred = MODEL_BY_KEY[key].build().fit(X[:400], y[:400]).predict(X[400:])
    assert set(np.unique(pred)) <= set(range(3, 10))


@pytest.mark.slow
def test_keras_mlp_smoke(df):
    X, y = design_matrix(df.sample(400, seed=0))
    model = KerasMLP(scale=True, epochs=2).fit(X, y)
    assert len(model.history_["loss"]) == 2
    assert model.predict(X[:10]).shape == (10,)
