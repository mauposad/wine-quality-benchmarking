"""Model zoo. Every model exposes ``fit(X, y)`` / ``predict(X)`` on integer quality labels."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import QUALITY_LEVELS
from .features import SEED
from .runtime import N_JOBS, configure_tensorflow


class KerasMLP(BaseEstimator, ClassifierMixin):
    """The notebook's network: 13 -> Dense(15, tanh) -> Dense(20, relu) -> softmax(7).

    ``scale=False, early_stopping=False`` is the original configuration
    (raw features, 100 epochs, batch 50, Keras holding out 40% for validation).
    """

    def __init__(
        self,
        scale: bool = False,
        early_stopping: bool = False,
        epochs: int = 100,
        batch_size: int = 50,
        validation_split: float = 0.4,
        seed: int = SEED,
    ):
        self.scale = scale
        self.early_stopping = early_stopping
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.seed = seed

    @staticmethod
    def _tf():
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        configure_tensorflow(tf)
        tf.get_logger().setLevel("ERROR")
        return tf

    def fit(self, X, y):
        tf = self._tf()
        keras = tf.keras
        # Free graphs/weights left by earlier fits: without this, every CV fold's model
        # stays alive in TensorFlow's global state and memory grows fold after fold.
        keras.backend.clear_session()
        keras.utils.set_random_seed(self.seed)  # python, numpy and tf RNGs
        tf.config.experimental.enable_op_determinism()

        self.scaler_ = StandardScaler().fit(X) if self.scale else None
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        index = {q: i for i, q in enumerate(QUALITY_LEVELS)}
        Y = keras.utils.to_categorical([index[v] for v in y], num_classes=len(QUALITY_LEVELS))

        model = keras.Sequential(
            [
                keras.Input(shape=(X.shape[1],)),
                keras.layers.Dense(15, activation="tanh"),
                keras.layers.Dense(20, activation="relu"),
                keras.layers.Dense(len(QUALITY_LEVELS), activation="softmax"),
            ]
        )
        model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
        callbacks = []
        if self.early_stopping:
            callbacks.append(
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
            )
        hist = model.fit(
            Xs,
            Y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=callbacks,
            verbose=0,
        )
        self.model_ = model
        self.history_ = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self.classes_ = np.array(QUALITY_LEVELS)
        return self

    def predict_proba(self, X):
        Xs = self.scaler_.transform(X) if self.scaler_ is not None else X
        return self.model_.predict(Xs, verbose=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RoundedRegressor(BaseEstimator, ClassifierMixin):
    """Treat quality as ordinal: regress the score, then round to the nearest level."""

    def __init__(self, n_estimators: int = 300, seed: int = SEED):
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, X, y):
        self.reg_ = RandomForestRegressor(
            n_estimators=self.n_estimators, random_state=self.seed, n_jobs=N_JOBS
        ).fit(X, y)
        return self

    def predict(self, X):
        pred = np.rint(self.reg_.predict(X)).astype(int)
        return np.clip(pred, QUALITY_LEVELS[0], QUALITY_LEVELS[-1])


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    summary: str
    build: Callable[[], object]
    original: bool = False


MODELS: list[ModelSpec] = [
    ModelSpec(
        "majority",
        "Majority class",
        "Baseline",
        "Always predicts the most common score (6). The floor every model must beat.",
        lambda: DummyClassifier(strategy="most_frequent"),
    ),
    ModelSpec(
        "logreg",
        "Logistic regression",
        "Linear",
        "Standardised features, multinomial logistic regression.",
        lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)),
    ),
    ModelSpec(
        "nn_original",
        "Neural net (original)",
        "Neural network",
        "The notebook's 15-20-7 MLP: unscaled inputs, 100 epochs, 40% held out.",
        lambda: KerasMLP(scale=False, early_stopping=False),
        original=True,
    ),
    ModelSpec(
        "nn_scaled",
        "Neural net (scaled)",
        "Neural network",
        "Same architecture with standardised inputs and early stopping on validation loss.",
        lambda: KerasMLP(scale=True, early_stopping=True, epochs=300, validation_split=0.2),
    ),
    ModelSpec(
        "rf_original",
        "Random forest (original)",
        "Tree ensemble",
        "The notebook's RandomForestClassifier(n_estimators=100, random_state=1693).",
        lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=N_JOBS),
        original=True,
    ),
    ModelSpec(
        "extra_trees",
        "Extra trees",
        "Tree ensemble",
        "500 extremely randomised trees.",
        lambda: ExtraTreesClassifier(n_estimators=500, random_state=SEED, n_jobs=N_JOBS),
    ),
    ModelSpec(
        "hgb",
        "Gradient boosting",
        "Tree ensemble",
        "HistGradientBoostingClassifier (LightGBM-style), early stopping on 10% of training data.",
        lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=500, early_stopping=True, random_state=SEED
        ),
    ),
    ModelSpec(
        "rf_ordinal",
        "Random forest (ordinal)",
        "Tree ensemble",
        "Regresses the score and rounds - respects that a 5 is closer to a 6 than to a 9.",
        lambda: RoundedRegressor(),
    ),
]

MODEL_BY_KEY = {m.key: m for m in MODELS}
