"""Metrics and the three experiments that feed the report."""

from __future__ import annotations

import gc
import json
import platform
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
)

from .data import PHYSICOCHEMICAL, QUALITY_LEVELS, TARGET
from .features import (
    FEATURES,
    SEED,
    cv_splits,
    deduplicate,
    design_matrix,
    duplicate_mask,
    original_split,
)
from .models import MODEL_BY_KEY, MODELS

# What the original notebook printed, for the reproduction table.
ORIGINAL_REPORTED = {
    "rf_original": {"accuracy": 0.6424, "first5_pred": [5, 5, 7, 7, 6]},
    "nn_original": {"accuracy": 0.5109, "first5_pred": [5, 5, 6, 5, 5]},
    "first5_true": [5, 4, 7, 7, 5],
}

METRICS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "macro_f1": "Macro F1",
    "qwk": "Quadratic weighted kappa",
    "mae": "Mean absolute error",
    "within_one": "Within ±1 accuracy",
}


def score(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=QUALITY_LEVELS, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "within_one": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    }


def cmatrix(y_true, y_pred) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=QUALITY_LEVELS).tolist()


# --------------------------------------------------------------------------- EDA
def describe_data(df: pl.DataFrame) -> dict:
    counts = df.group_by(TARGET).len().sort(TARGET)
    by_colour = df.group_by("category", TARGET).len().sort("category", TARGET)
    alcohol = (
        df.group_by(TARGET)
        .agg(
            pl.col("alcohol").quantile(0.25).alias("q1"),
            pl.col("alcohol").median().alias("median"),
            pl.col("alcohol").quantile(0.75).alias("q3"),
            pl.col("alcohol").mean().alias("mean"),
            pl.len().alias("n"),
        )
        .sort(TARGET)
    )
    corr = {f: float(np.corrcoef(df[f].to_numpy(), df[TARGET].to_numpy())[0, 1]) for f in PHYSICOCHEMICAL}
    dedup = deduplicate(df)
    return {
        "n_rows": df.height,
        "n_white": int((df["category"] == "white").sum()),
        "n_red": int((df["category"] == "red").sum()),
        "n_features": len(PHYSICOCHEMICAL),
        "n_unique": dedup.height,
        "n_duplicates": df.height - dedup.height,
        "quality_counts": {int(q): int(n) for q, n in counts.iter_rows()},
        "quality_by_colour": [
            {"category": c, "quality": int(q), "n": int(n)} for c, q, n in by_colour.iter_rows()
        ],
        "alcohol_by_quality": alcohol.to_dicts(),
        "correlation_with_quality": corr,
        "majority_share": max(counts["len"].to_list()) / df.height,
    }


# ------------------------------------------------------- experiment 1: reproduce
def reproduce(df: pl.DataFrame, log=print) -> dict:
    """Re-run the notebook's two models on the notebook's exact split."""
    X, y = design_matrix(df)
    X_tr, X_te, y_tr, y_te = original_split(X, y)
    out = {"n_train": len(y_tr), "n_test": len(y_te), "first5_true": y_te[:5].tolist(), "models": {}}
    for key in ("rf_original", "nn_original"):
        spec = MODEL_BY_KEY[key]
        t0 = time.perf_counter()
        model = spec.build().fit(X_tr, y_tr)
        pred = model.predict(X_te)
        entry = {
            "name": spec.name,
            "metrics": score(y_te, pred),
            "confusion": cmatrix(y_te, pred),
            "first5_pred": pred[:5].tolist(),
            "reported": ORIGINAL_REPORTED[key],
            "seconds": time.perf_counter() - t0,
        }
        if hasattr(model, "history_"):
            entry["history"] = model.history_
        out["models"][key] = entry
        log(f"  reproduce {spec.name:<28} acc={entry['metrics']['accuracy']:.4f}")
    return out


# ----------------------------------------------------- experiment 2: leakage audit
def leakage_audit(df: pl.DataFrame, log=print) -> dict:
    """How much of the original split's accuracy comes from duplicated wines?"""
    X, y = design_matrix(df)
    X_tr, X_te, y_tr, y_te = original_split(X, y)
    seen = duplicate_mask(X_tr, X_te)
    model = MODEL_BY_KEY["rf_original"].build().fit(X_tr, y_tr)
    pred = model.predict(X_te)

    # Same model and split sizes, but on de-duplicated data.
    Xd, yd = design_matrix(deduplicate(df))
    Xd_tr, Xd_te, yd_tr, yd_te = original_split(Xd, yd)
    pred_d = MODEL_BY_KEY["rf_original"].build().fit(Xd_tr, yd_tr).predict(Xd_te)

    out = {
        "n_test": int(len(y_te)),
        "n_test_seen": int(seen.sum()),
        "acc_all": float(accuracy_score(y_te, pred)),
        "acc_seen": float(accuracy_score(y_te[seen], pred[seen])),
        "acc_unseen": float(accuracy_score(y_te[~seen], pred[~seen])),
        "acc_dedup_split": float(accuracy_score(yd_te, pred_d)),
        "n_dedup_test": int(len(yd_te)),
    }
    log(
        f"  leakage: {out['n_test_seen']}/{out['n_test']} test rows seen in train; "
        f"acc seen={out['acc_seen']:.3f} unseen={out['acc_unseen']:.3f}"
    )
    return out


# --------------------------------------------------- experiment 3: honest benchmark
def benchmark(
    df: pl.DataFrame,
    n_splits: int = 5,
    n_repeats: int = 1,
    models=None,
    log=print,
    cache_dir=None,
):
    """Stratified K-fold CV on de-duplicated data for every model in the zoo.

    With ``cache_dir`` each finished model is saved as ``<key>.json`` and reused on the
    next run with the same protocol, so an interrupted run resumes instead of restarting.
    """
    data = deduplicate(df)
    X, y = design_matrix(data)
    folds = list(cv_splits(y, n_splits=n_splits, n_repeats=n_repeats))
    specs = [m for m in MODELS if models is None or m.key in models]
    protocol = {
        "n_rows": len(y),
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "stratified": True,
        "deduplicated": True,
    }
    results, cached_keys = {}, []
    for i, spec in enumerate(specs, 1):
        fingerprint = {**protocol, "model": repr(spec.build())}  # params change -> retrain
        cached = _load_cached(cache_dir, spec.key, fingerprint)
        if cached is not None:
            results[spec.key] = cached
            cached_keys.append(spec.key)
            log(f"  [{i}/{len(specs)}] {spec.name:<28} cached")
            continue
        fold_scores, t0 = [], time.perf_counter()
        oof_true, oof_pred = [], []
        for j, (tr, te) in enumerate(folds, 1):
            tf0 = time.perf_counter()
            model = spec.build().fit(X[tr], y[tr])
            pred = model.predict(X[te])
            del model
            gc.collect()
            fold_scores.append(score(y[te], pred))
            oof_true.append(y[te])
            oof_pred.append(pred)
            log(
                f"  [{i}/{len(specs)}] {spec.name:<28} fold {j}/{len(folds)} "
                f"acc={fold_scores[-1]['accuracy']:.3f} ({time.perf_counter() - tf0:.0f}s)"
            )
        yt, yp = np.concatenate(oof_true), np.concatenate(oof_pred)
        recall = np.diag(confusion_matrix(yt, yp, labels=QUALITY_LEVELS)) / np.maximum(
            np.bincount(yt, minlength=10)[QUALITY_LEVELS], 1
        )
        results[spec.key] = {
            "name": spec.name,
            "family": spec.family,
            "summary": spec.summary,
            "original": spec.original,
            "folds": fold_scores,
            "mean": {k: float(np.mean([f[k] for f in fold_scores])) for k in METRICS},
            "std": {k: float(np.std([f[k] for f in fold_scores])) for k in METRICS},
            "confusion": cmatrix(yt, yp),
            "recall_by_class": {q: float(r) for q, r in zip(QUALITY_LEVELS, recall, strict=True)},
            "seconds": time.perf_counter() - t0,
        }
        _save_cached(cache_dir, spec.key, fingerprint, results[spec.key])
        m = results[spec.key]["mean"]
        log(
            f"  benchmark {spec.name:<28} acc={m['accuracy']:.3f} "
            f"macroF1={m['macro_f1']:.3f} qwk={m['qwk']:.3f} "
            f"({results[spec.key]['seconds']:.0f}s)"
        )
    return {"protocol": protocol, "models": results, "cached": cached_keys}


def _load_cached(cache_dir, key: str, protocol: dict):
    if cache_dir is None:
        return None
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    blob = json.loads(path.read_text())
    return blob["result"] if blob.get("protocol") == protocol else None


def _save_cached(cache_dir, key: str, protocol: dict, result: dict) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(json.dumps({"protocol": protocol, "result": result}, indent=2))


def importance(df: pl.DataFrame, key: str, log=print) -> dict:
    """Permutation importance of one model on a held-out stratified 25% split."""
    from sklearn.model_selection import train_test_split

    X, y = design_matrix(deduplicate(df))
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=np.where(y == 9, 8, y)
    )
    model = MODEL_BY_KEY[key].build().fit(X_tr, y_tr)
    # In-process on purpose: n_jobs>1 here starts joblib *process* workers, each holding a
    # copy of the model and data. The forest's predict() already uses N_JOBS threads.
    res = permutation_importance(model, X_te, y_te, n_repeats=10, random_state=SEED, scoring="accuracy")
    out = {
        "model": key,
        "features": [
            {"feature": f, "mean": float(m), "std": float(s)}
            for f, m, s in zip(FEATURES, res.importances_mean, res.importances_std, strict=True)
        ],
    }
    out["features"].sort(key=lambda d: d["mean"], reverse=True)
    log(f"  importance ({key}): top = {out['features'][0]['feature']}")
    return out


def environment() -> dict:
    import tensorflow as tf

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(terse=True),
        "numpy": np.__version__,
        "polars": pl.__version__,
        "scikit_learn": sklearn.__version__,
        "tensorflow": tf.__version__,
        "seed": SEED,
    }
