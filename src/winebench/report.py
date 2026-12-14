"""Render ``results.json`` into one self-contained static HTML page."""

from __future__ import annotations

from importlib.resources import files

from jinja2 import Environment, StrictUndefined

from . import charts
from .data import QUALITY_LEVELS
from .evaluate import METRICS

REPO_URL = "https://github.com/mauposad/wine-quality-benchmarking"
AUTHOR = {"handle": "mauposad", "github": "https://github.com/mauposad"}

HALF_W = 440  # width of a half-column card's chart, so its 12px text renders at 12px

FAMILY_CLASS = {
    "Baseline": "s-muted",
    "Linear": "s3",
    "Neural network": "s2",
    "Tree ensemble": "s1",
}
LOWER_IS_BETTER = {"mae"}


def _pct(v: float, d: int = 1) -> str:
    return f"{v * 100:.{d}f}%"


def build_context(r: dict) -> dict:
    data, rep, leak, bench = r["data"], r["reproduction"], r["leakage"], r["benchmark"]
    models = bench["models"]
    # leaderboard: sorted by accuracy, baseline pinned last
    order = sorted(models, key=lambda k: (k == "majority", -models[k]["mean"]["accuracy"]))
    best_key = order[0]
    best_f1_key = max(models, key=lambda k: models[k]["mean"]["macro_f1"])
    best_qwk_key = max(models, key=lambda k: models[k]["mean"]["qwk"])
    baseline_acc = models["majority"]["mean"]["accuracy"]

    for k in models:
        models[k]["key"] = k
    leaderboard = [models[k] for k in order]
    metric_best = {}
    for m in METRICS:
        pick = min if m in LOWER_IS_BETTER else max
        metric_best[m] = pick(models, key=lambda k: models[k]["mean"][m])

    # ---- charts
    q_labels = [str(q) for q in QUALITY_LEVELS]
    by_c = {(d["category"], d["quality"]): d["n"] for d in data["quality_by_colour"]}
    chart_quality = charts.stacked_columns(
        q_labels,
        [
            ("White", "s1", [by_c.get(("white", q), 0) for q in QUALITY_LEVELS]),
            ("Red", "s2", [by_c.get(("red", q), 0) for q in QUALITY_LEVELS]),
        ],
        "Number of wines per quality score, stacked by colour",
    )
    chart_alcohol = charts.ranges(
        [
            {
                "label": f"Quality {d['quality']}",
                "lo": d["q1"],
                "mid": d["median"],
                "hi": d["q3"],
                "n": d["n"],
            }
            for d in data["alcohol_by_quality"]
        ],
        "Alcohol by quality: median and interquartile range",
        "Alcohol (% vol)",
        w=HALF_W,
    )
    corr_rows = sorted(data["correlation_with_quality"].items(), key=lambda kv: -abs(kv[1]))
    chart_corr = charts.hbars(
        [{"label": f, "value": v, "cls": "s1" if v >= 0 else "s4"} for f, v in corr_rows],
        "Pearson correlation of each feature with quality",
        pct=False,
        digits=2,
        xmin=-0.5,
        xmax=0.5,
        w=HALF_W,
        label_w=130,
    )

    nn = rep["models"]["nn_original"]
    hist = nn["history"]
    chart_nn_curve = charts.lines(
        [("Training", "s1", hist["loss"]), ("Validation", "s2", hist["val_loss"])],
        "Original network: cross-entropy loss per epoch",
    )

    chart_leak = charts.hbars(
        [
            {
                "label": "Test wines seen in training",
                "value": leak["acc_seen"],
                "cls": "s4",
                "tip": f"{leak['n_test_seen']:,} rows: {_pct(leak['acc_seen'])}",
            },
            {
                "label": "All test wines (as reported)",
                "value": leak["acc_all"],
                "cls": "s-muted",
                "tip": f"{leak['n_test']:,} rows: {_pct(leak['acc_all'])}",
            },
            {
                "label": "Test wines never seen",
                "value": leak["acc_unseen"],
                "cls": "s1",
                "tip": f"{leak['n_test'] - leak['n_test_seen']:,} rows: {_pct(leak['acc_unseen'])}",
            },
            {
                "label": "Same split, de-duplicated",
                "value": leak["acc_dedup_split"],
                "cls": "s1",
                "tip": f"{leak['n_dedup_test']:,} rows: {_pct(leak['acc_dedup_split'])}",
            },
        ],
        "Original random forest accuracy, split by whether the test wine leaked",
        xmin=0,
        xmax=1,
        label_w=220,
    )

    chart_leaderboard = charts.hbars(
        [
            {
                "label": models[k]["name"],
                "value": models[k]["mean"]["accuracy"],
                "err": models[k]["std"]["accuracy"],
                "cls": FAMILY_CLASS[models[k]["family"]],
                "tip": f"{models[k]['name']}: {_pct(models[k]['mean']['accuracy'])} ± {_pct(models[k]['std']['accuracy'])}",
            }
            for k in order
        ],
        "Cross-validated accuracy by model (mean ± 1 sd across folds)",
        xmin=0,
        xmax=0.7,
        ref=(baseline_acc, "Majority-class baseline"),
        highlight=models[best_key]["name"],
        w=HALF_W,
        label_w=168,
    )
    chart_f1 = charts.hbars(
        [
            {
                "label": models[k]["name"],
                "value": models[k]["mean"]["macro_f1"],
                "err": models[k]["std"]["macro_f1"],
                "cls": FAMILY_CLASS[models[k]["family"]],
            }
            for k in sorted(models, key=lambda k: -models[k]["mean"]["macro_f1"])
        ],
        "Cross-validated macro F1 by model",
        pct=False,
        digits=3,
        xmin=0,
        xmax=0.5,
        highlight=models[best_f1_key]["name"],
        w=HALF_W,
        label_w=168,
    )

    conf = {
        k: charts.confusion(models[k]["confusion"], q_labels, f"Confusion matrix: {models[k]['name']}")
        for k in (best_key, "nn_original")
    }

    imp = r["importance"]
    chart_importance = charts.hbars(
        [{"label": d["feature"], "value": d["mean"], "err": d["std"], "cls": "s1"} for d in imp["features"]],
        "Permutation importance: drop in accuracy when a feature is shuffled",
        digits=1,
        label_w=170,
    )

    recall_rows = []
    for q in QUALITY_LEVELS:
        recall_rows.append(
            {
                "quality": q,
                "n": data["quality_counts"].get(str(q), data["quality_counts"].get(q, 0)),
                "values": [
                    models[k]["recall_by_class"][str(q)]
                    if str(q) in models[k]["recall_by_class"]
                    else models[k]["recall_by_class"].get(q, 0.0)
                    for k in order
                ],
            }
        )

    return {
        "r": r,
        "data": data,
        "rep": rep,
        "leak": leak,
        "bench": bench,
        "models": models,
        "order": order,
        "leaderboard": leaderboard,
        "best": models[best_key],
        "best_f1": models[best_f1_key],
        "best_qwk": models[best_qwk_key],
        "metric_best": metric_best,
        "metrics": METRICS,
        "lower_is_better": LOWER_IS_BETTER,
        "baseline_acc": baseline_acc,
        "corr_rows": corr_rows,
        "recall_rows": recall_rows,
        "env": r["environment"],
        "imp": imp,
        "repo_url": REPO_URL,
        "author": AUTHOR,
        "pct": _pct,
        "family_class": FAMILY_CLASS,
        "chart": {
            "quality": chart_quality,
            "alcohol": chart_alcohol,
            "corr": chart_corr,
            "nn_curve": chart_nn_curve,
            "leak": chart_leak,
            "leaderboard": chart_leaderboard,
            "f1": chart_f1,
            "conf": conf,
            "importance": chart_importance,
        },
    }


def render(results: dict) -> str:
    env = Environment(autoescape=True, undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
    template = env.from_string(files("winebench").joinpath("templates/report.html.j2").read_text())
    return template.render(**build_context(results))
