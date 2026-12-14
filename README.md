# Wine Quality Benchmarking

[![ci](https://github.com/mauposad/wine-quality-benchmarking/actions/workflows/ci.yml/badge.svg)](https://github.com/mauposad/wine-quality-benchmarking/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.12-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**📊 Live report: https://mauposad.github.io/wine-quality-benchmarking/**

I started from a one-off classroom notebook (a Keras network and a random forest predicting
wine quality) and rebuilt it as a reproducible, tested Python package. Rebuilding it exposed a
flaw in the original evaluation, and the project became a benchmark with an honest protocol.

## Highlights

- **Reproduced the original exactly.** Rebuilt from the public UCI files, the notebook's random
  forest scores 64.24% with the same first five predictions.
- **Found leakage in the original evaluation.** 1,177 of 6,497 wines are exact duplicates. On the
  original split, the forest scored 100% on the 652 test wines it had already seen in training,
  but only 55.3% on new ones.
- **Re-benchmarked 8 models honestly.** On de-duplicated data with 5-fold stratified CV repeated
  twice, extra trees leads at 57.7% accuracy (macro F1 0.273). An ordinal random forest has the
  best quadratic weighted kappa (0.531). The majority-class baseline scores 43.7%.
- **Fixed the original network.** Standardising its inputs and adding early stopping takes the
  same architecture from 46.6% to 54.6%.
- **Engineered to be rerun.** One command, pinned dependencies, checksummed data, cached
  per-model results, tests and CI, and a static report with no JavaScript.

## What's in the report

1. **Reproduction:** the notebook's exact 50/50 split, rebuilt from the public UCI files. The
   random forest matches to four decimals, including its first five predictions.
2. **Leakage audit:** how much of the original accuracy came from duplicated wines.
3. **Benchmark:** 8 models (majority baseline, logistic regression, the original and a scaled
   neural net, the original random forest, extra trees, gradient boosting, and an ordinal
   random-forest regressor) on de-duplicated data with repeated stratified 5-fold CV.
4. **Error analysis:** confusion matrices, per-class recall, and permutation importance.
5. **Revisiting the original conclusions:** what did and didn't hold up.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the locked dependencies.

```bash
git clone https://github.com/mauposad/wine-quality-benchmarking.git
cd wine-quality-benchmarking
make all     # data -> experiments -> results/results.json -> docs/index.html
make test    # unit tests, incl. the exact random-forest reproduction
```

| Command | What it does | Time |
|---|---|---|
| `uv run winebench data` | Download (if missing) and SHA-256-verify the UCI CSVs | seconds |
| `uv run winebench run` | All experiments → `results/results.json` | ~12 min (16-core laptop, 4 threads) |
| `uv run winebench report` | Render `docs/index.html` from the JSON | < 1 s |
| `uv run winebench all` | All of the above | |

Options: `--folds`, `--repeats`, `--models logreg,hgb,...` to run a subset.

Resource limits: thread pools are capped at `WINEBENCH_JOBS` (default 4), and the Keras
session is cleared between fits, so a full run stays under about 1.5 GB of RAM. `make run`
also runs it inside a memory-capped cgroup when systemd is available (`MEM_MAX=4G` by
default). Each finished benchmark model is cached in `results/cache/`, so an interrupted run
resumes where it stopped (`--no-cache` retrains everything).

## Project layout

```
src/winebench/
  data.py        download + checksum + load (in the original row order)
  features.py    design matrix, original split, de-duplication, CV folds
  models.py      model zoo, incl. a sklearn-style wrapper around the Keras MLP
  evaluate.py    metrics and the reproduction / leakage / benchmark experiments
  charts.py      dependency-free inline-SVG charts
  report.py      results.json -> context for the template
  templates/report.html.j2
tests/           pytest: data integrity, exact reproduction, metrics, report
data/raw/        UCI CSVs (CC BY 4.0), committed for offline runs
results/         results.json from the last full run
docs/index.html  the generated report, served by GitHub Pages
```

## Reproducibility notes

- Seed `1693` everywhere (Python, NumPy, scikit-learn, TensorFlow), with TensorFlow op
  determinism enabled.
- Tree, linear and baseline models are deterministic, and the random forest reproduces the
  notebook exactly. Neural-network results are deterministic on a given machine and
  TensorFlow build but can move slightly across hardware or versions.
- CI re-renders the page from the committed `results.json` and fails if `docs/index.html` is
  stale.

## Data

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data
mining from physicochemical properties.* Decision Support Systems 47(4):547–553, 2009.
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/186/wine+quality), CC BY 4.0.
