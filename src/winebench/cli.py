"""Command line entry point: ``winebench {data,run,report,all}``."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .runtime import limit_threads

limit_threads()  # must run before numpy / sklearn / tensorflow are imported
os.environ.setdefault("PYTHONHASHSEED", "1693")

DEFAULT_DATA = Path("data/raw")
DEFAULT_RESULTS = Path("results/results.json")
DEFAULT_REPORT = Path("docs/index.html")


def cmd_data(args) -> None:
    from .data import ensure_raw, load_combined

    ensure_raw(args.data_dir)
    df = load_combined(args.data_dir)
    print(
        f"ok: {df.height} rows ({(df['category'] == 'white').sum()} white, "
        f"{(df['category'] == 'red').sum()} red), checksums verified"
    )


def cmd_run(args) -> None:
    from . import evaluate as ev
    from .data import load_combined

    t0 = time.perf_counter()
    df = load_combined(args.data_dir)
    print("1/4 describing data")
    results = {"environment": ev.environment(), "data": ev.describe_data(df)}
    print("2/4 reproducing the original notebook")
    results["reproduction"] = ev.reproduce(df)
    print("3/4 auditing train/test leakage")
    results["leakage"] = ev.leakage_audit(df)
    print(f"4/4 benchmarking ({args.folds}-fold x {args.repeats} CV on de-duplicated data)")
    models = args.models.split(",") if args.models else None
    cache = None if args.no_cache else args.results.parent / "cache"
    results["benchmark"] = ev.benchmark(df, args.folds, args.repeats, models, cache_dir=cache)
    ranked = sorted(
        (k for k in results["benchmark"]["models"] if k != "majority"),
        key=lambda k: results["benchmark"]["models"][k]["mean"]["accuracy"],
        reverse=True,
    )
    tree_best = next(k for k in ranked if results["benchmark"]["models"][k]["family"] == "Tree ensemble")
    results["importance"] = ev.importance(df, tree_best)
    # Report what a fresh run costs: models restored from cache count at their original fit time.
    bench = results["benchmark"]
    cached_s = sum(bench["models"][k]["seconds"] for k in bench.pop("cached"))
    results["environment"]["runtime_seconds"] = time.perf_counter() - t0 + cached_s

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.results} in {results['environment']['runtime_seconds']:.0f}s")


def cmd_report(args) -> None:
    from .report import render

    results = json.loads(args.results.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(results), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="winebench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, results=True):
        sp.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        if results:
            sp.add_argument("--results", type=Path, default=DEFAULT_RESULTS)

    sp = sub.add_parser("data", help="download + verify the UCI CSVs")
    common(sp, results=False)
    sp.set_defaults(func=cmd_data)

    for name, helptext in (("run", "run every experiment"), ("all", "data + run + report")):
        sp = sub.add_parser(name, help=helptext)
        common(sp)
        sp.add_argument("--folds", type=int, default=5)
        sp.add_argument("--repeats", type=int, default=2)
        sp.add_argument("--models", help="comma-separated subset of model keys")
        sp.add_argument(
            "--no-cache", action="store_true", help="ignore results/cache/ and retrain every model"
        )
        sp.add_argument("--out", type=Path, default=DEFAULT_REPORT)
        sp.set_defaults(func=cmd_run if name == "run" else None)

    sp = sub.add_parser("report", help="render results JSON to static HTML")
    sp.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    sp.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    sp.set_defaults(func=cmd_report)

    import sys

    sys.stdout.reconfigure(line_buffering=True)
    args = p.parse_args(argv)
    if args.cmd == "all":
        cmd_data(args)
        cmd_run(args)
        cmd_report(args)
    else:
        args.func(args)
