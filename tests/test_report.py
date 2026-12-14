import json
import re
from pathlib import Path

import pytest

from winebench import charts
from winebench.report import render

RESULTS = Path("results/results.json")


def test_nice_ticks():
    assert charts.nice_ticks(0, 2836) == [0, 500, 1000, 1500, 2000, 2500, 3000]


def test_confusion_svg_has_tooltip_per_cell():
    svg = charts.confusion([[1, 0], [2, 3]], ["a", "b"], "t")
    assert svg.count("<title>") == 4


@pytest.mark.skipif(not RESULTS.exists(), reason="run `winebench run` first")
def test_report_is_self_contained():
    html = render(json.loads(RESULTS.read_text()))
    assert html.startswith("<!DOCTYPE html>")
    assert "<script" not in html  # no JS at all
    assert not re.search(r"<link[^>]+stylesheet", html)
    assert html.count("<svg") >= 8
