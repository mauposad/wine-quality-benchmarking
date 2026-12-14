"""Tiny dependency-free SVG chart helpers.

Charts are emitted as inline ``<svg>`` so the report is one self-contained HTML
file. Colours are CSS classes bound to custom properties (light + dark themes
live in the template). Every mark carries a ``<title>`` for a native hover
tooltip, and every chart in the report is paired with a table of its numbers.
"""

from __future__ import annotations

import math
from html import escape

# Sequential blue ramp (light -> dark) used for heat cells.
BLUE_RAMP = [
    "#f3f8fe",
    "#cce3fd",
    "#b6d5f8",
    "#9dc8f7",
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]

FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def _t(x) -> str:
    return escape(str(x), quote=True)


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo or 1.0
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    for step in (s * mag for s in (0.5, 1, 2, 2.5, 5, 10, 20)):
        ticks = [round(math.floor(lo / step) * step, 10)]
        while ticks[-1] < hi - step * 1e-9:  # the last tick must reach the data maximum
            ticks.append(round(ticks[-1] + step, 10))
        if len(ticks) <= n + 2:  # smallest round step that doesn't crowd the axis
            return ticks
    return ticks


def _fmt(v: float, pct: bool = False, digits: int = 0) -> str:
    if pct:
        return f"{v * 100:.{digits}f}%"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.{digits}f}" if digits else f"{v:g}"


def _rounded_top_bar(x, y, w, h, r=4) -> str:
    """Column path with rounded data-end (top) and a square baseline."""
    r = min(r, w / 2, h)
    return (
        f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
        f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z"
    )


def _rounded_right_bar(x, y, w, h, r=4) -> str:
    """Horizontal bar with rounded data-end (right) and a square baseline."""
    r = min(r, h / 2, abs(w))
    if w < 0:  # bar grows left: round the left end
        x0 = x + w
        return (
            f"M{x:.1f},{y:.1f} H{x0 + r:.1f} Q{x0:.1f},{y:.1f} {x0:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x0:.1f},{y + h:.1f} {x0 + r:.1f},{y + h:.1f} H{x:.1f} Z"
        )
    return (
        f"M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
        f"V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"
    )


def _svg(w, h, body, label) -> str:
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{_t(label)}" '
        f'class="chart" {FONT} font-size="12">{body}</svg>'
    )


# ----------------------------------------------------------------- column chart
def stacked_columns(categories, series, title, y_label="Wines", w=640, h=300) -> str:
    """series: list of (name, css_class, values). Stacked with a 2px surface gap."""
    ml, mr, mt, mb = 66, 12, 16, 40  # room for "3,000" tick labels beside the axis title
    pw, ph = w - ml - mr, h - mt - mb
    totals = [sum(s[2][i] for s in series) for i in range(len(categories))]
    ticks = nice_ticks(0, max(totals))
    top = ticks[-1]
    band = pw / len(categories)
    bw = min(40, band * 0.6)
    out = []
    for t in ticks:
        y = mt + ph - t / top * ph
        out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" class="tick">{_fmt(t)}</text>')
    for i, cat in enumerate(categories):
        x = ml + band * i + (band - bw) / 2
        base = mt + ph
        n_series = len(series)
        for j, (name, cls, vals) in enumerate(series):
            v = vals[i]
            if v <= 0:
                continue
            hgt = v / top * ph
            gap = 2 if j > 0 else 0
            is_top = all(series[k][2][i] <= 0 for k in range(j + 1, n_series))
            y = base - hgt
            tip = f"Quality {cat} · {name}: {v:,}"
            if is_top:
                d = _rounded_top_bar(x, y, bw, max(hgt - gap, 0.5))
                out.append(f'<path d="{d}" class="{cls}"><title>{_t(tip)}</title></path>')
            else:
                out.append(
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{max(hgt - gap, 0.5):.1f}" '
                    f'class="{cls}"><title>{_t(tip)}</title></rect>'
                )
            base = y
        out.append(
            f'<text x="{x + bw / 2:.1f}" y="{base - 6:.1f}" text-anchor="middle" class="val">{totals[i]:,}</text>'
        )
        out.append(
            f'<text x="{x + bw / 2:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{_t(cat)}</text>'
        )
    out.append(f'<line x1="{ml}" x2="{w - mr}" y1="{mt + ph}" y2="{mt + ph}" class="axis"/>')
    out.append(
        f'<text x="{ml + pw / 2}" y="{h - 4}" text-anchor="middle" class="axis-title">Quality score</text>'
    )
    out.append(
        f'<text transform="translate(12,{mt + ph / 2}) rotate(-90)" text-anchor="middle" class="axis-title">{_t(y_label)}</text>'
    )
    return _svg(w, h, "".join(out), title)


# --------------------------------------------------------------- horizontal bars
def hbars(
    rows,
    title,
    pct=True,
    digits=1,
    w=640,
    row_h=30,
    label_w=190,
    ref=None,
    xmin=None,
    xmax=None,
    highlight=None,
) -> str:
    """rows: list of dicts {label, value, err?, cls?, note?}. Signed values allowed.

    ref: optional (value, name) dashed reference line.
    """
    ml, mr, mt, mb = label_w, 64, 8, 28
    h = mt + mb + row_h * len(rows)
    pw = w - ml - mr
    vals = [r["value"] for r in rows]
    errs = [r.get("err", 0) or 0 for r in rows]
    lo = min(0.0, *(v - e for v, e in zip(vals, errs, strict=True))) if xmin is None else xmin
    hi = (
        max(*(v + e for v, e in zip(vals, errs, strict=True)), ref[0] if ref else 0) if xmax is None else xmax
    )
    ticks = nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), ticks[-1]

    def sx(v):
        return ml + (v - lo) / (hi - lo) * pw

    out = []
    for t in ticks:
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{mt}" y2="{h - mb}" class="grid"/>')
        out.append(
            f'<text x="{sx(t):.1f}" y="{h - mb + 16}" text-anchor="middle" class="tick">{_fmt(t, pct, 0)}</text>'
        )
    bh = min(18, row_h * 0.6)
    for i, r in enumerate(rows):
        yc = mt + row_h * i + row_h / 2
        cls = r.get("cls", "s1")
        weight = ' font-weight="600"' if highlight and r["label"] == highlight else ""
        out.append(
            f'<text x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end" class="label"{weight}>{_t(r["label"])}</text>'
        )
        x0, x1 = sx(0), sx(r["value"])
        d = _rounded_right_bar(x0, yc - bh / 2, x1 - x0, bh)
        tip = r.get("tip") or f"{r['label']}: {_fmt(r['value'], pct, digits)}"
        out.append(f'<path d="{d}" class="{cls}"><title>{_t(tip)}</title></path>')
        e = r.get("err")
        if e:
            out.append(
                f'<line x1="{sx(r["value"] - e):.1f}" x2="{sx(r["value"] + e):.1f}" y1="{yc:.1f}" y2="{yc:.1f}" class="whisker"/>'
            )
        tx = max(x1, sx(r["value"] + (e or 0))) + 6 if r["value"] >= 0 else min(x1, x0) - 6
        anchor = "start" if r["value"] >= 0 else "end"
        if r["value"] < 0:
            tx = x0 + 6
            anchor = "start"
        out.append(
            f'<text x="{tx:.1f}" y="{yc + 4:.1f}" text-anchor="{anchor}" class="val">{_fmt(r["value"], pct, digits)}</text>'
        )
    out.append(f'<line x1="{sx(0):.1f}" x2="{sx(0):.1f}" y1="{mt}" y2="{h - mb}" class="axis"/>')
    if ref:
        rx = sx(ref[0])
        out.append(
            f'<line x1="{rx:.1f}" x2="{rx:.1f}" y1="{mt - 2}" y2="{h - mb}" class="ref">'
            f"<title>{_t(ref[1])}: {_fmt(ref[0], pct, digits)}</title></line>"
        )
    return _svg(w, h, "".join(out), title)


# ------------------------------------------------------------------ line chart
def lines(series, title, x_label="Epoch", y_label="Loss", w=640, h=280) -> str:
    """series: list of (name, css_class, ys). x is 1..n. Names labelled at line ends."""
    ml, mr, mt, mb = 52, 120, 14, 40
    pw, ph = w - ml - mr, h - mt - mb
    n = max(len(s[2]) for s in series)
    all_y = [v for s in series for v in s[2]]
    ticks = nice_ticks(min(all_y), max(all_y))
    lo, hi = ticks[0], ticks[-1]

    def sx(i):
        return ml + (i - 1) / max(n - 1, 1) * pw

    def sy(v):
        return mt + ph - (v - lo) / (hi - lo) * ph

    out = []
    for t in ticks:
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 8}" y="{sy(t) + 4:.1f}" text-anchor="end" class="tick">{t:g}</text>')
    for t in nice_ticks(1, n, 5):
        if 1 <= t <= n:
            out.append(
                f'<text x="{sx(t):.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{int(t)}</text>'
            )
    ends = []
    for name, cls, ys in series:
        pts = " ".join(f"{sx(i + 1):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        out.append(f'<polyline points="{pts}" class="line {cls}-stroke"/>')
        ex, ey = sx(len(ys)), sy(ys[-1])
        out.append(
            f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" class="{cls} dot"><title>{_t(name)}: {ys[-1]:.3f} at epoch {len(ys)}</title></circle>'
        )
        ends.append([ey, name, ys[-1]])
        # invisible per-point hit targets for hover values
        step = max(1, len(ys) // 50)
        for i in range(0, len(ys), step):
            out.append(
                f'<circle cx="{sx(i + 1):.1f}" cy="{sy(ys[i]):.1f}" r="6" class="hit">'
                f"<title>{_t(name)} · epoch {i + 1}: {ys[i]:.3f}</title></circle>"
            )
    ends.sort()
    for k in range(1, len(ends)):  # keep end labels at least 16px apart
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 16)
    for ey, name, last in ends:
        out.append(f'<text x="{ml + pw + 10}" y="{ey + 4:.1f}" class="label">{_t(name)} {last:.2f}</text>')
    out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}" class="axis"/>')
    out.append(
        f'<text x="{ml + pw / 2}" y="{h - 4}" text-anchor="middle" class="axis-title">{_t(x_label)}</text>'
    )
    out.append(
        f'<text transform="translate(12,{mt + ph / 2}) rotate(-90)" text-anchor="middle" class="axis-title">{_t(y_label)}</text>'
    )
    return _svg(w, h, "".join(out), title)


# ------------------------------------------------------------- range + dot plot
def ranges(rows, title, x_label, w=640, row_h=30) -> str:
    """rows: {label, lo, mid, hi, n}. IQR bar with median dot."""
    ml, mr, mt, mb = 92, 24, 8, 40
    h = mt + mb + row_h * len(rows)
    pw = w - ml - mr
    ticks = nice_ticks(min(r["lo"] for r in rows) - 0.5, max(r["hi"] for r in rows) + 0.5)
    lo, hi = ticks[0], ticks[-1]

    def sx(v):
        return ml + (v - lo) / (hi - lo) * pw

    out = []
    for t in ticks:
        out.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{mt}" y2="{h - mb}" class="grid"/>')
        out.append(f'<text x="{sx(t):.1f}" y="{h - mb + 16}" text-anchor="middle" class="tick">{t:g}</text>')
    for i, r in enumerate(rows):
        yc = mt + row_h * i + row_h / 2
        out.append(
            f'<text x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end" class="label">{_t(r["label"])}</text>'
        )
        tip = f"{r['label']}: median {r['mid']:.1f}%, IQR {r['lo']:.1f}–{r['hi']:.1f}% (n={r['n']:,})"
        out.append(
            f'<rect x="{sx(r["lo"]):.1f}" y="{yc - 4:.1f}" width="{max(sx(r["hi"]) - sx(r["lo"]), 2):.1f}" height="8" rx="4" class="s1-wash"><title>{_t(tip)}</title></rect>'
        )
        out.append(
            f'<circle cx="{sx(r["mid"]):.1f}" cy="{yc:.1f}" r="5" class="s1 dot"><title>{_t(tip)}</title></circle>'
        )
    out.append(
        f'<text x="{ml + pw / 2}" y="{h - 4}" text-anchor="middle" class="axis-title">{_t(x_label)}</text>'
    )
    return _svg(w, h, "".join(out), title)


# --------------------------------------------------------------- confusion map
def _ink_for(hex_color: str) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    lum = 0.2126 * r**2.2 + 0.7152 * g**2.2 + 0.0722 * b**2.2
    return "#0b0b0b" if lum > 0.3 else "#ffffff"


def confusion(matrix, labels, title, w=360) -> str:
    """Row-normalised heat map (share of each true class), counts printed in cells."""
    n = len(labels)
    ml, mt, mb, mr = 44, 30, 40, 8
    cell = (w - ml - mr) / n
    h = mt + mb + cell * n
    out = [
        f'<text x="{ml + cell * n / 2:.1f}" y="14" text-anchor="middle" class="axis-title">Predicted quality</text>',
        f'<text transform="translate(12,{mt + cell * n / 2:.1f}) rotate(-90)" text-anchor="middle" class="axis-title">True quality</text>',
    ]
    for i, row in enumerate(matrix):
        total = sum(row) or 1
        for j, v in enumerate(row):
            share = v / total
            colour = (
                BLUE_RAMP[min(int(share * (len(BLUE_RAMP) - 1) + 0.5), len(BLUE_RAMP) - 1)]
                if v
                else "var(--cell-empty)"
            )
            x, y = ml + j * cell, mt + i * cell
            tip = f"True {labels[i]} → predicted {labels[j]}: {v:,} ({share:.0%} of true {labels[i]})"
            out.append(
                f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cell - 2:.1f}" height="{cell - 2:.1f}" rx="3" '
                f'style="fill:{colour}"><title>{_t(tip)}</title></rect>'
            )
            if v:
                ink = _ink_for(colour)
                out.append(
                    f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + 4:.1f}" text-anchor="middle" '
                    f'font-size="11" style="fill:{ink}" pointer-events="none">{v}</text>'
                )
        out.append(
            f'<text x="{ml - 8}" y="{mt + i * cell + cell / 2 + 4:.1f}" text-anchor="end" class="tick">{labels[i]}</text>'
        )
    for j, lab in enumerate(labels):
        out.append(
            f'<text x="{ml + j * cell + cell / 2:.1f}" y="{mt + n * cell + 16:.1f}" text-anchor="middle" class="tick">{lab}</text>'
        )
    return _svg(w, h, "".join(out), title)
