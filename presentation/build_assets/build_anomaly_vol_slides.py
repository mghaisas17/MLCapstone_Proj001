"""Rebuild the anomaly-detection and volatility sections of the capstone deck.

Keeps slides 1-4 (cover, signatures, problem statement, datasets) and the
equities / cross-crypto / conclusion slides untouched, replaces the old
slides 5-12 with two new sections in the same visual style.
"""
import copy, sys
import numpy as np, pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import (XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION,
                            XL_MARKER_STYLE, XL_TICK_LABEL_POSITION, XL_TICK_MARK)
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from lxml import etree

SRC, OUT, REPO, ICONS = sys.argv[1:5]

# ---- palette taken from the existing deck ----
def C(h): return RGBColor.from_string(h)
DARK, INK, TEAL, MINT, LIGHTG = "102A32", "172833", "05675D", "A9E4CF", "E4F0E9"
RULE, GRAY, BG, RUST, SLATE, WHITE = "D5DED8", "4C6067", "F7F5EF", "9A4C36", "4A7E82", "FFFFFF"
LRUST, SOFT = "F3E4DC", "8FCFB9"
FONT = "Noto Sans"

prs = Presentation(SRC)
orig = list(prs.slides)
BLANK = orig[2].slide_layout
cover, std = orig[0], orig[2]

# ---------------------------------------------------------------- helpers
def clone(shape, slide):
    el = copy.deepcopy(shape._element)
    slide.shapes._spTree.append(el)
    return slide.shapes[-1]

def set_text(shape, text):
    r = shape.text_frame.paragraphs[0].runs[0]
    r.text = text

def text(slide, x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, spacing=None, name=None):
    """paras: str | list of (str | list of runs); run = (text, {opts})"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str): paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if spacing: para.space_after = Pt(spacing)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run(); r.text = t
            f = r.font; f.name = FONT
            f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = C(o.get("color", color))
    return tb

def box(slide, x, y, w, h, fill=WHITE, line=RULE, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, lw=0.75, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: s.name = name
    if fill: s.fill.solid(); s.fill.fore_color.rgb = C(fill)
    else: s.fill.background()
    if line: s.line.color.rgb = C(line); s.line.width = Pt(lw)
    else: s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s

def chip(slide, x, y, w, h, label, fill=TEAL, color=WHITE, size=12, bold=True):
    s = box(slide, x, y, w, h, fill=fill, line=None, radius=0.5)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.06); tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.name = FONT; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = C(color)
    return s

def icon(slide, name, x, y, d=0.62, fill=TEAL):
    c = box(slide, x, y, d, d, fill=fill, line=None, shape=MSO_SHAPE.OVAL)
    pad = d * 0.24
    slide.shapes.add_picture(f"{ICONS}/{name}.png", Inches(x + pad), Inches(y + pad), Inches(d - 2 * pad), Inches(d - 2 * pad))
    return c

def arrow(slide, x, y, w=0.22, h=0.26, fill=TEAL):
    return box(slide, x, y, w, h, fill=fill, line=None, shape=MSO_SHAPE.CHEVRON)

new_slides = []

def content_slide(title, subtitle, notes):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = C(BG)
    for i in range(5):
        clone(std.shapes[i], s)
    set_text(s.shapes[0], title); set_text(s.shapes[1], subtitle)
    s.notes_slide.notes_text_frame.text = notes
    new_slides.append(s)
    return s

def divider(kicker, title, subtitle, bottom, notes):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = C(DARK)
    for i in range(9):
        clone(cover.shapes[i], s)
    set_text(s.shapes[5], kicker)
    tf = s.shapes[6].text_frame
    tf.paragraphs[0].runs[0].text = title
    for p in list(tf.paragraphs[1:]): p._p.getparent().remove(p._p)
    for r in list(tf.paragraphs[0].runs[1:]): r._r.getparent().remove(r._r)
    for br in tf.paragraphs[0]._p.findall(qn("a:br")): tf.paragraphs[0]._p.remove(br)
    set_text(s.shapes[7], subtitle); set_text(s.shapes[8], bottom)
    s.notes_slide.notes_text_frame.text = notes
    new_slides.append(s)
    return s

PCT = '+0.0"%";-0.0"%";0.0"%"'

def style_chart(ch, legend=True, size=11, val_fmt=None, vmin=None, vmax=None, major=None,
                gridlines=True, cat_size=None):
    ch.font.name = FONT; ch.font.size = Pt(size); ch.font.color.rgb = C(GRAY)
    ch.has_title = False
    if legend:
        ch.has_legend = True
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size); ch.legend.font.name = FONT; ch.legend.font.color.rgb = C(INK)
    else:
        ch.has_legend = False
    va = ch.value_axis
    va.has_major_gridlines = gridlines
    if gridlines:
        va.major_gridlines.format.line.color.rgb = C(RULE); va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size); va.tick_labels.font.color.rgb = C(GRAY); va.tick_labels.font.name = FONT
    va.major_tick_mark = XL_TICK_MARK.NONE
    if val_fmt: va.tick_labels.number_format = val_fmt; va.tick_labels.number_format_is_linked = False
    if vmin is not None: va.minimum_scale = vmin
    if vmax is not None: va.maximum_scale = vmax
    if major is not None: va.major_unit = major
    ca = ch.category_axis
    ca.format.line.color.rgb = C("9AA8AC"); ca.format.line.width = Pt(0.75)
    ca.tick_labels.font.size = Pt(cat_size or size); ca.tick_labels.font.color.rgb = C(INK); ca.tick_labels.font.name = FONT
    ca.major_tick_mark = XL_TICK_MARK.NONE
    ca.has_major_gridlines = False
    return ch

def bar_chart(slide, x, y, w, h, cats, series, colors, horizontal=False, fmt=PCT, legend=True,
              vmin=None, vmax=None, major=None, labels=True, label_size=10, gap=70, overlap=-8,
              val_fmt=None, size=11, cat_size=None, label_pos=XL_LABEL_POSITION.OUTSIDE_END):
    cd = CategoryChartData(); cd.categories = cats
    for n, v in series: cd.add_series(n, v)
    t = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=legend, size=size, val_fmt=val_fmt or fmt.replace('0.0', '0'), vmin=vmin, vmax=vmax, major=major, cat_size=cat_size)
    pl = ch.plots[0]; pl.gap_width = gap; pl.overlap = overlap
    for s, col in zip(pl.series, colors):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = C(col)
        s.invert_if_negative = False
    if labels:
        pl.has_data_labels = True
        dl = pl.data_labels
        dl.number_format = fmt; dl.number_format_is_linked = False
        dl.position = label_pos
        dl.font.size = Pt(label_size); dl.font.color.rgb = C(INK); dl.font.name = FONT
    ca = ch.category_axis
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if horizontal:
        ca.reverse_order = True
        ch.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return ch

def set_cross(ch, v):
    """Category axis crosses the value axis at v (bars grow from v)."""
    ax = ch.category_axis._element
    crosses = ax.find(qn("c:crosses"))
    if crosses is not None:
        el = etree.SubElement(ax, qn("c:crossesAt")); el.set("val", str(v))
        crosses.addprevious(el); ax.remove(crosses)
    # value axis element holds 'crosses' for where cat axis sits; python-pptx keeps it in cat axis
    return ch

def stat(slide, x, y, w, big, label, color=TEAL, big_size=36, label_size=13, h_big=0.62):
    text(slide, x, y, w, h_big, big, size=big_size, bold=True, color=color)
    text(slide, x, y + h_big + 0.04, w, 0.7, label, size=label_size, color=INK)

def callout(slide, x, y, w, h, runs, size=14, fill=LIGHTG, color=TEAL, bold=True):
    b = box(slide, x, y, w, h, fill=fill, line=None, radius=0.08)
    text(slide, x + 0.2, y, w - 0.4, h, [runs] if isinstance(runs, list) else runs, size=size, color=color,
         bold=bold, anchor=MSO_ANCHOR.MIDDLE)

def table(slide, x, y, w, col_w, rows, header=True, row_h=0.42, size=12, head_size=11.5,
          fills=None, bold_first_col=True):
    nr, nc = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = gt.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"): tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None: sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"  # No style, table grid
    for j, cw in enumerate(col_w): tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            val = rows[i][j]
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            r.font.name = FONT
            if header and i == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = C(INK)
                r.font.size = Pt(head_size); r.font.bold = True; r.font.color.rgb = C(WHITE)
            else:
                f = fills[i][j] if fills else None
                cell.fill.solid(); cell.fill.fore_color.rgb = C(f or WHITE)
                r.font.size = Pt(size); r.font.color.rgb = C(INK)
                r.font.bold = (j == 0 and bold_first_col)
            # thin grid lines
            tcPr = cell._tc.get_or_add_tcPr()
            for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(tag)); ln.set("w", "9525")
                sf = etree.SubElement(ln, qn("a:solidFill")); c = etree.SubElement(sf, qn("a:srgbClr")); c.set("val", RULE)
                tcPr.insert(0, ln)
    return tbl

def method_card(slide, x, y, w, h, head, head_fill, items, why):
    box(slide, x, y, w, h, fill=WHITE, line=RULE)
    chip(slide, x + 0.22, y + 0.22, w - 0.44, 0.42, head, fill=head_fill, size=13.5)
    yy = y + 0.8
    for name, desc in items:
        text(slide, x + 0.25, yy, w - 0.5, 0.56,
             [[(name, {"bold": True, "size": 14, "color": INK})], [(desc, {"size": 12, "color": GRAY})]])
        yy += 0.6
    wb = box(slide, x + 0.22, y + h - 0.86, w - 0.44, 0.68, fill=LIGHTG, line=None, radius=0.1)
    text(slide, x + 0.36, y + h - 0.86, w - 0.72, 0.68, [[("Why: ", {"bold": True}), (why, {})]],
         size=12.5, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)

def metric_tile(slide, x, y, w, h, ic, title, desc, tag, tag_fill=TEAL):
    box(slide, x, y, w, h, fill=WHITE, line=RULE)
    icon(slide, ic, x + 0.25, y + 0.25, 0.62, fill=tag_fill)
    chip(slide, x + w - 1.25, y + 0.3, 1.0, 0.3, tag, fill=LIGHTG if tag_fill == TEAL else LRUST,
         color=tag_fill, size=10.5)
    text(slide, x + 0.25, y + 1.0, w - 0.5, 0.36, title, size=16, bold=True, color=INK)
    text(slide, x + 0.25, y + 1.38, w - 0.5, h - 1.45, desc, size=12.5, color=GRAY)

def takeaway_card(slide, x, y, w, h, ic, big, head, body, color=TEAL):
    box(slide, x, y, w, h, fill=WHITE, line=RULE)
    icon(slide, ic, x + 0.3, y + 0.32, 0.62, fill=color)
    text(slide, x + 1.1, y + 0.22, w - 1.35, 0.6, big, size=28, bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 1.1, y + 0.86, w - 1.35, 0.36, head, size=15, bold=True, color=INK)
    text(slide, x + 1.1, y + 1.24, w - 1.35, h - 1.3, body, size=13, color=GRAY)

def scatter_base(slide, x, y, w, h, size=11):
    cd = XyChartData()
    return cd

SRC_WRITEUP = "WRITEUP.md (branch claude/clever-carson-l95hmf)"
SRC_FX = "vol_experiments_fx/fx_signature_report.html, anomaly_fx.ipynb, vol_fx.ipynb (branch claude/clever-carson-l95hmf)"
SRC_A = "Aayush/reports/summary_table.csv, macro_daily_anomaly_score.csv, configs/horizons.yaml"

# ====================================================================
#                       PART 1 - ANOMALY DETECTION
# ====================================================================
divider("Part 1", "Anomaly detection",
        "Can a path-signature score flag market stress, and flag what a volatility model misses?",
        "Experiment design   ·   Methods   ·   Metrics   ·   Results",
        "Section divider. Two anomaly studies: (1) does a signature novelty score flag known crises in Bitcoin, "
        "(2) does it flag volatility surprises that HAR did not forecast, on Bitcoin and EUR/USD.")

# ---------- A1 pipeline + two studies
s = content_slide("Two anomaly studies, one signature pipeline",
                  "First: do signature scores flag known crises? Then: do they flag what a volatility model misses?",
                  "Every detector follows the same pipeline. A rolling window is turned into a multichannel path, "
                  "its truncated signature is computed, and a novelty detector turns that into a score.\n"
                  "Study 1 follows the reference paper (Gasteratos et al., Novelty Detection on Path Space) on daily Bitcoin. "
                  "Normal behaviour is learned only from 13 automatically detected calm stretches (low volatility, at least 45 days, "
                  "30 days clear of any labelled event): 52 training and 80 held-out calibration windows.\n"
                  "Study 2 rebuilds the detector to ask a sharper question: does the score anticipate realized volatility that HAR did not forecast?\n"
                  f"Sources: {SRC_WRITEUP} sections 4 and 6; {SRC_FX}.")
steps = [("1", "Rolling window", "30 daily bars, or 1–30 days of 5-min / hourly bars"),
         ("2", "Multichannel path", "Time, cumulative return, volume, range, signed flow"),
         ("3", "Signature", "Truncated at depth 2–4, with or without lead-lag"),
         ("4", "Novelty detector", "Distance to the calm-period signature, or an ML detector"),
         ("5", "Anomaly score", "Threshold it (Weibull, α = 0.01) or rank it")]
bw, gap, x0, y0 = 2.18, 0.275, 0.667, 2.05
for i, (n, h, d) in enumerate(steps):
    x = x0 + i * (bw + gap)
    box(s, x, y0, bw, 1.72, fill=WHITE, line=RULE)
    c = box(s, x + 0.18, y0 + 0.18, 0.36, 0.36, fill=TEAL, line=None, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.18, y0 + 0.18, 0.36, 0.36, n, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.18, y0 + 0.64, bw - 0.3, 0.32, h, size=14.5, bold=True)
    text(s, x + 0.18, y0 + 0.98, bw - 0.3, 0.62, d, size=12, color=GRAY)
    if i < 4:
        arrow(s, x + bw + 0.04, y0 + 0.68, 0.19, 0.26)
yc, ch_ = 4.0, 2.65
for k, (head, fill, rows) in enumerate([
    ("Study 1  ·  Historical event detection", TEAL,
     [("Data", "Bitcoin daily bars (Yahoo), Oct 2014 – Sep 2026"),
      ("Question", "Does the score cross its threshold during five labelled crises?"),
      ("Normal", "13 calm stretches, 2015–2026, define the reference")]),
    ("Study 2  ·  Volatility-surprise detection", RUST,
     [("Data", "Bitcoin 2017–2026 (Binance), EUR/USD 2012–2026 (Dukascopy)"),
      ("Question", "Does a high score come before volatility that HAR missed?"),
      ("Selection", "~250 configurations ranked on folds 1–2, judged on fold 3")])]):
    x = 0.667 + k * 6.125
    box(s, x, yc, 5.875, ch_, fill=WHITE, line=RULE)
    text(s, x + 0.28, yc + 0.22, 5.4, 0.36, head, size=17, bold=True, color=fill)
    for j, (kk, vv) in enumerate(rows):
        yy = yc + 0.78 + j * 0.62
        text(s, x + 0.28, yy, 1.15, 0.55, kk, size=13, bold=True, color=fill)
        text(s, x + 1.45, yy, 4.2, 0.6, vv, size=14, color=INK)

# ---------- A2 horizons x assets matrix
s = content_slide("Horizons and asset classes tested",
                  "Bitcoin carries the long crisis history; EUR/USD tests whether the result transfers to a deep, liquid FX market.",
                  "Each filled cell is a horizon that was actually run. The text gives the window that feeds the signature.\n"
                  "Crisis windows are the five labelled events in configs/horizons.yaml: COVID crash (20 Feb – 30 Apr 2020), "
                  "2021 retail mania run-up and crash (Jan – May 2021), Terra/Luna (May 2022), FTX (Nov 2022) and the 2023 banking crisis (Mar 2023).\n"
                  "GBP/USD, USD/JPY and AUD/USD anomaly runs are coded (anomaly_fx.ipynb section 8) but the notebook has no saved results for them, so only EUR/USD is shown.\n"
                  "Micro (1,000-trade) and 48-hour intraday feature matrices were built in Study 1 but never scored, so they are not shown.\n"
                  f"Sources: {SRC_WRITEUP} sections 2, 4.1 and 6.2; {SRC_FX}.")
cols = ["1 hour ahead", "1 day ahead", "5–7 days ahead", "Crisis windows"]
rows_ = [("Bitcoin", "Yahoo daily OHLCV", [None, None, None, "30 daily bars\n5 channels, depth 4"]),
         ("Bitcoin", "Binance 5-min & hourly bars", ["1 day of\n5-min bars", "7 days of\nhourly bars", "30 days of\nhourly bars (7d)", None]),
         ("EUR/USD", "Dukascopy hourly bid / ask", [None, "Hourly path", "Hourly path (5d)", None])]
lx, cw, cg, ry, rh, rg = 0.667, 2.12, 0.17, 2.5, 0.95, 0.15
for j, c_ in enumerate(cols):
    text(s, lx + 3.0 + j * (cw + cg), 2.1, cw, 0.35, c_, size=14, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
for i, (a, feed, cells) in enumerate(rows_):
    y = ry + i * (rh + rg)
    text(s, lx, y + 0.18, 2.85, 0.36, a, size=16, bold=True)
    text(s, lx, y + 0.52, 2.85, 0.36, feed, size=12.5, color=GRAY)
    for j, v in enumerate(cells):
        x = lx + 3.0 + j * (cw + cg)
        if v:
            fill = TEAL if a == "Bitcoin" else RUST
            box(s, x, y, cw, rh, fill=fill, line=None, radius=0.1)
            text(s, x + 0.1, y, cw - 0.2, rh, v.split("\n"), size=13, color=WHITE, bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        else:
            b = box(s, x, y, cw, rh, fill=None, line="C3CCC6", radius=0.1)
            b.line.dash_style = 4
            text(s, x, y, cw, rh, "not tested", size=11.5, color="9AA8AC", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
callout(s, 0.667, 6.1, 12.0, 0.55,
        [("Path channels: ", {"bold": True}), ("cumulative return, volume share, range and signed flow, optionally volatility-scaled.", {"bold": False})],
        size=13)

# ---------- A3 methods
s = content_slide("Methods: signature detectors vs. baselines",
                  "Every signature score is matched with a signature-free alternative on the same windows.",
                  "Study 1 signature detectors come from the reference paper. Expected-signature distance (ESD) measures how far a window's signature is from the average calm-period signature. "
                  "The conformance score is the Mahalanobis version. The recency-weighted ESD down-weights older increments with an 8-day half-life and is scored daily. "
                  "Signature-MMD (Alden et al., 2025) compares a batch of five windows to the reference. CVaR-OCSVM is the paper's Theorem 2.6 reduction.\n"
                  "Study 1 benchmarks use seven engineered statistics per window. Study 2 crosses four detectors with four representations of the same window, "
                  "so any difference is attributable to the signature.\n"
                  "Short-horizon forward-volatility comparison also included GARCH(1,1) and a realized-volatility z-score.\n"
                  f"Sources: {SRC_WRITEUP} sections 4.2, 4.4 and 6.2; Aayush/reports/short_horizons_all_methods_comparison.csv.")
cw3, gap3, yy3, hh3 = 3.83, 0.255, 2.05, 4.6
method_card(s, 0.667, yy3, cw3, hh3, "Study 1 · Signature detectors", TEAL,
            [("Expected-signature distance", "Distance from the calm-period average"),
             ("Conformance (Mahalanobis)", "Same distance, scaled by covariance"),
             ("Recency-weighted ESD", "8-day half-life, scored every day"),
             ("Signature-MMD", "Batch of 5 windows vs the reference"),
             ("CVaR one-class SVM", "The paper's Theorem 2.6 detector")],
            "taken directly from the reference paper.")
method_card(s, 0.667 + cw3 + gap3, yy3, cw3, hh3, "Study 1 · Signature-free", RUST,
            [("One-class SVM, IsoForest, LOF", "On 7 engineered window statistics"),
             ("Elliptic envelope, ECOD", "Covariance and tail-based outliers"),
             ("Matrix-profile discord", "Most unusual raw-return subsequence"),
             ("Gaussian HMM", "Flags the high-volatility hidden state"),
             ("GARCH, volatility z-score", "Is volatility unusually high now?")],
            "tools a risk desk already has; signatures must beat them.")
method_card(s, 0.667 + 2 * (cw3 + gap3), yy3, cw3, hh3, "Study 2 · Detector × input", SLATE,
            [("Four detectors", "Mahalanobis, IsoForest, AE, HMM"),
             ("Signature input", "Depth 2–4, ± lead-lag, ± vol-scaling"),
             ("Matched lag bank", "Raw increments, same column count"),
             ("Hand-built stats, block sums", "Conventional window summaries"),
             ("Volatility baselines", "Current vol level and the HAR forecast")],
            "same detector on both inputs, so any gap is due to the signature.")

# ---------- A4 metrics
s = content_slide("Metrics: what counts as a useful detection",
                  "Study 1 checks the detector works and is selective. Study 2 checks it adds information beyond HAR.",
                  "Spike injection follows the paper: a spike of known size, in multiples of the channel's own standard deviation, is injected into held-out reference paths.\n"
                  "Event windows are 1–5 months long, so a detector that fires often will 'detect' every event; false-positive rate is the counterweight.\n"
                  "Surprise labels: the 20% of rows where realized volatility most exceeded the HAR forecast. AUC is averaged across calm, medium and volatile HAR buckets, "
                  "so a detector gets no credit for simply tracking the volatility level.\n"
                  "The gate uses a block bootstrap on the held-out fold. Forecast value uses pooled Diebold–Mariano tests.\n"
                  f"Sources: {SRC_WRITEUP} sections 4.3, 6.2 and 6.4.")
tiles = [("LuActivity", "Spike-injection AUROC", "Inject a spike of k × the channel's std into clean paths. 0.5 = chance, 1.0 = perfect.", "Study 1", TEAL),
         ("LuTarget", "Event hits and lag", "Score crosses the α = 0.01 threshold inside a labelled crisis; lag from its start. Also bull/bear turns within ±15 days.", "Study 1", TEAL),
         ("LuBellRing", "False-positive rate", "Share of days outside every event window that get flagged. The nominal target is 1%.", "Study 1", TEAL),
         ("LuListOrdered", "Volatility-surprise AUC", "Surprise = top 20% of realized vol above the HAR forecast. AUC within HAR-risk buckets; 0.5 = nothing beyond HAR.", "Study 2", RUST),
         ("LuShieldCheck", "Out-of-sample gate", "Pick the best config on folds 1–2. On fold 3 the signature must beat the best signature-free detector (p < 0.05).", "Study 2", RUST),
         ("LuChartBar", "Forecast value", "Feed the score to HAR as a feature, residual correction or regime gate. % RMSE change and Diebold–Mariano p.", "Study 2", RUST)]
tw, th, tg = 3.83, 2.18, 0.255
for i, (ic, t_, d_, tag, col) in enumerate(tiles):
    x = 0.667 + (i % 3) * (tw + tg); y = 2.05 + (i // 3) * (th + 0.22)
    metric_tile(s, x, y, tw, th, ic, t_, d_, tag, col)

# ---------- A5 synthetic validation
s = content_slide("Signature scores light up on injected spikes",
                  "AUROC for separating spiked from clean paths. The paper's CVaR-OCSVM scored anomalies as more normal.",
                  "Spikes are scaled to the channel's own standard deviation. A first attempt with fixed absolute sizes was negligible next to real 30-day Bitcoin swings, so AUROC came out flat.\n"
                  "ESD, conformance and MMD rise monotonically with spike size, which confirms the pipeline works. "
                  "CVaR-OCSVM falls toward 0: the optimiser pushed the weight norm to its bound and scores ran the wrong way. "
                  "It also had to run at depth 2 because the shuffle powers need levels up to depth × degree. Treated as a negative result.\n"
                  f"Sources: {SRC_WRITEUP} section 4.3; {SRC_A}.")
ch = bar_chart(s, 0.667, 2.0, 7.7, 4.65,
               ["Expected-sig.\ndistance", "Conformance\n(Mahalanobis)", "Recency-\nweighted ESD", "Signature-\nMMD", "CVaR-OCSVM\n(paper)"],
               [("No spike (0×)", (0.509, 0.506, 0.485, 0.509, 0.489)),
                ("Spike of 8× std", (0.979, 0.976, 0.997, 0.979, 0.013))],
               ["C3CCC6", TEAL], fmt='0.00', val_fmt='0.0', vmin=0, vmax=1.1, major=0.2, gap=55, overlap=-5, cat_size=11)
pt = ch.plots[0].series[1].points[4]
pt.format.fill.solid(); pt.format.fill.fore_color.rgb = C(RUST)
stat(s, 8.85, 2.15, 3.8, "0.997", "AUROC for the recency-weighted signature distance at an 8× spike")
stat(s, 8.85, 3.65, 3.8, "0.013", "AUROC for the paper's CVaR-OCSVM: anomalies received lower scores than normal paths", color=RUST)
text(s, 8.85, 5.45, 3.8, 1.0, "With no spike every model sits near 0.5, as it should: no false structure is being detected.",
     size=13, color=GRAY)

# ---------- A6 BTC timeline
s = content_slide("Bitcoin: signature score flagged 4 of 5 crises",
                  "Daily BTC price (log scale), days flagged at α = 0.01 and the five labelled event windows, 2014–2026.",
                  "Recency-weighted expected-signature distance, scored daily, with a Weibull tail threshold at α = 0.01. "
                  "Flagged days are plotted from Aayush/reports/macro_daily_anomaly_score.csv (345 of 4,340 days). "
                  "Event windows come from configs/horizons.yaml. Lags are measured from each event's start date.\n"
                  "The score also spikes around the 2017–18 bubble crash, which was not a labelled event. "
                  "The 2023 banking crisis was missed by every signature variant.\n"
                  "The plain (10-day stride) ESD detected the same four events with lags of 27, 1, 16 and 12 days and a 21.6% false-positive rate.\n"
                  f"Sources: {SRC_A}; {SRC_WRITEUP} section 4.3.")
px = pd.read_csv(f"{REPO}/Aayush/reports/btc_daily_ohlcv.csv", parse_dates=["date"])
fl = pd.read_csv(f"{REPO}/Aayush/reports/macro_daily_anomaly_score.csv", parse_dates=["date"])
def yr(d): return d.dt.year + (d.dt.dayofyear - 1) / 365.25
px["t"] = yr(px.date); fl["t"] = yr(fl.date)
fl = fl.merge(px[["date", "close"]], on="date", how="left").dropna()
cd = XyChartData()
s1 = cd.add_series("BTC close (USD)")
for t_, c_ in zip(px.t.values[::2], px.close.values[::2]): s1.add_data_point(float(t_), float(c_))
s2 = cd.add_series("Flagged day")
for t_, c_ in zip(fl.t[fl.flag == 1], fl.close[fl.flag == 1]): s2.add_data_point(float(t_), float(c_))
events = [("2020-02-20", "2020-04-30"), ("2021-01-01", "2021-05-31"), ("2022-05-01", "2022-05-31"),
          ("2022-11-01", "2022-11-30"), ("2023-03-01", "2023-03-31")]
ev_series = []
for k, (a, b) in enumerate(events):
    ta, tb = [float(yr(pd.Series(pd.to_datetime([d])))[0]) for d in (a, b)]
    se = cd.add_series(f"Event {k+1}")
    for tt in (ta, (ta + tb) / 2, tb): se.add_data_point(tt, 130.0)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.667), Inches(2.25), Inches(12.0), Inches(3.3), cd)
ch = gf.chart
style_chart(ch, legend=False, size=11, val_fmt='"$"#,##0', vmin=100, vmax=200000)
sc = ch.value_axis._element.find(qn("c:scaling"))
lb = etree.SubElement(sc, qn("c:logBase")); lb.set("val", "10"); sc.remove(lb); sc.insert(0, lb)
xa = ch.category_axis
xa.minimum_scale = 2014; xa.maximum_scale = 2027; xa.major_unit = 1
xa.tick_labels.number_format = '0'; xa.tick_labels.number_format_is_linked = False
xa.has_major_gridlines = False
xa.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ser = ch.plots[0].series
ser[0].format.line.color.rgb = C(INK); ser[0].format.line.width = Pt(1.25); ser[0].marker.style = XL_MARKER_STYLE.NONE; ser[0].smooth = False
ser[1].format.line.fill.background(); ser[1].marker.style = XL_MARKER_STYLE.CIRCLE; ser[1].marker.size = 4
ser[1].marker.format.fill.solid(); ser[1].marker.format.fill.fore_color.rgb = C(RUST); ser[1].marker.format.line.fill.background(); ser[1].smooth = False
for k in range(5):
    se = ser[2 + k]; se.smooth = False
    se.format.line.color.rgb = C(TEAL if k < 4 else "C3CCC6"); se.format.line.width = Pt(9); se.marker.style = XL_MARKER_STYLE.NONE
    dl = se.points[1].data_label; dl.has_text_frame = True; dl.text_frame.text = str(k + 1)
    dl.position = XL_LABEL_POSITION.ABOVE
    for r in dl.text_frame.paragraphs[0].runs: r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = C(TEAL if k < 4 else GRAY); r.font.name = FONT
# manual legend
lgx = 7.0
s.shapes  # legend row above chart
ln = box(s, lgx, 2.07, 0.35, 0.03, fill=INK, line=None, shape=MSO_SHAPE.RECTANGLE)
text(s, lgx + 0.42, 1.97, 1.6, 0.25, "BTC close", size=11, color=INK)
box(s, lgx + 1.6, 2.02, 0.12, 0.12, fill=RUST, line=None, shape=MSO_SHAPE.OVAL)
text(s, lgx + 1.8, 1.97, 1.9, 0.25, "Flagged day", size=11, color=INK)
box(s, lgx + 3.15, 2.03, 0.35, 0.1, fill=TEAL, line=None, shape=MSO_SHAPE.RECTANGLE)
text(s, lgx + 3.57, 1.97, 2.2, 0.25, "Labelled event window", size=11, color=INK)
evs = [("1", "COVID crash", "After 21 days", True), ("2", "2021 mania", "After 1 day", True),
       ("3", "Terra / Luna", "After 8 days", True), ("4", "FTX collapse", "After 8 days", True),
       ("5", "2023 banking", "Missed", False)]
ew, eg = 2.25, 0.1875
for k, (n, nm, lag, ok) in enumerate(evs):
    x = 0.667 + k * (ew + eg)
    box(s, x, 5.75, ew, 0.92, fill=LIGHTG if ok else LRUST, line=None, radius=0.1)
    c = box(s, x + 0.15, 5.9, 0.34, 0.34, fill=TEAL if ok else RUST, line=None, shape=MSO_SHAPE.OVAL)
    text(s, x + 0.15, 5.9, 0.34, 0.34, n, size=11.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.6, 5.86, ew - 0.7, 0.32, nm, size=13, bold=True, color=INK)
    text(s, x + 0.6, 6.2, ew - 0.7, 0.32, lag, size=12, color=TEAL if ok else RUST, bold=not ok)

# ---------- A7 FPR vs hits scatter
s = content_slide("Every detector trades crisis hits against false alarms",
                  "Each point is one detector on daily Bitcoin. Up is more bull/bear turns caught; right is more false alarms.",
                  "x-axis: share of non-event days flagged. y-axis: share of bull/bear regime transitions flagged within ±15 days. "
                  "Labels give events detected out of five.\n"
                  "Signature detectors use the α = 0.01 Weibull threshold; the other methods use the empirical 99th percentile of reference scores.\n"
                  "The Gaussian HMM and the engineered one-class SVM score 5/5 only by flagging 56% and 34% of all days. "
                  "PELT changepoints (pen = 10) found 3 changepoints in 11 years and are not shown.\n"
                  "Half-life sweep for the recency-weighted score: 4d 3/5 at 4.1% FPR, 8d 4/5 at 6.0%, 15d 4/5 at 11.0%. "
                  "Hyper-parameters were tuned on the same five events, so all numbers are optimistic.\n"
                  f"Sources: {SRC_A}; {SRC_WRITEUP} section 4.4.")
pts_sig = [("Recency-wtd ESD · 4/5", 6.0, 38.2, "r"), ("ESD / conformance · 4/5", 21.6, 28.9, "r"),
           ("Signature-MMD · 4/5", 31.8, 44.7, "r"), ("Ensemble · 4/5", 23.3, 60.5, "l"),
           ("CVaR-OCSVM · 0/5", 3.0, 2.6, "r")]
pts_free = [("Gaussian HMM · 5/5", 56.2, 100.0, "l"), ("One-class SVM · 5/5", 34.5, 59.2, "r"),
            ("Isolation Forest · 2/5", 7.7, 15.8, "l"), ("LOF · 2/5", 15.9, 17.1, "r"),
            ("Elliptic envelope · 1/5", 3.2, 9.2, "r"), ("ECOD · 1/5", 1.7, 11.8, "b"),
            ("Matrix profile · 1/5", 1.1, 22.4, "r")]
cd = XyChartData()
for nm, pts in (("Signature-free detectors", pts_free), ("Signature detectors", pts_sig)):
    se = cd.add_series(nm)
    for _, x_, y_, _p in pts: se.add_data_point(x_, y_)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.667), Inches(2.0), Inches(8.3), Inches(4.65), cd)
ch = gf.chart
style_chart(ch, legend=True, size=11, val_fmt='0"%"', vmin=0, vmax=110, major=20)
xa = ch.category_axis; xa.minimum_scale = 1; xa.maximum_scale = 100
sc = xa._element.find(qn("c:scaling")); lb = etree.SubElement(sc, qn("c:logBase")); lb.set("val", "10"); sc.remove(lb); sc.insert(0, lb)
xa.tick_labels.number_format = '0"%"'; xa.tick_labels.number_format_is_linked = False
xa.has_major_gridlines = False
xa.has_title = True; xa.axis_title.text_frame.text = "False-positive rate, log scale (days outside events)"
ya = ch.value_axis; ya.has_title = True; ya.axis_title.text_frame.text = "Bull / bear turns hit"
for ax in (xa, ya):
    for r in ax.axis_title.text_frame.paragraphs[0].runs: r.font.size = Pt(11); r.font.bold = False; r.font.color.rgb = C(GRAY); r.font.name = FONT
posmap = {"r": XL_LABEL_POSITION.RIGHT, "l": XL_LABEL_POSITION.LEFT, "t": XL_LABEL_POSITION.ABOVE, "b": XL_LABEL_POSITION.BELOW}
for se, pts, col in zip(ch.plots[0].series, (pts_free, pts_sig), (RUST, TEAL)):
    se.format.line.fill.background()
    se.marker.style = XL_MARKER_STYLE.CIRCLE; se.marker.size = 10
    se.marker.format.fill.solid(); se.marker.format.fill.fore_color.rgb = C(col); se.marker.format.line.color.rgb = C(WHITE)
    for i, (nm, _, _, p_) in enumerate(pts):
        dl = se.points[i].data_label; dl.has_text_frame = True; dl.text_frame.text = nm; dl.position = posmap[p_]
        for r in dl.text_frame.paragraphs[0].runs:
            r.font.size = Pt(10); r.font.color.rgb = C(INK); r.font.name = FONT; r.font.bold = (i == 0 and col == TEAL)
stat(s, 9.35, 2.1, 3.3, "6.0%", "false-positive rate for the recency-weighted signature score, with 4 of 5 crises caught")
stat(s, 9.35, 3.55, 3.3, "56%", "of all days flagged by the HMM to reach 5 of 5", color=RUST)
callout(s, 9.35, 5.05, 3.32, 1.6, "Signatures are the most selective detector here, but no faster or more complete than an HMM.", size=13)

# ---------- A8 surprise AUC
s = content_slide("Little signal on volatility surprises beyond HAR",
                  "Held-out fold-3 AUC for ranking volatility surprises. 0.5 means no information beyond the HAR forecast.",
                  "Surprise = top 20% of realized volatility relative to the HAR forecast, within each fold. "
                  "The best signature and signature-free configurations were chosen on folds 1–2 and judged on fold 3 only.\n"
                  "Bitcoin 1 day is the only pass: +0.043 AUC, one-sided bootstrap p = 0.04, but the two-sided 95% interval is [−0.005, 0.104]. "
                  "The winning 1-day detector is a 14-feature, 7-day price-only path, so it may encode the weekly leverage effect.\n"
                  "At 7 days, signature configurations that ranked best on folds 1–2 fell to chance on fold 3: selection over ~250 configs overfits.\n"
                  "Shape test: reordering a window's returns into a V keeps volatility, net move, skew and kurtosis. "
                  "Bitcoin signature detectors catch it with AUC 0.999–1.0 (signature-free 0.60–0.89); EUR/USD detectors 0.86–0.95.\n"
                  "The FX HTML table lists 0.531 for the BTC 1-day signature-free cell; the dedicated BTC sources give 0.539, used here.\n"
                  f"Sources: {SRC_WRITEUP} section 6.3; {SRC_FX}.")
ch = bar_chart(s, 0.667, 2.0, 7.55, 3.75, ["BTC · 1 hour", "BTC · 1 day", "BTC · 7 days", "EUR/USD · 1 day", "EUR/USD · 5 days"],
               [("Best signature detector", (0.545, 0.582, 0.500, 0.488, 0.527)),
                ("Best signature-free detector", (0.526, 0.539, 0.564, 0.490, 0.479))],
               [TEAL, RUST], fmt='0.000', val_fmt='0.00', vmin=0.44, vmax=0.62, major=0.04, gap=60, overlap=-5, cat_size=11)
set_cross(ch, 0.5)
ch.category_axis.format.line.color.rgb = C(INK); ch.category_axis.format.line.width = Pt(1.25)
gt_rows = [["Fold-3 gate", "Δ AUC", "p", "Result"],
           ["BTC · 1 hour", "+0.019", "0.06", "Fail"], ["BTC · 1 day", "+0.043", "0.04", "Pass"],
           ["BTC · 7 days", "−0.064", "0.84", "Fail"], ["EUR · 1 day", "−0.002", "0.50", "Fail"],
           ["EUR · 5 days", "+0.048", "0.18", "Fail"]]
fills = [[None] * 4] + [[None, None, None, LIGHTG if r[3] == "Pass" else LRUST] for r in gt_rows[1:]]
table(s, 8.55, 2.05, 4.12, [1.55, 0.9, 0.67, 1.0], gt_rows, row_h=0.47, size=12.5, fills=fills)
callout(s, 0.667, 5.95, 12.0, 0.7,
        [("Signatures can see shape: ", {"bold": True}),
         ("returns reordered into a V (same vol, skew, kurtosis) are caught with AUC ≈ 1.0. Real BTC and FX shapes just rarely predict vol surprises.", {"bold": False})],
        size=13)

# ---------- A9 forecast integration
s = content_slide("Most of the forecast gain is calibration",
                  "Bitcoin, 1-day volatility: % lower RMSE than HAR-RV-L. Calibrated HAR uses no anomaly input at all.",
                  "Scores enter as their percentile among the fold's training scores (the first version fed raw distances and blew up). "
                  "Calibrated HAR is HAR-RV-L rescaled by its average training error, that is, the residual model with no anomaly input.\n"
                  "At 1 day the signature detector adds +0.8% over calibrated HAR (DM p = 0.002) and beats the signature-free detector in every use. "
                  "This may still be a weekly leverage effect; the clean control (HAR-RV-L plus the 7-day return) has not been run.\n"
                  "At 7 days no use of the score beats its base significantly (residual vs calibrated HAR +0.5%, p = 0.35). Gating fits separate HAR coefficients on 30–60 flagged rows and was fragile.\n"
                  "EUR/USD: the anomaly score improves HAR by 2.5% (1 day) and 1.4% (5 days) but ties bias-corrected HAR (p = 0.99 and 0.55); a signature-free detector does the same.\n"
                  f"Sources: {SRC_WRITEUP} section 6.4; {SRC_FX}.")
cats = ["Score as HAR feature · signature-free", "Score as HAR feature · signature",
        "Calibrated HAR (no anomaly input)", "Residual correction · signature-free", "Residual correction · signature"]
ch = bar_chart(s, 0.667, 2.0, 7.9, 4.15, cats, [("% lower RMSE vs HAR-RV-L", (0.5, 4.9, 8.2, 8.2, 9.0))], [TEAL],
               horizontal=True, legend=False, vmin=0, vmax=11, major=2, gap=45, cat_size=11.5)
p_ = ch.plots[0].series[0].points
p_[0].format.fill.solid(); p_[0].format.fill.fore_color.rgb = C(RUST)
p_[3].format.fill.solid(); p_[3].format.fill.fore_color.rgb = C(RUST)
p_[2].format.fill.solid(); p_[2].format.fill.fore_color.rgb = C("9AA8AC")
stat(s, 9.0, 2.1, 3.65, "+0.8%", "1-day gain of the signature residual over calibrated HAR (DM p = 0.002)")
stat(s, 9.0, 3.55, 3.65, "0", "significant gains from the score at 7 days", color=RUST)
callout(s, 9.0, 5.0, 3.67, 1.15, "EUR/USD: +2.5% and +1.4% vs HAR, but tied with bias-corrected HAR.", size=13)
text(s, 0.667, 6.3, 7.9, 0.35, "Grey = calibration alone. Rust = signature-free detector. Teal = signature detector.", size=11, color=GRAY)

# ---------- A10 takeaways
s = content_slide("Anomaly detection: takeaways",
                  "Signatures make a selective crisis detector, but add little to a good volatility model.",
                  "Summary of the anomaly section. The limit appears to be the target rather than the representation: signatures detect pure-shape anomalies, "
                  "but realized volatility ignores the order of returns. Drawdown, which depends on order, is the natural next target (set up, not yet run).\n"
                  f"Sources: {SRC_WRITEUP} sections 4.5, 6.5 and 8; {SRC_FX}.")
cards = [("LuTarget", "4 / 5 at 6% FPR", "A selective crisis detector",
          "Recency weighting cut lag to 1–21 days. Missed the 2023 banking crisis; an HMM catches all five only by flagging 56% of days.", TEAL),
         ("LuShapes", "AUC ≈ 1.0", "Signatures see path shape",
          "Pure reorderings with identical volatility are caught almost perfectly. Real shapes rarely predict surprises.", TEAL),
         ("LuShieldCheck", "1 of 5 passed", "Weak edge beyond HAR",
          "Only Bitcoin 1 day passed the held-out gate, with a CI that includes zero. EUR/USD failed at 1 and 5 days.", RUST),
         ("LuPercent", "+0.8%", "Small forecast gain",
          "Most of the apparent 9% gain is calibration that a rescaled HAR achieves alone. Next: order-dependent targets like drawdown.", RUST)]
cw4, chh = 5.875, 2.15
for i, (ic, big, hd, bd, col) in enumerate(cards):
    x = 0.667 + (i % 2) * (cw4 + 0.25); y = 2.1 + (i // 2) * (chh + 0.28)
    takeaway_card(s, x, y, cw4, chh, ic, big, hd, bd, col)

# ====================================================================
#                     PART 2 - VOLATILITY FORECASTING
# ====================================================================
divider("Part 2", "Volatility forecasting",
        "Do signatures of the recent path forecast realized volatility better than HAR?",
        "Experiment design   ·   Methods   ·   Metrics   ·   Results",
        "Section divider. At the end of each bar we forecast realized volatility over the next h bars, on Bitcoin (5 minutes to 30 days) "
        "and four FX pairs (1 and 5 trading days).")

# ---------- V1 setup lanes
s = content_slide("Forecasting setup: only the inputs change",
                  "A signature model, the HAR benchmark and signature-free controls all forecast the same target.",
                  "Target: realized volatility over the next h bars (Garman–Klass variance on daily bars, close-to-close on intraday bars).\n"
                  "Signature specification fixed in advance: depth 3, lead-lag plus time, full path of price, activity and signed flow (Binance) or high–low range (Yahoo). 399 features.\n"
                  "HAR-RV-L fits log average future variance from daily, weekly and monthly realized variance plus a negative-return term, then converts to volatility.\n"
                  "Three expanding walk-forward folds on four consecutive blocks; any training row whose label window reaches the first test time is purged. "
                  "Ridge picks alpha by inner purged CV; XGBoost, MLP and LSTM get a small grid with early stopping on a purged inner holdout.\n"
                  f"Sources: {SRC_WRITEUP} section 5.2; {SRC_FX} (Method).")
lanes = [("Signature model", TEAL, ["Recent path\n30 daily or hourly bars", "Lead-lag + time\nprice, activity, range", "Depth-3 signature\n399 features", "Ridge · XGBoost\nMLP · LSTM", "Vol forecast\nover next h"]),
         ("HAR benchmark", GRAY, ["Daily realized\nvariance", "Day, week, month\naverages + leverage", "Linear\nregression", "Also calibrated &\nhourly-RV versions", "Vol forecast\nover next h"]),
         ("Controls", RUST, ["Same window,\nno signature", "Matched lag bank\n399 raw increments", "Multiscale stats\n5 lookbacks", "Same Ridge\nlearner", "Vol forecast\nover next h"])]
ly, lh, lg = 2.05, 0.82, 0.2
for i, (nm, col, stp) in enumerate(lanes):
    y = ly + i * (lh + lg)
    chip(s, 0.667, y + 0.2, 1.85, 0.42, nm, fill=col, size=12.5)
    bw_, gx = 1.75, 0.3
    for j, t_ in enumerate(stp):
        x = 2.75 + j * (bw_ + gx)
        last = j == 4
        box(s, x, y, bw_, lh, fill=(col if last else WHITE), line=(None if last else RULE), radius=0.1)
        text(s, x + 0.08, y, bw_ - 0.16, lh, t_.split("\n"), size=12, color=(WHITE if last else INK), bold=last,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if j < 4: arrow(s, x + bw_ + 0.07, y + lh / 2 - 0.12, 0.16, 0.24, fill=col)
rules = [("LuSigma", "Target", "Realized volatility over the next h bars (Garman–Klass on daily bars)"),
         ("LuLayers", "Walk-forward", "3 expanding folds, purged so no training target overlaps a test day"),
         ("LuScale", "Fair contest", "Spec fixed in advance; every learner tuned the same way")]
for k, (ic, hd, bd) in enumerate(rules):
    x = 0.667 + k * 4.08
    icon(s, ic, x, 5.38, 0.58)
    text(s, x + 0.75, 5.3, 3.15, 0.32, hd, size=15, bold=True)
    text(s, x + 0.75, 5.63, 3.15, 0.95, bd, size=12.5, color=GRAY)

# ---------- V2 horizons + folds chart
s = content_slide("Horizons, assets and walk-forward folds",
                  "Each test fold covers a different Bitcoin era, so a model must work in crashes and calm alike.",
                  "Chart: 30-day realized volatility of Bitcoin (annualised, close-to-close) computed from Aayush/reports/btc_daily_ohlcv.csv, "
                  "with the daily-horizon training block and the three test folds. Fold 1 contains the 2018 bear market and the COVID crash; "
                  "fold 2 the 2021 run-up, the 2022 crashes, FTX and the 2023 banking crisis; fold 3 the recent lower-volatility period.\n"
                  "Intraday horizons use 77 days of Binance trades streamed into 5-second and 1-minute bars; folds Jul 20 – Aug 8, Aug 8 – 27, Aug 27 – Sep 15 2026.\n"
                  "FX: about 2,500 test days per pair from 3 walk-forward folds. FX days run 22:00–22:00 UTC.\n"
                  f"Sources: {SRC_WRITEUP} sections 2 and 5.2; {SRC_FX}.")
trows = [["Market and feed", "Horizons", "Sample", "Forecast rows"],
         ["Bitcoin · Binance trades → 5-s / 1-min bars", "5 min, 1 hour", "Jul 1 – Sep 15, 2026", "~4,000 each"],
         ["Bitcoin · Yahoo daily + Binance hourly path", "1, 7, 30 days", "2015 – 2026 (hourly from 2017)", "~4,250 each"],
         ["FX · Dukascopy hourly bid / ask, 4 pairs", "1, 5 trading days", "Jan 2012 – Oct 2026", "~3,300 per pair"]]
table(s, 0.667, 1.98, 12.0, [4.4, 2.2, 3.3, 2.1], trows, row_h=0.38, size=12)
px = pd.read_csv(f"{REPO}/Aayush/reports/btc_daily_ohlcv.csv", parse_dates=["date"])
px["r"] = np.log(px.close).diff()
px["rv"] = px.r.rolling(30).std() * np.sqrt(365) * 100
px["t"] = yr(px.date)
px = px[px.date >= "2015-01-01"].dropna()
cd = XyChartData()
s1 = cd.add_series("30-day realized vol")
for t_, v_ in zip(px.t.values[::3], px.rv.values[::3]): s1.add_data_point(float(t_), float(v_))
folds = [("Train", 2015.0, 2017.92, "C3CCC6", GRAY), ("Fold 1 test", 2017.92, 2020.88, SOFT, TEAL),
         ("Fold 2 test", 2020.88, 2023.79, "5FA79A", TEAL), ("Fold 3 test", 2023.79, 2026.71, TEAL, TEAL)]
for nm, a, b, _, _ in folds:
    se = cd.add_series(nm)
    for tt in (a + 0.02, (a + b) / 2, b - 0.02): se.add_data_point(tt, 196.0)
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES_NO_MARKERS, Inches(0.667), Inches(4.02), Inches(12.0), Inches(2.7), cd)
ch = gf.chart
style_chart(ch, legend=False, size=11, val_fmt='0"%"', vmin=0, vmax=220, major=50)
xa = ch.category_axis; xa.minimum_scale = 2015; xa.maximum_scale = 2026.8; xa.major_unit = 1
xa.tick_labels.number_format = '0'; xa.tick_labels.number_format_is_linked = False; xa.has_major_gridlines = False
xa.tick_label_position = XL_TICK_LABEL_POSITION.LOW
ser = ch.plots[0].series
ser[0].format.line.color.rgb = C(INK); ser[0].format.line.width = Pt(1.25); ser[0].smooth = False; ser[0].marker.style = XL_MARKER_STYLE.NONE
for k, (nm, a, b, col, lc) in enumerate(folds):
    se = ser[1 + k]; se.smooth = False; se.marker.style = XL_MARKER_STYLE.NONE
    se.format.line.color.rgb = C(col); se.format.line.width = Pt(11)
    dl = se.points[1].data_label; dl.has_text_frame = True; dl.text_frame.text = nm; dl.position = XL_LABEL_POSITION.BELOW
    for r in dl.text_frame.paragraphs[0].runs: r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = C(lc); r.font.name = FONT
text(s, 0.667, 3.72, 8, 0.28, "Bitcoin 30-day realized volatility (annualised) and the daily-horizon folds", size=11.5, bold=True, color=GRAY)

# ---------- V3 methods
s = content_slide("Methods: benchmarks, models and controls",
                  "The controls ask the key question: is it the signature, or just more information about the path?",
                  "HAR-RV-L is the main benchmark. Calibrated HAR rescales HAR by its average training error; HAR on intraday RV feeds it realized variance from hourly bars. "
                  "GARCH is fit once (fixed) or refit every 30 rows on the trailing 1,000 returns (rolling).\n"
                  "The matched lag bank has exactly as many columns as the signature (399 for daily specs): raw, squared, cross-channel and lagged increments of the same channels. "
                  "Multiscale statistics: realized variance, absolute return, range, volume, signed return, downside semivariance, largest move and flow at five look-back scales.\n"
                  "An HMM stress flag was also tested as an extra input; it added nothing at 1 day or longer.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.2, 5.5 and 5.6; {SRC_FX}.")
method_card(s, 0.667, 2.05, cw3, 4.6, "Benchmarks", GRAY,
            [("HAR-RV-L", "Day / week / month RV + leverage term"),
             ("Calibrated HAR", "HAR with its average bias removed"),
             ("HAR on intraday RV", "HAR fed hourly realized variance"),
             ("GARCH(1,1)", "Fixed fit and rolling 30-row refit"),
             ("Training mean", "Constant forecast: the floor")],
            "the industry standard, made fair by calibration.")
method_card(s, 0.667 + cw3 + gap3, 2.05, cw3, 4.6, "Signature models", TEAL,
            [("Ridge on signature", "Primary model: linear, regularised"),
             ("Ridge on stats + signature", "Does the signature add to stats?"),
             ("XGBoost on signature", "Trees, tuned with early stopping"),
             ("MLP on stats + signature", "Feed-forward network, tuned"),
             ("Signature LSTM", "Sequence of signatures over time")],
            "linear isolates the features; nonlinear tests flexibility.")
method_card(s, 0.667 + 2 * (cw3 + gap3), 2.05, cw3, 4.6, "Signature-free controls", RUST,
            [("Matched lag bank", "Same channels, same column count"),
             ("Multiscale stats", "RV, range, volume at 5 lookbacks"),
             ("Summary stats", "Return, volatility, range, flow"),
             ("Ablations", "Depth, lead-lag, channels, lookback"),
             ("FX extras", "Time-of-day, spread, other pairs")],
            "same Ridge learner, so any gap is due to the representation.")

# ---------- V4 metrics
s = content_slide("Metrics: accuracy, significance, stability and bias",
                  "A model counts as better only if it wins on the same test days, in every era, and not just by fixing a bias.",
                  "RMSE is reported as % improvement over HAR-RV-L (positive = lower error). Diebold–Mariano tests use pooled out-of-sample errors with lag equal to the horizon length.\n"
                  "Fold stability: daily folds are Dec 2017 – Nov 2020, Nov 2020 – Oct 2023 and Oct 2023 – Sep 2026.\n"
                  "Bias ratio = mean forecast ÷ mean realized volatility. HAR and GARCH forecast variance and convert to volatility, which biases them upward (Jensen's inequality).\n"
                  "Direction (FX only): is volatility over the next 1 or 5 days above the last 1 or 5 days? About half the days are 'up'.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.2–5.4; {SRC_FX}.")
tiles = [("LuRuler", "RMSE vs HAR", "Out-of-sample error on identical rows, reported as % improvement over HAR-RV-L.", "Accuracy"),
         ("LuScale", "Diebold–Mariano test", "Are two forecasts' errors really different? Pooled, with lag set to the horizon.", "Significance"),
         ("LuLayers", "Fold stability", "Must hold across three eras: 2018–20 bear & COVID, 2021–23 boom & bust, 2023–26 calm.", "Robustness"),
         ("LuGauge", "Bias ratio", "Mean forecast ÷ mean realized volatility. 1.0 is unbiased; HAR and GARCH overshoot.", "Calibration"),
         ("LuThermometer", "Calm vs stressed", "Error split by tercile of realized volatility: does the model fail when it matters?", "Risk"),
         ("LuArrowUpDown", "Direction AUC", "FX: can we rank days where volatility will rise? 0.5 is a coin flip.", "Classification")]
for i, (ic, t_, d_, tag) in enumerate(tiles):
    x = 0.667 + (i % 3) * (tw + tg); y = 2.05 + (i // 3) * (th + 0.22)
    box(s, x, y, tw, th, fill=WHITE, line=RULE)
    icon(s, ic, x + 0.25, y + 0.25, 0.62)
    chip(s, x + tw - 1.5, y + 0.3, 1.25, 0.3, tag, fill=LIGHTG, color=TEAL, size=10.5)
    text(s, x + 0.25, y + 1.0, tw - 0.5, 0.36, t_, size=16, bold=True)
    text(s, x + 0.25, y + 1.38, tw - 0.5, th - 1.45, d_, size=12.5, color=GRAY)

# ---------- V5 BTC model vs HAR
s = content_slide("Bitcoin: path models beat HAR by 8–13%",
                  "% lower RMSE than HAR-RV-L at daily horizons, fold mean. Same rows and folds for every model.",
                  "Ridge on signatures beats HAR at 1 day (+8.4%, p = 8e-4), 7 days (+12.6%, p = 2e-6) and 30 days (+12.7%, p = 0.025), "
                  "and beats the mean forecast in every fold at every horizon.\n"
                  "With equal tuning, the LSTM and MLP catch up at 1 and 7 days and tie Ridge (top models at 1 day are statistically tied, p ≥ 0.07). "
                  "At 30 days only Ridge models beat HAR significantly; there are only ~140 independent 30-day targets.\n"
                  "Intraday: at 5 minutes Ridge on multiscale stats is best (+12.8%, p = 0.004), signature alone +5.5% (p = 0.20). "
                  "At 1 hour HAR and Ridge on multiscale stats tie for first (+0.9%, p = 0.79); every other model is 16–38% worse.\n"
                  f"Sources: {SRC_WRITEUP} section 5.3.")
bar_chart(s, 0.667, 2.0, 8.0, 4.65, ["1 day", "7 days", "30 days"],
          [("Ridge · signature", (8.4, 12.6, 12.7)), ("Ridge · stats + signature", (8.5, 11.4, 13.0)),
           ("Signature LSTM", (9.1, 11.4, 3.7)), ("MLP · stats + signature", (7.7, 7.6, 1.6)),
           ("XGBoost · signature", (7.2, 6.0, 2.8))],
          [TEAL, SLATE, SOFT, "C98B6B", RUST], vmin=0, vmax=15, major=5, gap=70, overlap=-5, label_size=9.5, size=11, cat_size=12.5)
text(s, 9.0, 2.05, 3.65, 0.35, "Intraday horizons", size=16, bold=True, color=TEAL)
stat(s, 9.0, 2.5, 3.65, "+5.5%", "5 min: signature alone vs HAR (p = 0.20). Multiscale stats did best: +12.8%.", big_size=30, h_big=0.52, label_size=12.5)
stat(s, 9.0, 3.85, 3.65, "≈ 0%", "1 hour: HAR ties multiscale stats; signature models are worse.", color=RUST, big_size=30, h_big=0.52, label_size=12.5)
callout(s, 9.0, 5.2, 3.67, 1.45, "Ridge on signatures beat the mean forecast in every fold at every horizon.", size=13)

# ---------- V6 sig vs controls
s = content_slide("Is it the signature? A matched lag bank ties",
                  "Ridge on signatures vs the same Ridge on signature-free inputs. Above zero = signature wins.",
                  "Same Ridge, same folds, pooled RMSE and Diebold–Mariano p-values.\n"
                  "vs matched lag bank: +14.4% (p = 0.025) at 5 min, −1.4% (0.55) at 1 hour, −2.8% (0.22) at 1 day, +4.9% (0.11) at 7 days, +0.5% (0.72) at 30 days.\n"
                  "vs multiscale stats: −8.3%, −22.3%, +8.8%, +16.7%, +21.8% (all daily-and-longer p < 5e-4).\n"
                  "vs summary stats: −4.7%, −6.2%, +7.2%, +10.8%, +10.5%.\n"
                  "Reading: the gain over HAR comes from giving a regularised linear model the within-window increments across price, activity and range; "
                  "signature geometry is not shown to be required. A plausible (untested) reason is that HAR fixes its lag weights while Ridge learns them.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.3 and 5.4.")
bar_chart(s, 0.667, 2.0, 8.1, 4.65, ["5 min", "1 hour", "1 day", "7 days", "30 days"],
          [("vs matched lag bank", (14.4, -1.4, -2.8, 4.9, 0.5)), ("vs multiscale stats", (-8.3, -22.3, 8.8, 16.7, 21.8)),
           ("vs summary stats", (-4.7, -6.2, 7.2, 10.8, 10.5))],
          [TEAL, SLATE, RUST], vmin=-30, vmax=30, major=10, gap=60, overlap=-5, label_size=9.5, cat_size=12.5)
stat(s, 9.1, 2.1, 3.55, "+7–22%", "Signatures beat hand-built statistics at 1 day and longer", big_size=30, h_big=0.52, label_size=12.5)
stat(s, 9.1, 3.45, 3.55, "Tie", "with a raw lag bank of the same size, except at 5 min (+14.4%)", color=RUST, big_size=30, h_big=0.52, label_size=12.5)
callout(s, 9.1, 4.85, 3.57, 1.8, "The gain comes from feeding the within-window path to a regularised model, not from signature geometry itself.", size=13)

# ---------- V7 calibration
s = content_slide("Part of the gain over HAR is a bias correction",
                  "HAR and GARCH systematically overshoot volatility; Ridge on signatures does not.",
                  "Left: mean forecast ÷ mean realized volatility, pooled (1.0 is unbiased). Rolling GARCH refit cuts 30-day RMSE from 9.3e-2 to 7.2e-2 but still loses to HAR and the mean.\n"
                  "Right: Bitcoin, % lower RMSE than daily HAR for three ways to beat it. HAR with bias removed was not run at 30 days. "
                  "On post-2017 rows, calibrated HAR is the best 1-day model (RMSE 0.01425 vs 0.01450 for Ridge on the daily-path signature, p = 0.36). "
                  "At 7 days the signature leads calibrated HAR by 3.9% (p = 0.07).\n"
                  "The hourly-path signature beats its matched lag bank by 9–14% but ties multiscale RV stats from the same hourly window.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.3, 5.4 and 5.6; {SRC_FX} (Finding 1).")
text(s, 0.667, 2.0, 5.9, 0.3, "Forecast bias ratio (1.0 = unbiased)", size=13, bold=True, color=INK)
ch = bar_chart(s, 0.667, 2.3, 5.9, 3.75, ["1 day", "7 days", "30 days"],
               [("GARCH fixed", (1.35, 1.30, 1.41)), ("GARCH rolling", (1.33, 1.25, 1.27)),
                ("HAR-RV-L", (1.24, 1.19, 1.19)), ("Ridge · signature", (0.93, 0.98, 0.97))],
               ["C98B6B", RUST, GRAY, TEAL], fmt='0.00', val_fmt='0.0', vmin=0.6, vmax=1.5, major=0.2, gap=60, overlap=-5, label_size=9.5, cat_size=12)
set_cross(ch, 1.0)
ch.category_axis.format.line.color.rgb = C(INK); ch.category_axis.format.line.width = Pt(1.25)
text(s, 6.77, 2.0, 5.9, 0.3, "Bitcoin: % lower RMSE than daily HAR", size=13, bold=True, color=INK)
bar_chart(s, 6.77, 2.3, 5.9, 3.75, ["1 day", "7 days", "30 days"],
          [("Hourly-path signature", (4.6, 10.7, 15.4)), ("HAR on hourly RV", (5.2, 6.1, 7.1)),
           ("HAR, bias removed", (8.2, 8.1, None))],
          [TEAL, GRAY, "C3CCC6"], vmin=0, vmax=18, major=5, gap=60, overlap=-5, label_size=9.5, cat_size=12)
callout(s, 0.667, 6.15, 12.0, 0.55,
        [("At 1 day, removing HAR's bias closes the gap entirely. ", {"bold": True}),
         ("The signature's edge is clearest at 7 and 30 days.", {"bold": False})], size=13)

# ---------- V8 ablations heatmap
s = content_slide("What drives the gain: depth and channels",
                  "Bitcoin, Ridge on signatures: % lower RMSE from one construction change. Darker = bigger gain.",
                  "Descriptive ablations on the same folds; they did not choose the main specification (depth 3, lead-lag + time, full path, 30-day lookback).\n"
                  "Spec sweep chosen on folds 1–2 and confirmed on fold 3 (1 day / 7 days, % better than HAR on fold 3): main 9.6 / 20.9; depth 4 10.7 / 22.1; "
                  "depth 2 5.4 / 15.1; no lead-lag 9.9 / 21.1; price + volume only 6.1 / 16.2; 60-day lookback 6.2 / 16.7. The pre-declared spec is at or near the best.\n"
                  "Using only the price path throws away most of the benefit: price-only is the worst dimension setting at every horizon.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.3 and 5.7.")
abl = [("Levels 1–2 vs level 1", [11.5, 7.8, 7.8, 8.0, 6.0]), ("Levels 1–3 vs level 1", [28.9, 11.6, 12.1, 14.7, 8.8]),
       ("Lead-lag + time vs raw path", [9.3, 5.4, 9.4, 7.5, 0.3]), ("Time only vs raw path", [-0.6, 2.8, 4.8, 6.7, -0.4]),
       ("Price + activity vs price only", [11.4, 17.1, 4.0, 14.6, -1.5]), ("Full path vs price only", [11.2, 17.2, 12.7, 26.8, 10.1])]
def heat(v):
    if v < 0: return "F0D9CF"
    if v < 3: return "EEF3EF"
    if v < 8: return "CFE9DE"
    if v < 13: return "A9E4CF"
    if v < 20: return "6FC1A6"
    return "2E8C7A"
rows = [["Change to the signature", "5 min", "1 hour", "1 day", "7 days", "30 days"]]
fills = [[None] * 6]
for nm, vals in abl:
    rows.append([nm] + [f"{v:+.1f}%".replace("-", "−") for v in vals]); fills.append([WHITE] + [heat(v) for v in vals])
tb_ = table(s, 0.667, 2.05, 8.0, [3.0, 1.0, 1.0, 1.0, 1.0, 1.0], rows, row_h=0.6, size=13, fills=fills)
for i, (nm, vals) in enumerate(abl):
    for j, v in enumerate(vals):
        if v >= 20:
            for r in tb_.cell(i + 1, j + 1).text_frame.paragraphs[0].runs: r.font.color.rgb = C(WHITE); r.font.bold = True
stat(s, 9.05, 2.1, 3.6, "+10–27%", "from adding activity and range channels to the price path", big_size=30, h_big=0.52, label_size=12.5)
stat(s, 9.05, 3.4, 3.6, "+9–29%", "from adding signature levels 2 and 3 to level 1", big_size=30, h_big=0.52, label_size=12.5)
callout(s, 9.05, 4.75, 3.62, 1.5, "Depth 4 ≈ depth 3. A 60-day lookback or dropping the range channel hurt.", size=13)
text(s, 0.667, 6.35, 8.0, 0.3, "Same Ridge and folds; % change in RMSE against each control, positive is better.", size=11, color=GRAY)

# ---------- V9 FX vs HAR, all four pairs
s = content_slide("Four FX pairs: no reliable gain over HAR",
                  "The same signature model on EUR/USD, GBP/USD, USD/JPY and AUD/USD. The hourly path adds little in FX.",
                  "Left: signature model on each pair's own hourly path (original price, activity and range channels, standardised inputs capped at ±5 SD), "
                  "% lower RMSE than daily HAR-RV-L, mean over 3 walk-forward folds. Range −3.1% to +1.8%; none beats HAR reliably. "
                  "No pair beats HAR with its bias removed, in any variant.\n"
                  "EUR/USD detail (main run): signature −1.2% (1d) and −4.6% (5d) vs HAR, DM p = 0.36 and 0.06; HAR with bias removed +2.5% and +1.6%. "
                  "The one EUR/USD model that beats HAR at 1 day (multiscale statistics, +2.8%) is no better than bias-removed HAR (+2.5%, p = 0.65).\n"
                  "EUR/USD-specific channels (time-of-day-adjusted price and range, abnormal bid-ask spread) made forecasts slightly worse: "
                  "1 day +1.7% original vs −8.4% to 0.0% adjusted.\n"
                  "Right: HAR fed with hourly realized volatility vs HAR on daily volatility. On Bitcoin the hourly path carries real information; "
                  "on all four FX pairs it carries almost none, which caps what any path model can do.\n"
                  f"Sources: {SRC_FX} (Findings 1, 3 and 6); vol_experiments_fx/vol_fx.ipynb sections 9-10.")
text(s, 0.667, 2.0, 5.6, 0.3, "Signature model vs daily HAR: % lower RMSE", size=13, bold=True, color=INK)
bar_chart(s, 0.667, 2.3, 5.6, 3.75, ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD"],
          [("1 day", (1.8, -1.0, -0.1, -0.8)), ("5 days", (-0.6, -1.3, -1.2, -3.1))],
          [TEAL, SLATE], vmin=-4, vmax=3, major=1, gap=70, overlap=-5, label_size=10, cat_size=12)
text(s, 6.6, 2.0, 6.07, 0.3, "Does hourly data help HAR itself? % vs daily HAR", size=13, bold=True, color=INK)
ch = bar_chart(s, 6.6, 2.3, 6.07, 3.75,
               ["BTC · 1 day", "BTC · 7 days", "BTC · 30 days", "EUR · 1 day", "EUR · 5 days", "GBP · 1 day", "GBP · 5 days",
                "JPY · 1 day", "JPY · 5 days", "AUD · 1 day", "AUD · 5 days"],
               [("HAR on hourly RV", (5.2, 6.1, 7.1, -0.4, -1.4, 0.2, 0.0, 0.2, -0.1, -1.2, -2.1))], [RUST],
               horizontal=True, legend=False, vmin=-4, vmax=9, major=2, gap=35, label_size=9.5, size=10.5)
for i in range(3):
    p = ch.plots[0].series[0].points[i]; p.format.fill.solid(); p.format.fill.fore_color.rgb = C(TEAL)
callout(s, 0.667, 6.15, 12.0, 0.55,
        [("No pair beats bias-corrected HAR. ", {"bold": True}),
         ("At 1 and 5 days the FX hourly path holds little the daily volatility history doesn't already contain.", {"bold": False})], size=13)

# ---------- V10 FX lags + direction
s = content_slide("Signatures beat raw lags, not direction calls",
                  "Left: signature vs the same hourly path as raw numbers. Right: will FX volatility rise?",
                  "Left: pooled test RMSE on identical days, same number of inputs. All significant (Diebold–Mariano p < 0.01) except AUD/USD at 5 days (p = 0.05). "
                  "GBP/USD is left out: before the input cap its runs were dominated by the Brexit vote.\n"
                  "Right: target is whether volatility over the next 1 or 5 days exceeds the last 1 or 5 days. AUC on ~2,490 test days per pair. "
                  "About 800 signature features in a logistic model overfit. Used through the volatility forecast instead, the signature ranks direction about as well as HAR "
                  "(EUR/USD 0.751 vs 0.754 at 5 days).\n"
                  "A neural network on the signature did much worse than Ridge on both assets (−59% and −42% vs HAR on EUR/USD).\n"
                  f"Sources: {SRC_FX} (Findings 2 and 4).")
text(s, 0.667, 2.0, 5.5, 0.3, "Signature vs raw hourly lags: % lower RMSE", size=13, bold=True, color=INK)
ch = bar_chart(s, 0.667, 2.3, 5.5, 3.6, ["BTC · 1 day", "BTC · 7 days", "EUR · 1 day", "EUR · 5 days", "JPY · 1 day", "JPY · 5 days",
                                         "AUD · 1 day", "AUD · 5 days"],
               [("Signature vs raw lags", (12.5, 13.6, 5.7, 10.4, 8.5, 11.1, 9.7, 12.4))], [TEAL],
               horizontal=True, legend=False, vmin=0, vmax=16, major=4, gap=35, label_size=10, size=10.5)
for i in (0, 1):
    p = ch.plots[0].series[0].points[i]; p.format.fill.solid(); p.format.fill.fore_color.rgb = C(SLATE)
text(s, 0.667, 5.95, 5.5, 0.25, "GBP/USD left out: its uncapped runs were dominated by the Brexit vote.", size=10.5, color=GRAY)
text(s, 6.5, 2.0, 6.17, 0.3, "Direction AUC: will volatility rise? (0.5 = coin flip)", size=13, bold=True, color=INK)
bar_chart(s, 6.5, 2.3, 6.17, 3.8, ["EUR · 1d", "GBP · 1d", "JPY · 1d", "AUD · 1d", "EUR · 5d", "GBP · 5d", "JPY · 5d", "AUD · 5d"],
          [("Logistic on HAR features", (0.793, 0.787, 0.778, 0.801, 0.745, 0.741, 0.724, 0.718)),
           ("+ hourly signature", (0.714, 0.660, 0.680, 0.749, 0.680, 0.612, 0.600, 0.598))],
          [GRAY, TEAL], fmt='0.00', val_fmt='0.0', vmin=0.5, vmax=0.85, major=0.1, gap=55, overlap=-5, label_size=8.5, size=10.5, cat_size=10)
callout(s, 0.667, 6.2, 12.0, 0.5,
        [("Raw lags do 6–14% worse on both assets, ", {"bold": True}),
         ("but adding the signature lowered direction AUC on every pair and horizon.", {"bold": False})], size=13)

# ---------- V11 FX robustness
s = content_slide("Extra channels hurt; one shock breaks a model",
                  "Adding other currency pairs to the path made forecasts worse; the Brexit vote broke an uncapped model.",
                  "Left: signature model, % RMSE improvement over HAR at 5 days, own pair vs adding a dollar factor or the other three pairs' hourly prices. "
                  "The 1-day picture is the same: every addition moves the bars down. Adding all three pairs is significantly worse than the own pair on 5 of 8 pair-horizons; "
                  "adding a single pair was worse in 18 of 24 combinations, significantly in 13. Each extra channel adds hundreds of signature features on ~3,300 training days.\n"
                  "Right: GBP/USD 5-day volatility on the eight days with the largest signature errors (Jun–Jul 2016), before the fix. "
                  "The 22-day window still contained the 23 June vote, and the model forecast four to six times the volatility that followed. "
                  "Capping each standardised input at ±5 SD took GBP/USD from −35.7% / −51.0% vs HAR to −1.0% / −1.3%.\n"
                  f"Sources: {SRC_FX} (Finding 6 and Robustness).")
text(s, 0.667, 2.0, 5.6, 0.3, "5-day forecasts: % lower RMSE than HAR", size=13, bold=True, color=INK)
bar_chart(s, 0.667, 2.3, 5.6, 3.75, ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD"],
          [("Own pair", (-0.6, -1.3, -1.2, -3.1)), ("+ dollar factor", (-4.1, -2.8, -4.4, -4.8)), ("+ other three pairs", (-8.1, -6.2, -7.8, -8.5))],
          [TEAL, SLATE, RUST], vmin=-10, vmax=0, major=2, gap=60, overlap=-5, label_size=9, cat_size=12)
text(s, 6.6, 2.0, 6.07, 0.3, "GBP/USD after the Brexit vote: 5-day volatility (%)", size=13, bold=True, color=INK)
days = [("30 Jun", 1.92, 3.89, 8.99), ("5 Jul", 2.26, 2.90, 9.70), ("6 Jul", 2.15, 2.69, 10.68), ("7 Jul", 2.62, 2.49, 10.33),
        ("18 Jul", 1.67, 2.84, 9.05), ("19 Jul", 1.60, 3.04, 9.22), ("20 Jul", 1.62, 2.79, 9.07), ("21 Jul", 1.63, 2.64, 8.75)]
bar_chart(s, 6.6, 2.3, 6.07, 3.75, [d[0] for d in days],
          [("Realized", [d[1] for d in days]), ("HAR forecast", [d[2] for d in days]), ("Uncapped signature", [d[3] for d in days])],
          [INK, GRAY, RUST], labels=False, val_fmt='0"%"', vmin=0, vmax=12, major=2, gap=50, overlap=-5, cat_size=10.5)
callout(s, 0.667, 6.15, 12.0, 0.55,
        [("Fix: cap standardised inputs at ±5 SD. ", {"bold": True}),
         ("GBP/USD went from −51% to −1.3% vs HAR at 5 days; the cap is neutral or helpful elsewhere.", {"bold": False})], size=13)

# ---------- V12 takeaways
s = content_slide("Volatility forecasting: takeaways",
                  "The path helps when it holds information HAR lacks, as on Bitcoin.",
                  "Summary of the volatility section.\n"
                  "Next tests with the best chance of a gain: longer FX horizons (on Bitcoin the gain grew with horizon), pooling pairs to multiply training data, "
                  "and scheduled-release calendars as an extra input for FX. Drop: neural networks on signatures, time-of-day adjustment, cross-pair channels.\n"
                  f"Sources: {SRC_WRITEUP} sections 5.4, 5.6 and 8; {SRC_FX} (Next).")
cards = [("LuCircleCheck", "+8–13%", "Bitcoin beats HAR at 1–7 days",
          "Ridge on the full multi-channel path, significant in all three eras. The edge grows with the horizon.", TEAL),
         ("LuShapes", "Ties lag bank", "Not unique to signatures",
          "A raw lag bank of the same size matches them at 1 hour to 30 days. Multiscale stats win intraday.", TEAL),
         ("LuGauge", "~20% overshoot", "Calibration matters",
          "HAR and GARCH overshoot volatility. Bias-corrected HAR closes the 1-day gap on its own.", RUST),
         ("LuGlobe", "FX: no gain", "Signatures transfer; the gain doesn't",
          "On 4 FX pairs the hourly path holds little extra. Signatures still beat raw lags by 6–12%.", RUST)]
for i, (ic, big, hd, bd, col) in enumerate(cards):
    x = 0.667 + (i % 2) * (cw4 + 0.25); y = 2.1 + (i // 2) * (chh + 0.28)
    takeaway_card(s, x, y, cw4, chh, ic, big, hd, bd, col)

# ====================================================================
# reorder: 1-4, new slides, 13-15 ; drop old 5-12
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
old_keep_front, old_drop, old_keep_back = ids[:4], ids[4:12], ids[12:15]
new_ids = ids[15:]
for el in ids: sldIdLst.remove(el)
for el in old_keep_front + new_ids + old_keep_back: sldIdLst.append(el)
for el in old_drop:
    prs.part.drop_rel(el.get(qn("r:id")))

# page numbers
for n, sl in enumerate(prs.slides, start=1):
    if n == 1: continue
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().isdigit() and sh.left > Inches(11) and sh.top > Inches(6.9):
            sh.text_frame.paragraphs[0].runs[0].text = f"{n:02d}"
prs.save(OUT)
print("slides:", len(prs.slides))
