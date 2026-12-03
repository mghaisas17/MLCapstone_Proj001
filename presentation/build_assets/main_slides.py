# Simplified main slides for the anomaly + volatility sections (exec'd after the helper block).

def notes(slide, talk, detail):
    slide.notes_slide.notes_text_frame.text = "TALK TRACK\n" + talk.strip() + "\n\nDETAIL AND SOURCES\n" + detail.strip()

def set_lbl_skip(ch, n=1):
    ax = ch.category_axis._element
    el = etree.SubElement(ax, qn("c:tickLblSkip")); el.set("val", str(n))
    nm = ax.find(qn("c:noMultiLvlLbl"))
    ax.remove(el)
    if nm is not None: nm.addprevious(el)
    else: ax.append(el)
    el2 = etree.SubElement(ax, qn("c:tickMarkSkip")); el2.set("val", str(n)); ax.remove(el2); el.addnext(el2)

def line_chart(slide, x, y, w, h, cats, series, colors, widths, dashes=None, markers=None, legend=True,
               val_fmt='0"%"', vmin=None, vmax=None, major=None, size=11):
    cd = CategoryChartData(); cd.categories = cats
    for n, v in series: cd.add_series(n, v)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    style_chart(ch, legend=legend, size=size, val_fmt=val_fmt, vmin=vmin, vmax=vmax, major=major)
    for k, se in enumerate(ch.plots[0].series):
        se.smooth = False
        mk = markers[k] if markers else False
        if mk:
            se.format.line.fill.background()
            se.marker.style = XL_MARKER_STYLE.CIRCLE; se.marker.size = 6
            se.marker.format.fill.solid(); se.marker.format.fill.fore_color.rgb = C(colors[k])
            se.marker.format.line.fill.background()
        else:
            se.marker.style = XL_MARKER_STYLE.NONE
            se.format.line.color.rgb = C(colors[k]); se.format.line.width = Pt(widths[k])
            if dashes and dashes[k]: se.format.line.dash_style = 4
    ch.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    return ch

def step_flow(slide, y, steps, fill=TEAL, h=1.05, x0=0.667, total=12.0, gap=0.35, size=12.5):
    n = len(steps); bw = (total - gap * (n - 1)) / n
    for i, (hd, sub) in enumerate(steps):
        x = x0 + i * (bw + gap)
        last = i == n - 1
        box(slide, x, y, bw, h, fill=(fill if last else WHITE), line=(None if last else RULE), radius=0.1)
        text(slide, x + 0.15, y, bw - 0.3, h,
             [[(hd, {"bold": True, "size": 15, "color": WHITE if last else INK})],
              [(sub, {"size": size, "color": "D4E4E4" if last else GRAY})]],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if not last: arrow(slide, x + bw + 0.08, y + h / 2 - 0.13, 0.19, 0.26, fill=fill)

def card(slide, x, y, w, h, head, col, lines, size=13.5):
    box(slide, x, y, w, h, fill=WHITE, line=RULE)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.36, head, size=16, bold=True, color=col)
    paras = []
    for ln in lines:
        paras.append(ln if isinstance(ln, list) else [(ln, {})])
    text(slide, x + 0.25, y + 0.68, w - 0.5, h - 0.8, paras, size=size, color=INK, spacing=7)

# ====================================================================
#                       PART 1 - ANOMALY DETECTION
# ====================================================================
s = divider("Part 1", "Anomaly detection",
            "Does a signature anomaly score warn of volatility that HAR doesn't expect?",
            "Question   ·   Setup   ·   Results", "")
notes(s, """
My first part is anomaly detection. The usual way to judge an anomaly detector is to ask whether it flags crashes. But
volatility clusters, so almost any score that tracks volatility will look good on that test. I asked a harder question:
does a signature-based anomaly score tell us something a standard volatility model does not already know?
""", "Section divider.")

# ---------- 1. the question (illustration of HAR surprises)
s = content_slide("The question: what does HAR miss?", "Some days, realized volatility lands far above the HAR forecast. Can an anomaly score see those days coming?", "")
px = pd.read_csv(f"{REPO}/Aayush/reports/btc_daily_ohlcv.csv", parse_dates=["date"])
px = px[px.date >= "2015-01-01"].reset_index(drop=True)
gk = 0.5 * np.log(px.high / px.low) ** 2 - (2 * np.log(2) - 1) * np.log(px.close / px.open) ** 2
gk = gk.clip(lower=1e-8)
d = pd.DataFrame({"date": px.date, "rv": gk})
d["rv_w"] = d.rv.rolling(7).mean(); d["rv_m"] = d.rv.rolling(30).mean()
d["y"] = d.rv[::-1].rolling(7).mean()[::-1].shift(-1)          # mean variance over the next 7 days
d = d.dropna()
X = np.column_stack([np.ones(len(d)), np.log(d.rv), np.log(d.rv_w), np.log(d.rv_m)])
Y = np.log(d.y.values)
tr = (d.date < "2022-01-01").values
beta, *_ = np.linalg.lstsq(X[tr], Y[tr], rcond=None)
te = ((d.date >= "2022-01-01") & (d.date < "2023-01-01")).values
fc = np.sqrt(365 * np.exp(X[te] @ beta)) * 100
rl = np.sqrt(365 * d.y.values[te]) * 100
ratio = np.log(rl / fc); thr = np.quantile(ratio, 0.8)
sur = [float(r) if q >= thr else None for r, q in zip(rl, ratio)]
dates = d.date[te].reset_index(drop=True)
cats = [dt.date() for dt in dates]
ch = line_chart(s, 0.667, 2.0, 7.9, 4.4, cats,
                [("Realized volatility, next 7 days", [float(v) for v in rl]), ("HAR forecast", [float(v) for v in fc]),
                 ("Surprise day (top 20% miss)", sur)],
                [INK, TEAL, RUST], [1.5, 2.0, 0], markers=[False, False, True], vmin=0, vmax=140, major=20)
dax = ch.category_axis._element
for tag, val in (("c:majorUnit", "1"), ("c:majorTimeUnit", "months")):
    el = dax.find(qn(tag))
    if el is None:
        el = etree.SubElement(dax, qn(tag))
    el.set("val", val)
order = ["c:axId","c:scaling","c:delete","c:axPos","c:majorGridlines","c:minorGridlines","c:title","c:numFmt","c:majorTickMark","c:minorTickMark","c:tickLblPos","c:spPr","c:txPr","c:crossAx","c:crosses","c:crossesAt","c:auto","c:lblOffset","c:baseTimeUnit","c:majorUnit","c:majorTimeUnit","c:minorUnit","c:minorTimeUnit","c:extLst"]
kids = sorted(list(dax), key=lambda e: order.index(e.tag.replace("{http://schemas.openxmlformats.org/drawingml/2006/chart}", "c:")) if e.tag.replace("{http://schemas.openxmlformats.org/drawingml/2006/chart}", "c:") in order else 99)
for e in kids: dax.remove(e)
for e in kids: dax.append(e)
ch.category_axis.tick_labels.number_format = "mmm"; ch.category_axis.tick_labels.number_format_is_linked = False
ch.category_axis.tick_labels.font.size = Pt(10.5)
steps = [("1", "HAR forecasts volatility", "From recent daily, weekly and monthly volatility."),
         ("2", "Some days it misses badly", "A surprise is a day in the top 20% of misses: realized far above forecast."),
         ("3", "Can a score flag them?", "Rank days by anomaly score. AUC 0.5 = no better than chance.")]
for k, (n, hd, bd) in enumerate(steps):
    yy = 2.1 + k * 1.5
    box(s, 8.95, yy, 0.42, 0.42, fill=TEAL if k < 2 else RUST, line=None, shape=MSO_SHAPE.OVAL)
    text(s, 8.95, yy, 0.42, 0.42, n, size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.55, yy - 0.02, 3.1, 0.34, hd, size=15, bold=True)
    text(s, 9.55, yy + 0.36, 3.1, 0.95, bd, size=12.5, color=GRAY)
text(s, 0.667, 6.45, 7.9, 0.25, "Illustration: Bitcoin, 2022. HAR fitted on 2015–2021 daily data; vol annualised.", size=10.5, color=GRAY)
notes(s, """
Here is the idea in one picture. The black line is Bitcoin's realized volatility over the next week, through 2022. The
teal line is what HAR predicted. HAR is the standard volatility model: it forecasts tomorrow's volatility from the last
day, week and month. Most of the time it tracks well. But on some days, the red dots, volatility comes in far above
the forecast. We call the worst 20% of these misses "surprises". My question is: can a path-signature anomaly score
rank those surprise days above normal days? I measure that with AUC: 0.5 means no better than a coin flip, 1.0 is perfect.
""", f"""
The chart is an illustration built for this slide from Aayush/reports/btc_daily_ohlcv.csv: Garman-Klass daily variance,
log-HAR on daily, 7-day and 30-day averages, fitted on 2015-2021 and applied to 2022, target = mean variance over the next 7 days.
In the study itself, HAR is refitted inside each walk-forward fold and surprises are the top 20% of signed log-volatility errors per fold.
AUC is averaged across low, medium and high HAR-risk buckets so a detector gets no credit for just tracking the volatility level.
Sources: {SRC_WRITEUP} section 6.2; {SRC_FX}.""")

# ---------- 2. setup
s = content_slide("Setup: same detectors, with and without signatures",
                  "Any difference in results comes from the signature, because everything else is held fixed.", "")
step_flow(s, 2.05, [("Recent window", "Last 1–30 days of bars"), ("Path", "Return, volume, range, order flow"),
                    ("Signature", "Depth 2–4 summary of the path's shape"), ("Detector", "Anomaly score for each day")], h=1.1)
cy, chh2 = 3.5, 3.15
card(s, 0.667, cy, 3.83, chh2, "Four detectors", TEAL,
     ["Mahalanobis distance", "Isolation Forest", "Autoencoder", "Hidden Markov model",
      [("Each also runs on raw lags and summary stats instead of the signature.", {"color": GRAY, "size": 12.5})]])
box(s, 0.667 + 4.085, cy, 3.83, chh2, fill=WHITE, line=RULE)
text(s, 0.667 + 4.085 + 0.25, cy + 0.2, 3.3, 0.36, "Markets and horizons", size=16, bold=True, color=TEAL)
mx = 0.667 + 4.085 + 0.25
for k, (mk, hs, col) in enumerate([("Bitcoin", ["1 hour", "1 day", "7 days"], TEAL), ("EUR/USD", ["1 day", "5 days"], RUST)]):
    yy = cy + 0.75 + k * 1.15
    text(s, mx, yy, 3.3, 0.3, mk, size=14, bold=True)
    for j, hh in enumerate(hs):
        chip(s, mx + j * 1.08, yy + 0.38, 0.98, 0.36, hh, fill=col, size=12)
text(s, mx, cy + 2.72, 3.35, 0.3, "Binance 2017–2026 · Dukascopy 2012–2026", size=11.5, color=GRAY)
card(s, 0.667 + 2 * 4.085, cy, 3.83, chh2, "A fair test", RUST,
     [[("Metric: ", {"bold": True}), ("surprise AUC (0.5 = nothing beyond HAR)", {})],
      [("Select: ", {"bold": True}), ("~250 setups ranked on folds 1–2", {})],
      [("Judge: ", {"bold": True}), ("once, on unseen fold 3", {})],
      [("Pass: ", {"bold": True}), ("signature beats signature-free (p < 0.05)", {})]])
notes(s, """
The pipeline has four steps. Take a recent window of bars, turn it into a path with return, volume, range and order-flow
channels, compute its signature, which is a fixed-length summary of the path's shape, and feed that to an anomaly detector.
I used four standard detectors. The key design choice: every detector is also run on signature-free inputs, raw lags and
summary statistics of the same window. So if the signature version wins, it is because of the signature.
I tested Bitcoin at one hour, one day and seven days, and EUR/USD at one and five days.
To keep it honest, I tried about 250 setups, picked the best on the first two time folds, and judged it only once on
the last, unseen fold. To pass, the signature detector has to beat the best signature-free detector there.
""", f"""
Windows: 1 hour = 1 day of 5-minute bars; 1 day = 7 days of hourly bars; 7 days = 30 days of hourly bars. Window lengths of 0.5x, 1x, 2x also tried.
Signature: depth 2-4, with or without lead-lag, optionally divided by the volatility before the window (shape only).
Signature-free inputs: a lag bank with the same number of columns, hand-built stats, raw block sums. HMM only at 7 days.
Gate: block bootstrap on fold 3, one-sided p < 0.05.
GBP/USD, USD/JPY and AUD/USD anomaly runs are coded (anomaly_fx.ipynb section 8) but have no saved results, so only EUR/USD is shown.
Sources: {SRC_WRITEUP} section 6.2; {SRC_FX}.""")

# ---------- 3. result AUC
s = content_slide("Result: little signal beyond HAR",
                  "Surprise AUC on the unseen test fold. Bars above 0.5 mean the score knows something HAR doesn't.", "")
ch = bar_chart(s, 0.667, 2.0, 7.9, 4.65, ["BTC · 1 hour", "BTC · 1 day", "BTC · 7 days", "EUR/USD · 1 day", "EUR/USD · 5 days"],
               [("Signature detector", (0.545, 0.582, 0.500, 0.488, 0.527)),
                ("Signature-free detector", (0.526, 0.539, 0.564, 0.490, 0.479))],
               [TEAL, RUST], fmt='0.00', val_fmt='0.00', vmin=0.44, vmax=0.62, major=0.04, gap=60, overlap=-5, cat_size=11)
set_cross(ch, 0.5)
ch.category_axis.format.line.color.rgb = C(INK); ch.category_axis.format.line.width = Pt(1.25)
text(s, 9.0, 2.05, 3.67, 0.35, "Did the signature win?", size=16, bold=True, color=INK)
res = [("BTC · 1 hour", "No", "p = 0.06"), ("BTC · 1 day", "Yes", "p = 0.04"), ("BTC · 7 days", "No", "p = 0.84"),
       ("EUR/USD · 1 day", "No", "p = 0.50"), ("EUR/USD · 5 days", "No", "p = 0.18")]
for k, (nm, ok, p) in enumerate(res):
    yy = 2.55 + k * 0.62
    yes = ok.startswith("Yes")
    box(s, 9.0, yy, 3.67, 0.52, fill=LIGHTG if yes else LRUST, line=None, radius=0.15)
    text(s, 9.18, yy, 1.8, 0.52, nm, size=13, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 10.95, yy, 1.6, 0.52, [[(ok, {"bold": True, "color": TEAL if yes else RUST}), ("  " + p, {"size": 11, "color": GRAY})]],
         size=13, anchor=MSO_ANCHOR.MIDDLE)
callout(s, 9.0, 5.75, 3.67, 0.9, "1 of 5 tests passed, and its confidence interval includes zero.", size=13)
notes(s, """
Here is the main result. Each pair of bars is one market and horizon, measured on the unseen test fold. Teal is the best
signature detector, rust is the best signature-free detector, and the black line is 0.5, which means no information
beyond HAR. Everything sits close to that line: AUCs between about 0.48 and 0.58.
Only one test passed: Bitcoin at one day, where the signature detector scored 0.58 against 0.54. Even that is borderline,
because the confidence interval for the difference includes zero. At one hour and seven days on Bitcoin, and at both
horizons on EUR/USD, the signature detector did not beat the simpler alternative.
So the honest answer is: signature anomaly scores add very little beyond what HAR already knows.
""", f"""
BTC 1 day: AUC difference +0.043, one-sided bootstrap p = 0.04, two-sided 95% interval [-0.005, 0.104].
The 1-day winner is a 14-feature, 7-day price-only path, so it may partly encode the weekly leverage effect (falls lead to more volatility than HAR expects).
At 7 days, signature setups that ranked best on folds 1-2 fell to chance on fold 3: selection over ~250 configs overfits.
The FX HTML report lists 0.531 for the BTC 1-day signature-free cell; the dedicated BTC sources give 0.539, used here.
Sources: {SRC_WRITEUP} section 6.3; {SRC_FX} (Finding 5).""")

# ---------- 4. shape test
s = content_slide("Signatures can see shape",
                  "Same returns, different order: identical volatility, very different path. Real shapes rarely predict surprises.", "")
w0 = px[(px.date >= "2023-09-01") & (px.date < "2023-10-01")].copy()
r = np.log(w0.close).diff().dropna().values
v = np.concatenate([np.sort(r[r < 0]), np.sort(r[r >= 0])[::-1]])
v = np.concatenate([r[r < 0], r[r >= 0]])
cum = lambda a: [0.0] + list((np.exp(np.cumsum(a)) - 1) * 100)
cats = [str(i) if i % 5 == 0 else " " * (i % 5) for i in range(len(r) + 1)]
ch = line_chart(s, 0.667, 2.25, 7.9, 4.0, cats, [("Actual order (BTC, Sep 2023)", cum(r)), ("Same returns, reordered into a V", cum(v))],
                [INK, RUST], [2.0, 2.25], val_fmt='+0"%";-0"%";0"%"', vmin=-12, vmax=6, major=3)
set_lbl_skip(ch, 1)
text(s, 0.667, 1.98, 7.9, 0.3, "Cumulative return over 30 days (x-axis: day)", size=13, bold=True)
text(s, 0.667, 6.3, 7.9, 0.3, "Both paths share the same daily returns, so volatility, skew, kurtosis and net move are identical.", size=11, color=GRAY)
stat(s, 9.0, 2.05, 3.67, "AUC ≈ 1.0", "Signature detectors spot the reordered paths. Signature-free: 0.60–0.89.", big_size=30, h_big=0.55, label_size=12.5)
stat(s, 9.0, 3.5, 3.67, "+0.8%", "Forecast gain from adding the score to bias-corrected HAR (1 day). None at 7 days or on EUR/USD.", color=RUST, big_size=30, h_big=0.55, label_size=12.5)
callout(s, 9.0, 5.15, 3.67, 1.5, "The method works. Real market shapes just rarely predict volatility surprises.", size=13.5)
notes(s, """
So is the method broken? No. This slide shows why. The black line is a real month of Bitcoin. The rust line uses exactly
the same daily returns, just reordered into a V: all the down days first, then the up days. Volatility, skew and the
final return are identical; only the order differs. Standard statistics cannot tell these apart. Signature detectors
catch these reordered paths almost perfectly, with AUC near 1.0, while the signature-free detectors score 0.6 to 0.9.
So signatures really do see path shape. The problem is that, in real markets, the shape of the recent path rarely
predicts a volatility surprise. Consistent with that, when I added the anomaly score to the volatility forecast,
it improved on a bias-corrected HAR by only 0.8 percent at one day, and not at all at seven days or on EUR/USD.
""", f"""
Chart built for this slide from Aayush/reports/btc_daily_ohlcv.csv: September 2023 daily log returns, reordered negatives-first.
Shape test in the study: re-ordering a window's returns into a V shape; detected with AUC 0.999-1.0 by the selected BTC signature
detectors vs 0.60-0.89 signature-free; EUR/USD signature detectors 0.86-0.95.
Forecast use: residual correction of HAR-RV-L, +9.0% vs HAR-RV-L but +0.8% (DM p = 0.002) vs calibrated HAR; calibrated HAR alone is +8.2%.
At 7 days +0.5% (p = 0.35). EUR/USD: +2.5% (1d) and +1.4% (5d) vs HAR, tied with bias-corrected HAR (p = 0.99, 0.55).
Sources: {SRC_WRITEUP} sections 6.3-6.4; {SRC_FX}.""")

# ====================================================================
#                     PART 2 - VOLATILITY FORECASTING
# ====================================================================
s = divider("Part 2", "Volatility forecasting",
            "Do signatures of the recent path forecast realized volatility better than HAR?",
            "Setup   ·   Bitcoin   ·   FX   ·   Takeaways", "")
notes(s, """
The second part asks a more direct question. Forget anomalies: can signatures of the recent path simply forecast
volatility better than HAR? I tested this on Bitcoin at five horizons and on four currency pairs.
""", "Section divider.")

# ---------- 5. setup
s = content_slide("Setup: beat HAR on the same days",
                  "Three ways to forecast the same target. Only the inputs change.", "")
lanes = [("HAR benchmark", GRAY, ["Past volatility\nday, week, month", "Linear\nregression", "Forecast"]),
         ("Signature model", TEAL, ["Recent path\nprice, volume, range", "Signature\n~400 features", "Ridge\nregression", "Forecast"]),
         ("Controls", RUST, ["Same recent path,\nno signature", "Raw lags (same size)\nor hand-built stats", "Ridge\nregression", "Forecast"])]
ly, lh, lg = 2.05, 0.78, 0.18
for i, (nm, col, stp) in enumerate(lanes):
    y = ly + i * (lh + lg)
    chip(s, 0.667, y + 0.18, 1.95, 0.42, nm, fill=col, size=12.5)
    n = len(stp); total = 9.8; gx = 0.3; bw_ = (total - gx * 3) / 4
    for j, t_ in enumerate(stp):
        jj = j if n == 4 else (j if j < 2 else 3)
        x = 2.87 + jj * (bw_ + gx)
        last = j == n - 1
        if n == 3 and j == 1:
            bwx = bw_ * 2 + gx
        else:
            bwx = bw_
        box(s, x, y, bwx, lh, fill=(col if last else WHITE), line=(None if last else RULE), radius=0.1)
        text(s, x + 0.08, y, bwx - 0.16, lh, t_.split("\n"), size=12.5, color=(WHITE if last else INK), bold=last,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if not last: arrow(s, x + bwx + 0.06, y + lh / 2 - 0.12, 0.17, 0.24, fill=col)
rules = [("LuGlobe", "Data", ["Bitcoin: 5 min, 1 hour, 1, 7, 30 days", "FX: EUR, GBP, JPY, AUD vs USD; 1 and 5 days"]),
         ("LuLayers", "Test", ["3 walk-forward periods, 2018–2026", "Training never overlaps test days"]),
         ("LuRuler", "Metrics", ["% lower error (RMSE) than HAR", "Significance test; must hold in every period"])]
for k, (ic, hd, bd) in enumerate(rules):
    x = 0.667 + k * 4.08
    icon(s, ic, x, 5.12, 0.58)
    text(s, x + 0.75, 5.05, 3.2, 0.32, hd, size=15, bold=True)
    text(s, x + 0.75, 5.4, 3.2, 1.2, bd, size=12.5, color=GRAY, spacing=3)
notes(s, """
The setup is a fair race. The target is realized volatility over the next period. HAR, the industry benchmark, forecasts
it from past volatility over the last day, week and month. The signature model takes the recent path, with price,
volume and range, computes its signature, roughly 400 features, and fits a ridge regression.
The important part is the controls. They see the same recent path but without the signature: either the raw lagged
values, with exactly the same number of features, or hand-built statistics. If the signature model beats HAR but the
controls do just as well, the gain is about the data, not the signature.
I ran this on Bitcoin from five minutes to thirty days and on four major currency pairs at one and five days. Everything
is tested out of sample over three periods from 2018 to 2026, and I report the percentage reduction in forecast error
versus HAR, with a significance test.
""", f"""
Signature spec fixed in advance: depth 3, lead-lag plus time, full path (price, activity, signed flow or high-low range), 399 features.
HAR-RV-L includes a leverage term; calibrated HAR (bias removed) and HAR on hourly realized variance were also run.
Nonlinear learners (XGBoost, MLP, LSTM) were tuned equally; see backup.
CV: 3 expanding walk-forward folds, purged so no training label window reaches the test period. Diebold-Mariano tests on pooled errors.
Daily folds: Dec 2017-Nov 2020, Nov 2020-Oct 2023, Oct 2023-Sep 2026. Intraday: 77 days of Binance data, Jul-Sep 2026.
FX: Dukascopy hourly bid/ask, Jan 2012-Oct 2026, ~3,300 forecast days per pair.
Sources: {SRC_WRITEUP} section 5.2; {SRC_FX} (Method).""")

# ---------- 6. bitcoin result
s = content_slide("Bitcoin: signatures beat HAR at daily horizons",
                  "Ridge on signatures, % lower forecast error than HAR. Intraday, HAR holds its own.", "")
ch = bar_chart(s, 0.667, 2.0, 7.9, 4.3, ["5 min", "1 hour", "1 day", "7 days", "30 days"],
               [("Ridge on signature vs HAR", (5.5, None, 8.4, 12.6, 12.7))], [TEAL], legend=False,
               vmin=0, vmax=15, major=5, gap=55, cat_size=12.5, label_size=11)
pp = ch.plots[0].series[0].points[0]; pp.format.fill.solid(); pp.format.fill.fore_color.rgb = C("C3CCC6")
text(s, 0.667, 6.35, 7.9, 0.3, "Grey = not significant (p = 0.20). 1 hour: no signature model beat HAR, which tied for best.", size=11, color=GRAY)
stat(s, 9.0, 2.05, 3.67, "+8–13%", "lower error than HAR at 1, 7 and 30 days, in all three test periods", big_size=32, h_big=0.58, label_size=12.5)
stat(s, 9.0, 3.6, 3.67, "HAR wins", "at 1 hour; at 5 minutes the gain is not significant", color=RUST, big_size=32, h_big=0.58, label_size=12.5)
callout(s, 9.0, 5.15, 3.67, 1.5, "The longer the horizon, the more the recent path helps.", size=13.5)
notes(s, """
On Bitcoin, the signature model beats HAR at daily horizons: about 8 percent lower error at one day, and about 13
percent at seven and thirty days. These gains are statistically significant and they hold in all three test periods,
which cover very different markets: the 2018 bear market and COVID, the 2021 boom and the 2022 crashes, and the calmer
recent period.
Intraday it is different. At five minutes the gain is small and not significant, and at one hour HAR is tied for the
best model. So the recent path adds the most when we forecast further ahead.
""", f"""
Fold-mean RMSE improvement vs HAR-RV-L with pooled Diebold-Mariano p: 5 min +5.5% (p = 0.20); 1 day +8.4% (8e-4); 7 days +12.6% (2e-6); 30 days +12.7% (0.025).
1 hour: HAR-RV-L and Ridge on multiscale stats tie for first (+0.9%, p = 0.79); every other model is 16-38% worse.
5 min: Ridge on multiscale stats is nominally best (+12.8%, p = 0.004).
30 days has only ~140 independent targets, so treat it as suggestive.
Ridge on signatures beats the mean forecast in every fold at every horizon. Tuned LSTM and MLP tie Ridge at 1 and 7 days (see backup).
Sources: {SRC_WRITEUP} section 5.3.""")

# ---------- 7. is it the signature
s = content_slide("Is it really the signature?",
                  "Same Ridge model, same days. Above zero means the signature version has lower error.", "")
bar_chart(s, 0.667, 2.0, 7.9, 4.65, ["1 day", "7 days", "30 days"],
          [("Signature vs hand-built stats", (8.8, 16.7, 21.8)), ("Signature vs raw lags (same size)", (-2.8, 4.9, 0.5))],
          [TEAL, RUST], vmin=-5, vmax=25, major=5, gap=70, overlap=-5, cat_size=12.5, label_size=11)
stat(s, 9.0, 2.05, 3.67, "+9–22%", "better than hand-built volatility statistics", big_size=32, h_big=0.58, label_size=12.5)
stat(s, 9.0, 3.3, 3.67, "Tie", "with raw lags of the same size: no significant difference", color=RUST, big_size=32, h_big=0.58, label_size=12.5)
stat(s, 9.0, 4.55, 3.67, "~20%", "HAR's overshoot of volatility. Fixing it closes the 1-day gap.", color=GRAY, big_size=32, h_big=0.58, label_size=12.5)
notes(s, """
So is the gain really coming from the signature? Same ridge model, same days, only the inputs change. Against
hand-built statistics like realized variance and range at several lookbacks, the signature wins clearly, by 9 to 22
percent. But against the raw lagged path with the same number of features, it is a tie: none of those differences is
significant. So the real gain comes from giving the model the detailed recent path. The signature is a good way to
summarise it, but not the only way.
One more piece: HAR systematically overshoots volatility by around 20 percent. If you simply remove that bias, HAR
catches up with the signature model at one day. The signature model's edge is clearest at seven and thirty days.
""", f"""
Pooled RMSE, same Ridge, same folds; DM p-values. vs multiscale stats: +8.8% (1d, p ~ 0), +16.7% (7d, 4e-8), +21.8% (30d, 5e-4).
vs matched lag bank (399 raw, squared, cross-channel and lagged increments): -2.8% (p = 0.22), +4.9% (0.11), +0.5% (0.72).
Only at 5 min do signatures beat the lag bank significantly (+14.4%, p = 0.025), where they do not beat HAR.
Bias ratio (mean forecast / mean realized): HAR-RV-L 1.19-1.24, GARCH 1.25-1.41, Ridge on signatures 0.93-0.98.
On post-2017 rows calibrated HAR is the best 1-day model (RMSE 0.01425 vs 0.01450, p = 0.36); at 7 days the signature leads it by 3.9% (p = 0.07).
Sources: {SRC_WRITEUP} sections 5.3, 5.4 and 5.6.""")

# ---------- 8. FX (reuse four-pair slide)
_before = len(new_slides)
exec(BLOCKS["V9"])
fx = new_slides[-1]
notes(fx, """
Finally, FX. I ran the same model on EUR/USD, GBP/USD, USD/JPY and AUD/USD. On the left, the signature model against
HAR for each pair: everything is within a couple of percent of zero, and no pair reliably beats HAR, especially once
HAR's bias is removed.
The chart on the right explains why. It asks a simpler question: does hourly data help even HAR itself? On Bitcoin,
yes, by 5 to 7 percent. On all four currency pairs, essentially no. At one- and five-day horizons, the hourly path in FX
contains little that the daily volatility history doesn't already have, so no path-based model, signature or not,
has much to work with.
""", fx.notes_slide.notes_text_frame.text)

# ---------- 8b. cross-asset interactions
SRC_MARK = "Mark/plots/pair_eth_vol_skill_comparison_1d_7d_2017_2026.png and pair_eth_drawdown_skill_comparison_1d_7d_2017_2026.png; Mark/ported_pipeline/run_pair_eth_2017_2026.py"
s = content_slide("Does adding other assets help?",
                  "Interaction terms: give the model a second asset's path alongside the asset's own path.", "")
text(s, 0.667, 2.0, 5.6, 0.3, "FX, 5-day forecasts: % lower RMSE than HAR", size=13, bold=True, color=INK)
bar_chart(s, 0.667, 2.3, 5.6, 3.45, ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD"],
          [("Own pair", (-0.6, -1.3, -1.2, -3.1)), ("+ dollar factor", (-4.1, -2.8, -4.4, -4.8)), ("+ other three pairs", (-8.1, -6.2, -7.8, -8.5))],
          [TEAL, SLATE, RUST], vmin=-10, vmax=0, major=2, gap=60, overlap=-5, label_size=9, cat_size=12)
text(s, 0.667, 5.78, 5.6, 0.3, "Adding one pair at a time: worse in 18 of 24 cases.", size=11, color=GRAY)
text(s, 6.6, 2.0, 6.07, 0.3, "Bitcoin + Ethereum, BTC volatility: % lower RMSE", size=13, bold=True, color=INK)
bar_chart(s, 6.6, 2.3, 6.07, 3.45, ["Cross terms vs\nseparate signatures", "BTC + ETH vs\nBTC only", "HAR + ETH vs\nHAR"],
          [("1 day", (0.6, 0.1, -0.8)), ("7 days", (1.2, -0.5, -4.7))],
          [TEAL, SLATE], vmin=-6, vmax=2, major=2, gap=70, overlap=-5, label_size=10, cat_size=11)
text(s, 6.6, 5.78, 6.07, 0.3, "BTC–ETH study by Mark. Drawdown targets: all within ±1.5%.", size=11, color=GRAY)
callout(s, 0.667, 6.15, 12.0, 0.55,
        [("Mostly no. ", {"bold": True}),
         ("Other assets add noise in FX and about 1% in crypto. An asset's own path carries most of the information.", {"bold": False})], size=13)
notes(s, """
A natural follow-up: if one asset's path helps, does adding related assets help more? These are interaction terms:
the signature of a joint path picks up how two assets move together, for example one leading the other.
On the left, my FX test. Each bar is the signature model against HAR at five days. Teal uses only the pair's own path.
Adding a dollar factor makes every pair worse, and adding the other three pairs' paths makes them worse again, by 6 to
8 percent. Adding pairs one at a time was worse in 18 of 24 cases. More channels mean hundreds of extra signature
features on only about 3,300 training days, so the model fits noise.
On the right, Mark ran the same pipeline on Bitcoin and Ethereum, forecasting Bitcoin's volatility. The cross terms
add about 1 percent over two separate signatures, small but significant. Adding Ethereum on top of Bitcoin's own
signature makes no real difference, and adding Ethereum's volatility to HAR actually hurts, by almost 5 percent at
seven days. The one strong number: a joint signature beats raw lags of both coins by 11 to 14 percent, so when you do
combine assets, the signature is a much better summary than raw lags.
So the answer is mostly no: the asset's own recent path carries most of the forecasting information.
""", f"""
Left (FX, own analysis): signature model, % RMSE improvement over daily HAR-RV-L at 5 days, own pair vs adding a dollar factor or the other three pairs' hourly prices. 1-day: own -1.0 to +1.8, + dollar -2.9 to +0.5, + three pairs -4.2 to -1.7. Adding all three pairs is significantly worse than own pair on 5 of 8 pair-horizons; adding a single pair was worse in 18 of 24 combinations, significantly in 13.
Right (Mark Lee, BTCUSDT + ETHUSDT, Binance 1-minute data aggregated hourly, Aug 2017-Oct 2026, target = BTC realized volatility, Ridge, walk-forward). Values read from Mark's plots (fold-mean % RMSE better, 90% CI, DM p < 0.05 = significant):
- Pair (joint) signature vs separate BTC and ETH signatures: +0.6% (1d, significant), +1.2% (7d, significant).
- Pair signature vs BTC-only intraday signature: ~+0.1% (1d) and ~-0.5% (7d), both not significant.
- HAR-X (HAR + ETH volatility) vs HAR-RV-L: -0.8% (1d, significant), -4.7% (7d, significant); vs calibrated HAR about -10% to -12%.
- Pair signature vs matched pair lag bank: +10.7% (1d) and +13.7% (7d), both significant.
- Levy-area-only model: about -21% to -26% vs signature models.
- BTC max-drawdown target: pair vs separate ~0 at both horizons; HAR-X vs HAR +1.2% (1d, significant), -1.5% (7d, significant); pair vs BTC only +0.8% (1d, significant), ~+0.5% (7d, n.s.); pair vs lag bank +5.0% / +4.0%.
The plots do not include a direct joint-signature vs HAR comparison.
Sources: {SRC_FX} (Finding 6); {SRC_MARK}.""")

# ---------- 9. takeaways
s = content_slide("Takeaways", "Signatures help when the recent path holds information HAR lacks.", "")
cards = [("LuShapes", "1 of 5", "Anomaly tests passed",
          "Signatures see path shape, but shape barely predicts volatility surprises beyond HAR.", RUST),
         ("LuCircleCheck", "+8–13%", "Bitcoin volatility",
          "Beats HAR at 1–30 days in every period. Raw lags of the path do about as well, so the path is the key.", TEAL),
         ("LuGlobe", "No gain", "FX volatility",
          "On four pairs the hourly path holds little extra, so nothing beats bias-corrected HAR.", RUST)]
for i, (ic, big, hd, bd, col) in enumerate(cards):
    x = 0.667 + i * 4.085; y = 2.05
    box(s, x, y, 3.83, 3.5, fill=WHITE, line=RULE)
    icon(s, ic, x + 0.3, y + 0.3, 0.62, fill=col)
    text(s, x + 0.3, y + 1.1, 3.3, 0.6, big, size=30, bold=True, color=col)
    text(s, x + 0.3, y + 1.75, 3.3, 0.36, hd, size=16, bold=True)
    text(s, x + 0.3, y + 2.2, 3.3, 1.25, bd, size=13, color=GRAY)
callout(s, 0.667, 5.85, 12.0, 0.8, [("Next: ", {"bold": True}),
        ("order-dependent targets like drawdown, longer FX horizons, and pooling currency pairs for more training data.", {"bold": False})], size=13.5)
notes(s, """
To wrap up my part. For anomaly detection: signatures genuinely see path shape, but that shape barely predicts
volatility surprises beyond HAR; only one of five tests passed. For Bitcoin volatility, a model fed the recent path
beats HAR by 8 to 13 percent at daily horizons, consistently over time, though raw lags of the path do about as well,
so the information in the path is what matters. For FX, the hourly path holds little extra information, so nothing
beats a bias-corrected HAR.
The natural next step is a target that depends on the order of returns, like drawdown, where signatures should have
the biggest advantage, plus longer FX horizons and pooling pairs to get more data.
""", f"""
Drawdown forecasting for Bitcoin alone is set up in the code but not yet run; Mark's BTC-ETH run includes a drawdown target. FX next steps from the FX report: 22-day horizon, pooled multi-pair model, scheduled-release calendar.
Sources: {SRC_WRITEUP} sections 6.5, 6.6 and 8; {SRC_FX} (Next).""")
MAIN_COUNT = len(new_slides)

# ====================================================================
#                              BACKUP
# ====================================================================
s = divider("Backup", "Backup slides", "Detail for questions on anomaly detection and volatility forecasting.", "", "")
notes(s, "Backup slides for Q&A.", "")
for key in ["A9", "V5", "V7", "V8", "V10", "V11"]:
    exec(BLOCKS[key])
    sl = new_slides[-1]
    if key == "V5": set_text(sl.shapes[0], "Bitcoin: every learner compared")
    chip(sl, 11.45, 0.25, 1.2, 0.32, "BACKUP", fill=LIGHTG, color=TEAL, size=10.5)
