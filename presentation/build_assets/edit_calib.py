# Edit slides 11, 12 and 16 of the user's deck in place: calibrated-HAR before/after, and learners tried.
import json, sys
SRC_DECK, OUT_DECK, BLOCKS_PATH, ICONS_DIR = sys.argv[1:5]
BLOCKS = json.load(open(BLOCKS_PATH))
sys.argv = ["x", SRC_DECK, OUT_DECK, "/home/user/MLCapstone_Proj001", ICONS_DIR]
exec(BLOCKS["head"])          # helpers; defines prs = Presentation(SRC_DECK)

def notes(slide, talk, detail):
    slide.notes_slide.notes_text_frame.text = "TALK TRACK\n" + talk.strip() + "\n\nDETAIL AND SOURCES\n" + detail.strip()

def by_id(slide, sid):
    return [x for x in slide.shapes if x.shape_id == sid][0]

def para_texts(shape, lines):
    ps = shape.text_frame.paragraphs
    for p, t in zip(ps, lines): p.runs[0].text = t

SRC_NB = "Mihika/volatility_experiments.ipynb sections 8-9 (branch claude/clever-carson-l95hmf)"

# ------------------------------------------------------------ slide 11: setup
s11 = prs.slides[10]
para_texts(by_id(s11, 247), ["Linear regression", "(also a bias-corrected version)"])
for sid in range(275, 287):            # move the Data / Test / Metrics row down
    sh = by_id(s11, sid); sh.top = sh.top + Inches(0.3)
callout(s11, 0.667, 4.88, 12.0, 0.4,
        [("Learner: ", {"bold": True}),
         ("in place of Ridge we also tried XGBoost, an MLP and an LSTM. Ridge was best or tied at every daily horizon.",
          {"bold": False})], size=12)
old = s11.notes_slide.notes_text_frame.text
talk_old, _, detail_old = old.partition("\n\nDETAIL AND SOURCES\n")
talk_old = talk_old.replace("TALK TRACK\n", "")
notes(s11, talk_old.strip() + """
Two things to add. First, HAR is also run in a bias-corrected version, because HAR tends to overshoot volatility; that
turns out to matter a lot on the next slide. Second, Ridge was not the only learner. In its place we also tried
XGBoost, a neural network and an LSTM, all tuned equally. Ridge was the best or tied for best at every daily horizon,
and it is the simplest, so we kept it as the main model.
""", detail_old.strip() + f"""
Learners (main run, fold-mean % vs HAR after equal tuning): 1 day Ridge sig +8.4, LSTM +9.1, MLP +7.7, XGBoost +7.2 (top models statistically tied, p >= 0.07);
7 days Ridge sig +12.6, LSTM +11.4, MLP +7.6, XGBoost +6.0 (Ridge, LSTM tied, p >= 0.39); 30 days Ridge sig +12.7, LSTM +3.7, MLP +1.6, XGBoost +2.8 (only Ridge models beat HAR significantly).
Post-2017 rows: Ridge on signatures is first among learners at 1, 7 and 30 days (LSTM +1.7/+9.8/+13.3, XGBoost +4.6/+6.8/+0.3, MLP -5.2/-0.6/-2.3 vs HAR).
Calibrated HAR = HAR-RV-L rescaled by its average training error. Sources: {SRC_WRITEUP} section 5.3; {SRC_NB}.""")

# ------------------------------------------------------------ slide 12: bitcoin before / after
s12 = prs.slides[11]
set_text(by_id(s12, 292), "Bitcoin: before and after fixing HAR's bias")
for sid in range(296, 304):
    sh = by_id(s12, sid); sh._element.getparent().remove(sh._element)
text(s12, 0.667, 1.55, 7.9, 0.3, "Signature model (Ridge): % lower error than HAR", size=13, bold=True, color=INK)
bar_chart(s12, 0.667, 1.9, 7.9, 4.3, ["1 day", "7 days"],
          [("Before: vs HAR", (6.6, 10.5)), ("After: vs calibrated HAR", (-1.8, 3.9))],
          [TEAL, RUST], vmin=-4, vmax=12, major=2, gap=90, overlap=-5, cat_size=13, label_size=12)
text(s12, 0.667, 6.3, 7.9, 0.5,
     "Calibrated HAR = HAR rescaled to remove its average overshoot. After calibration neither gap is significant (p = 0.36 and 0.07). "
     "Intraday (5 min, 1 hour): no significant gain even before calibration.", size=10.5, color=GRAY)
stat(s12, 9.0, 1.75, 3.67, "+7–11%", "Before: lower error than plain HAR at 1 and 7 days (significant)", big_size=32, h_big=0.58, label_size=12.5)
stat(s12, 9.0, 3.15, 3.67, "Tie to +4%", "After: vs calibrated HAR at 1 and 7 days, not significant", color=RUST, big_size=32, h_big=0.58, label_size=12.5)
callout(s12, 9.0, 4.65, 3.67, 1.55, "HAR overshoots volatility by ~20%. Most of the signature's edge was fixing that bias.", size=13.5)
notes(s12, """
Here is Bitcoin, and I want to show it before and after one correction. In teal, the signature model against plain
HAR: about 7 percent lower error at one day and 11 percent at seven days, and both are significant. That looks like a
clear win.
But HAR systematically overshoots volatility, by around 20 percent. If we simply rescale HAR to remove that bias, which
is the calibrated HAR, most of the gap disappears. In rust: at one day, calibrated HAR is actually slightly better than
the signature model, and at seven days the signature model is about 4 percent better, but neither difference is
significant.
So the honest reading is that most of the signature model's advantage over HAR was fixing HAR's bias. There may be a
small extra gain at the weekly horizon, but we can't claim it with confidence. Intraday, at five minutes and one hour,
there was no significant gain even before the correction.
""", f"""
Same post-2017 Bitcoin rows (1d, 7d with intraday paths), pooled out-of-sample RMSE, Diebold-Mariano p:
1 day: HAR-RV-L 0.01552, calibrated HAR 0.01425, Ridge on signatures 0.01450. Ridge vs HAR +6.6% (p = 0.001); vs calibrated HAR -1.8% (p = 0.36); calibrated HAR vs HAR +8.2% (p ~ 0). Calibrated HAR is the best 1-day model.
7 days: HAR-RV-L 0.03311, calibrated HAR 0.03084, Ridge on signatures 0.02962. Ridge vs HAR +10.5% (p = 1e-4); vs calibrated HAR +3.9% (p = 0.07); calibrated HAR vs HAR +6.9% (p ~ 0).
30 days: calibrated HAR was not run; Ridge vs HAR +11.7% pooled (p = 0.007), on ~140 independent targets.
Full-sample main run (fold-mean vs HAR, 2018-2026): +8.4% (1d), +12.6% (7d), +12.7% (30d); 5 min +5.5% (p = 0.20); 1 hour HAR tied for best.
Bias ratio (mean forecast / mean realized): HAR-RV-L 1.19-1.24, Ridge on signatures 0.93-0.98.
Sources: {SRC_NB}; {SRC_WRITEUP} sections 5.3, 5.4 and 5.6.""")

# ------------------------------------------------------------ slide 16: takeaways card
s16 = prs.slides[15]
set_text(by_id(s16, 374), "Tie to +4%")
set_text(by_id(s16, 376), "Beats plain HAR by 7–11%, but most of that is HAR's bias. Against calibrated HAR: tie at 1 day, +4% at 7 days.")
old = s16.notes_slide.notes_text_frame.text
talk_old, _, detail_old = old.partition("\n\nDETAIL AND SOURCES\n")
talk_new = """
To wrap up my part. For anomaly detection: signatures genuinely see path shape, but that shape barely predicts
volatility surprises beyond HAR; only one of five tests passed. For Bitcoin volatility, the signature model beats plain
HAR by 7 to 11 percent, but most of that comes from HAR's upward bias: against a bias-corrected HAR it ties at one day
and is about 4 percent better at seven days, not significantly. For FX, the hourly path holds little extra information,
so nothing beats a bias-corrected HAR.
The natural next step is a target that depends on the order of returns, like drawdown, where signatures should have
the biggest advantage, plus longer FX horizons and pooling pairs to get more data.
"""
notes(s16, talk_new, detail_old.strip() + f"\nBitcoin before/after calibration: see slide 12 notes; {SRC_NB}.")

for sl in (s11, s12, s16):          # drop theme shadows from shapes added here (Google theme adds them)
    for sh in sl.shapes:
        st = sh._element.find(qn("p:style"))
        if st is not None and not sh.name.startswith("Google Shape"):
            sh._element.remove(st)
prs.save(OUT_DECK)
print("saved")
