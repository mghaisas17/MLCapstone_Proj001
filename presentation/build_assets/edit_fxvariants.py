# Retitle slides 7-15 and add an "FX variants" slide after slide 14, editing the user's deck in place.
import json, sys, copy
SRC_DECK, OUT_DECK, BLOCKS_PATH, ICONS_DIR = sys.argv[1:5]
BLOCKS = json.load(open(BLOCKS_PATH))
sys.argv = ["x", SRC_DECK, OUT_DECK, "/home/user/MLCapstone_Proj001", ICONS_DIR]
exec(BLOCKS["head"])

def notes(slide, talk, detail):
    slide.notes_slide.notes_text_frame.text = "TALK TRACK\n" + talk.strip() + "\n\nDETAIL AND SOURCES\n" + detail.strip()

def retitle(shape, t):
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = t
    for r in p.runs[1:]: r._r.getparent().remove(r._r)

S = list(prs.slides)
titles = {7: "Can signatures flag the days HAR gets wrong?",
          8: "Design: detectors with and without signatures",
          9: "Anomaly scores add little beyond HAR",
          11: "Design: HAR vs. signatures vs. controls",
          12: "Bitcoin: most of the edge over HAR is a bias fix",
          13: "Is it the signature, or just the recent path?",
          14: "FX: no pair beats HAR",
          15: "Do other assets add information?"}
for n, t in titles.items(): retitle(S[n - 1].shapes[0], t)
retitle(S[13].shapes[1], "Our FX experiment: four major pairs, hourly data 2012–2026, 1- and 5-day horizons.")

# ---------------- new slide: FX-specific variants (built from slide 14's frame)
src = S[13]
s = prs.slides.add_slide(src.slide_layout)
s.background.fill.solid(); s.background.fill.fore_color.rgb = C(BG)
for sh in list(src.shapes)[:5]:
    s.shapes._spTree.append(copy.deepcopy(sh._element))
retitle(s.shapes[0], "FX: four currency-specific ideas, none beat HAR")
retitle(s.shapes[1], "We tried things that matter in currency markets but not in Bitcoin. Each one made forecasts worse.")

cards = [
    ("LuTimer", "Trading-hours adjustment",
     "FX is much busier at the London and New York opens. We removed that daily rhythm from the hourly moves.",
     "EUR/USD: % lower error than HAR", ["Original", "Hours-adjusted"], [(1.7, -0.8), (0.0, -2.1)], (-6, 4, 2), '+0"%";-0"%";0"%"'),
    ("LuScale", "Bid-ask spread",
     "A wider spread than usual for that hour can signal stress. We added it to the path.",
     "EUR/USD: % lower error than HAR", ["Without", "With spread"], [(0.0, -2.1), (-1.2, -4.6)], (-6, 4, 2), '+0"%";-0"%";0"%"'),
    ("LuGlobe", "Other currencies",
     "Each pair also saw the other three pairs' hourly prices, to learn how currencies move together.",
     "4-pair average: % vs HAR", ["Own pair", "+ other 3 pairs"], [(0.0, -1.6), (-2.7, -7.7)], (-10, 2, 2), '+0"%";-0"%";0"%"'),
    ("LuArrowUpDown", "Will volatility rise?",
     "Instead of the level, we predicted whether volatility goes up or down versus the last period.",
     "4-pair average: AUC (higher = better)", ["HAR only", "+ signature"], [(0.79, 0.73), (0.70, 0.62)], (0.5, 0.9, 0.1), '0.00'),
]
fmts = {}
for i, (ic, head, body, cap, names, vals, (lo, hi, mj), vf) in enumerate(cards):
    x = 0.667 + i * 3.05; y = 1.95; w = 2.85
    box(s, x, y, w, 4.15, fill=WHITE, line=RULE)
    icon(s, ic, x + 0.2, y + 0.2, 0.5, fill=TEAL if i < 3 else SLATE)
    text(s, x + 0.82, y + 0.2, w - 0.95, 0.5, head, size=14, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.2, y + 0.82, w - 0.4, 0.95, body, size=11, color=GRAY)
    text(s, x + 0.2, y + 1.8, w - 0.4, 0.25, cap, size=10, bold=True, color=INK)
    ch = bar_chart(s, x + 0.05, y + 2.05, w - 0.1, 1.75, ["1 day", "5 days"],
                   [(names[0], vals[0]), (names[1], vals[1])], [GRAY if i == 3 else SLATE, RUST],
                   vmin=lo, vmax=hi, major=mj, gap=60, overlap=-5, label_size=9, size=9, cat_size=10, val_fmt=vf, fmt=(PCT if vf != '0.00' else '0.00'))
    text(s, x + 0.2, y + 3.78, w - 0.4, 0.3, "Worse at both horizons", size=11.5, bold=True, color=RUST)
callout(s, 0.667, 6.2, 12.0, 0.55,
        [("The simplest version worked best: ", {"bold": True}),
         ("each pair's own price, activity and range. More information added noise, not signal.", {"bold": False})], size=13)
notes(s, """
Because FX is a different market, I also tried four ideas that matter for currencies but not for Bitcoin.
First, FX trading has a strong daily rhythm: it is much busier at the London and New York opens than in the Asian
afternoon, so I removed that rhythm from the hourly moves. Second, I added the bid-ask spread, since a spread wider than
usual for that hour can be a sign of stress. Third, I gave each pair the hourly prices of the other three pairs, so the
model could learn how currencies move together; I'll come back to that on the next slide. And fourth, instead of
forecasting the level of volatility, I predicted whether it would go up or down.
Every one of these made forecasts worse, at both horizons. The simplest version, each pair's own price, activity and
range, worked best. In FX, the extra information mostly added noise.
""", f"""
1-2: EUR/USD, ridge on the hourly signature, % RMSE improvement over daily HAR-RV-L, settings fixed in advance. Original channels +1.7% (1d) / -0.8% (5d);
time-of-day-adjusted price and range without spread 0.0% / -2.1%; adjusted with abnormal-spread channel -1.2% / -4.6%; adjusted price only -8.4% / -20.7%.
Across the four pairs the picture is mixed (AUD/USD did better with the adjustment at 5 days), so there is no consistent gain.
3: averages of the four pairs' own-pair vs + other three pairs results (EUR/GBP/JPY/AUD): 1d own +1.8/-1.0/-0.1/-0.8, + three pairs -1.7/-2.1/-2.8/-4.2;
5d own -0.6/-1.3/-1.2/-3.1, + three pairs -8.1/-6.2/-7.8/-8.5.
4: direction target = volatility over the next 1 or 5 days above the last 1 or 5 days; logistic regression, AUC on ~2,490 test days per pair.
1d HAR features 0.793/0.787/0.778/0.801 vs + signature 0.714/0.660/0.680/0.749; 5d 0.745/0.741/0.724/0.718 vs 0.680/0.612/0.600/0.598.
Sources: {SRC_FX} (Findings 3, 4 and 6).""")

# move the new slide to position 15 and renumber the two slides after it
lst = prs.slides._sldIdLst; ids = list(lst)
lst.remove(ids[-1]); lst.insert(14, ids[-1])
S = list(prs.slides)
for n in (15, 16, 17):
    pg = S[n - 1].shapes[4]
    pg.text_frame.paragraphs[0].runs[0].text = str(n)

for sh in s.shapes:                       # no theme shadows on new shapes
    st = sh._element.find(qn("p:style"))
    if st is not None and not sh.name.startswith("Google Shape"): sh._element.remove(st)
prs.save(OUT_DECK); print("saved", len(prs.slides))
