# Talking script: anomaly detection and volatility forecasting
About 10 minutes. Slide numbers match the deck.

## Slide 6: Divider: Anomaly detection

My first part is anomaly detection. The usual way to judge an anomaly detector is to ask whether it flags crashes. But volatility clusters, so almost any score that tracks volatility will look good on that test. I asked a harder question: does a signature-based anomaly score tell us something a standard volatility model does not already know?

## Slide 7: Can signatures flag the days HAR gets wrong?

Here is the idea in one picture. The black line is Bitcoin's realized volatility over the next week, through 2022. The teal line is what HAR predicted. HAR is the standard volatility model: it forecasts tomorrow's volatility from the last day, week and month. Most of the time it tracks well. But on some days, the red dots, volatility comes in far above the forecast. We call the worst 20% of these misses "surprises". My question is: can a path-signature anomaly score rank those surprise days above normal days? I measure that with AUC: 0.5 means no better than a coin flip, 1.0 is perfect.

## Slide 8: Design: detectors with and without signatures

The pipeline has four steps. Take a recent window of bars, turn it into a path with return, volume, range and order-flow channels, compute its signature, which is a fixed-length summary of the path's shape, and feed that to an anomaly detector. I used four standard detectors. The key design choice: every detector is also run on signature-free inputs, raw lags and summary statistics of the same window. So if the signature version wins, it is because of the signature. I tested Bitcoin at one hour, one day and seven days, and EUR/USD at one and five days. To keep it honest, I tried about 250 setups, picked the best on the first two time folds, and judged it only once on the last, unseen fold. To pass, the signature detector has to beat the best signature-free detector there.

## Slide 9: Anomaly scores add little beyond HAR

Here is the main result. Each pair of bars is one market and horizon, measured on the unseen test fold. Teal is the best signature detector, rust is the best signature-free detector, and the black line is 0.5, which means no information beyond HAR. Everything sits close to that line: AUCs between about 0.48 and 0.58. Only one test passed: Bitcoin at one day, where the signature detector scored 0.58 against 0.54. Even that is borderline, because the confidence interval for the difference includes zero. At one hour and seven days on Bitcoin, and at both horizons on EUR/USD, the signature detector did not beat the simpler alternative. So the honest answer is: signature anomaly scores add very little beyond what HAR already knows.

## Slide 10: Divider: Volatility forecasting

The second part asks a more direct question. Forget anomalies: can signatures of the recent path simply forecast volatility better than HAR? I tested this on Bitcoin at five horizons and on four currency pairs.

## Slide 11: Design: HAR vs. signatures vs. controls

The setup is a fair race. The target is realized volatility over the next period. HAR, the industry benchmark, forecasts it from past volatility over the last day, week and month. The signature model takes the recent path, with price, volume and range, computes its signature, roughly 400 features, and fits a ridge regression. The important part is the controls. They see the same recent path but without the signature: either the raw lagged values, with exactly the same number of features, or hand-built statistics. If the signature model beats HAR but the controls do just as well, the gain is about the data, not the signature. I ran this on Bitcoin from five minutes to thirty days and on four major currency pairs at one and five days. Everything is tested out of sample over three periods from 2018 to 2026, and I report the percentage reduction in forecast error versus HAR, with a significance test. Two things to add. First, HAR is also run in a bias-corrected version, because HAR tends to overshoot volatility; that turns out to matter a lot on the next slide. Second, Ridge was not the only learner. In its place we also tried XGBoost, a neural network and an LSTM, all tuned equally. Ridge was the best or tied for best at every daily horizon, and it is the simplest, so we kept it as the main model.

## Slide 12: Bitcoin: most of the edge over HAR is a bias fix

Here is Bitcoin, and I want to show it before and after one correction. In teal, the signature model against plain HAR: about 7 percent lower error at one day and 11 percent at seven days, and both are significant. That looks like a clear win. But HAR systematically overshoots volatility, by around 20 percent. If we simply rescale HAR to remove that bias, which is the calibrated HAR, most of the gap disappears. In rust: at one day, calibrated HAR is actually slightly better than the signature model, and at seven days the signature model is about 4 percent better, but neither difference is significant. So the honest reading is that most of the signature model's advantage over HAR was fixing HAR's bias. There may be a small extra gain at the weekly horizon, but we can't claim it with confidence. Intraday, at five minutes and one hour, there was no significant gain even before the correction.

## Slide 13: Is it the signature, or just the recent path?

So is the gain really coming from the signature? Same ridge model, same days, only the inputs change. Against hand-built statistics like realized variance and range at several lookbacks, the signature wins clearly, by 9 to 22 percent. But against the raw lagged path with the same number of features, it is a tie: none of those differences is significant. So the real gain comes from giving the model the detailed recent path. The signature is a good way to summarise it, but not the only way. One more piece: HAR systematically overshoots volatility by around 20 percent. If you simply remove that bias, HAR catches up with the signature model at one day. The signature model's edge is clearest at seven and thirty days.

## Slide 14: FX: no pair beats HAR

Finally, FX. I ran the same model on EUR/USD, GBP/USD, USD/JPY and AUD/USD. On the left, the signature model against HAR for each pair: everything is within a couple of percent of zero, and no pair reliably beats HAR, especially once HAR's bias is removed. The chart on the right explains why. It asks a simpler question: does hourly data help even HAR itself? On Bitcoin, yes, by 5 to 7 percent. On all four currency pairs, essentially no. At one- and five-day horizons, the hourly path in FX contains little that the daily volatility history doesn't already have, so no path-based model, signature or not, has much to work with.

## Slide 15: FX: four currency-specific ideas, none beat HAR

Because FX is a different market, I also tried four ideas that matter for currencies but not for Bitcoin. First, FX trading has a strong daily rhythm: it is much busier at the London and New York opens than in the Asian afternoon, so I removed that rhythm from the hourly moves. Second, I added the bid-ask spread, since a spread wider than usual for that hour can be a sign of stress. Third, I gave each pair the hourly prices of the other three pairs, so the model could learn how currencies move together; I'll come back to that on the next slide. And fourth, instead of forecasting the level of volatility, I predicted whether it would go up or down. Every one of these made forecasts worse, at both horizons. The simplest version, each pair's own price, activity and range, worked best. In FX, the extra information mostly added noise.

## Slide 16: Do other assets add information?

A natural follow-up: if one asset's path helps, does adding related assets help more? These are interaction terms: the signature of a joint path picks up how two assets move together, for example one leading the other. On the left, my FX test. Each bar is the signature model against HAR at five days. Teal uses only the pair's own path. Adding a dollar factor makes every pair worse, and adding the other three pairs' paths makes them worse again, by 6 to 8 percent. Adding pairs one at a time was worse in 18 of 24 cases. More channels mean hundreds of extra signature features on only about 3,300 training days, so the model fits noise. On the right, Mark ran the same pipeline on Bitcoin and Ethereum, forecasting Bitcoin's volatility. The cross terms add about 1 percent over two separate signatures, small but significant. Adding Ethereum on top of Bitcoin's own signature makes no real difference, and adding Ethereum's volatility to HAR actually hurts, by almost 5 percent at seven days. The one strong number: a joint signature beats raw lags of both coins by 11 to 14 percent, so when you do combine assets, the signature is a much better summary than raw lags. So the answer is mostly no: the asset's own recent path carries most of the forecasting information.

## Slide 17: Takeaways

To wrap up my part. For anomaly detection: signatures genuinely see path shape, but that shape barely predicts volatility surprises beyond HAR; only one of five tests passed. For Bitcoin volatility, the signature model beats plain HAR by 7 to 11 percent, but most of that comes from HAR's upward bias: against a bias-corrected HAR it ties at one day and is about 4 percent better at seven days, not significantly. For FX, the hourly path holds little extra information, so nothing beats a bias-corrected HAR. The natural next step is a target that depends on the order of returns, like drawdown, where signatures should have the biggest advantage, plus longer FX horizons and pooling pairs to get more data.
