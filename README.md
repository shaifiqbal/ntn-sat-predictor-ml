# NTN Satellite Predictor (ML)

A machine-learning model that predicts how long a satellite will stay usable over a ground station — and an honest experiment in whether using that prediction for scheduling actually reduces hand-offs.

This is Week 4 of a 12-week series, and the point where the "AI" in *AI + Satellite* becomes real code. It builds directly on [ntn-multi-sat-scheduler](https://github.com/shaifiqbal/ntn-multi-sat-scheduler) (Week 3), which chose satellites with a simple rule.

## Run it in 2 minutes

```
pip install -r requirements.txt
python -m satpredict.main_ml
```

This fetches live Starlink TLEs, trains the model on real pass geometry over Aberdeen, reports its accuracy, compares three scheduling strategies, and saves `ml_scheduler_comparison.png`.

```
python -m pytest
```

Runs the full test suite (7 tests, all passing).
## Results from a real 12-hour run over Aberdeen

Trained live on real Starlink data over Aberdeen, the model predicted remaining
visibility to within ~14 seconds — about 84% better than a naive baseline.
Comparing the three scheduling strategies on that same real data:

| Strategy | Hand-off events |
|---|---|
| Greedy (best margin now) | 78 |
| ML plain (longest remaining) | 81 |
| ML + hysteresis (sticky) | 72 |

The plain ML policy made *more* hand-offs than greedy; adding hysteresis brought
it below greedy. See the reasoning below.
## The honest one-paragraph summary

I built an ML model that accurately predicts satellite visibility duration — and then tested whether using it for scheduling helps. **The prediction works** (it predicts remaining visibility time to within about 5–6 seconds, ~95% better than a naive baseline). **The naive policy built on it does not reduce hand-offs** — in fact "always pick the satellite that will stay visible longest" causes *more* hand-offs than the greedy Week 3 approach, because it keeps jumping to freshly-risen satellites. **Adding hysteresis fixes it**: making the scheduler "sticky" (don't switch unless a rival is clearly better for longer) brings hand-offs below the greedy baseline. The wrong turn and the recovery are both real, both tested, and both explained below.

## What the model does

For each satellite visible at a given moment, the model predicts its **remaining visibility time** — how many more seconds until it drops below the horizon — from features known at decision time:

| Feature | Meaning |
|---|---|
| `elevation_deg` | how high the satellite is now |
| `margin_db` | its current link margin |
| `elevation_rate` | is it rising (+) or setting (−)? |
| `slant_range_km` | current distance |
| `abs_doppler_hz` | current Doppler shift magnitude |

It's a Random Forest regressor — a sensible, well-understood choice for a small tabular problem, and one that reports which features it relied on. Unsurprisingly and reassuringly, **`elevation_rate` is by far the most important feature** (~0.69 importance): whether a satellite is rising or setting is the strongest signal of how long it will stay up. That physical plausibility is a good sign the model learned something real rather than noise.

## The three strategies compared

On the same real pass data, over a 12-hour window:

- **Greedy (Week 3):** pick the satellite with the best link margin right now.
- **ML plain:** pick the satellite predicted to stay visible longest.
- **ML + hysteresis:** same as ML plain, but keep the current satellite unless a rival clearly beats it — reducing needless switching.

The bar chart the tool produces shows the hand-off count for each. The plain ML policy is worse than greedy; ML + hysteresis is better than both. The exact numbers depend on the satellites in view during your run, but the ordering is the finding.

## Why the naive policy failed (and why that's worth publishing)

My starting hypothesis was that "pick whoever stays longest" would obviously reduce hand-offs. It doesn't — because a satellite that has *just risen* has the longest remaining visibility, so the naive policy keeps abandoning a perfectly good current satellite to jump to a fresh one. That *creates* hand-offs. The greedy best-margin policy happens to be stickier by accident. The fix is to make stickiness explicit, via hysteresis. A negative result you can explain is worth more than a positive result you can't.

## What is real and what is estimated

| Quantity | Source |
|---|---|
| Every satellite's orbit, visibility, elevation, range, Doppler | **Real** — live TLEs from Celestrak, SGP4 propagation |
| Remaining-visibility labels used to train the model | **Real** — computed from the real propagated passes |
| Transmit power (EIRP), G/T, frequency used for margin | **Estimated/published** — indicative public figures, not operator data |

Real orbital geometry and real ML training data; estimated RF parameters — the same honesty standard as Weeks 1–3.

## A note on the test data

The automated tests train on a **dense synthetic test constellation** (`tests/sample_dense_tle.py`): real orbital mechanics arranged into tightly-phased planes so that several satellites are genuinely visible at once, which is what a scheduler comparison needs. These are synthetic arrangements for exercising the logic deterministically — the live tool (`main_ml.py`) always uses real Celestrak data. Two tests deliberately lock in the honest result: one asserts the plain ML policy does *not* beat greedy, the other asserts hysteresis *does*.

## Project structure

```
ntn-sat-predictor-ml/
├── satpredict/
│   ├── tle_fetch.py         # live TLEs from Celestrak
│   ├── multi_visibility.py  # who is visible when (from Week 3)
│   ├── grouping.py          # split visibility into separate passes
│   ├── features.py          # build ML features + labels from passes
│   ├── model.py             # train/evaluate the Random Forest
│   ├── ml_scheduler.py      # prediction-driven scheduler (+ hysteresis)
│   ├── greedy_scheduler.py  # Week 3 baseline, for comparison
│   ├── link_margin.py       # link budget maths (from Weeks 1–3)
│   └── main_ml.py           # ties it together, produces the chart
├── tests/
│   ├── sample_dense_tle.py  # dense test constellation (see note above)
│   └── test_ml_predictor.py
├── requirements.txt
├── LICENSE
└── README.md
```

## Part of a wider series

Week 4 of a 12-week public engineering portfolio combining AI, 5G/6G and satellite communications. [Week 1: link budget](https://github.com/shaifiqbal/ntn-link-budget) · [Week 2: pass predictor](https://github.com/shaifiqbal/ntn-pass-predictor) · [Week 3: multi-sat scheduler](https://github.com/shaifiqbal/ntn-multi-sat-scheduler).
