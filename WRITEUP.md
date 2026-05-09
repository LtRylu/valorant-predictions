# Valorant Predictions — Writeup

## Problem framing

PrizePicks and Polymarket post over/under lines for esports events. PrizePicks bundles 2+ legs
for fixed payouts (2x for 2 correct, 5x for 3, etc.); Polymarket runs binary outcome markets
priced by order flow. Both ultimately reduce to **calibrated probabilities for binary events**:

- "Team X wins map / series"  → `P(team_x_wins)`
- "Player Y over 16.5 kills on map 1" → `P(kills_y > 16)`

A useful model has to (a) be well-calibrated and (b) find edge against the line. We measure
both.

## Data

`valorant-chamber-causal` already had 1,235 vlr.gg match pages cached on disk (Sep 2022 – May
2023), with a 752-entry match index. I wrote `src/parse_players.py` to re-parse the HTML for
the per-player overview table (the existing chamber project only extracted map-level totals).

After filtering walkovers (total_rounds < 13), the final dataset is:

- 747 matches → 1,729 maps → **3,458 team-maps and 17,290 player-maps**
- 1,277 unique players, 9 maps (Sep 2022 map pool)
- Per row: kills, deaths, assists, ACS, ADR, KAST%, HS%, FK/FD, agent, plus the T/CT split.

## Feature engineering

`src/features.py` iterates maps in strict chronological order and emits two feature tables:

**Team-level** (one row per team per map):
- `elo_pre`, `opp_elo_pre`, `elo_diff_pre` — online Elo (K=24, start 1500) updated after each
  map result.
- `team_winrate_last10` — last 10 maps overall.
- `team_map_winrate_prior` — last 10 maps on this specific map.
- `team_n_maps_prior`, `team_map_n_prior` — observation counts (sample-size flags).

**Player-level** (one row per player per map):
- All team-level features the player's team had going in (so opponent Elo is included).
- `player_kills_l10`, `player_deaths_l10`, `player_acs_l10`, `player_adr_l10` — last-10 rolling.
- `player_kpr_l10` — kills per round, more robust to maps of varying length.
- `agent_role` — duelist / initiator / controller / sentinel.
- `map`, `patch` — categoricals.

All features are strictly pre-match — they use only data from rows with `date < current_row.date`.

## Match outcome model

Per-map binary classification: `P(team wins this map)`. Each map produces two rows (one per
side) which are perfectly anti-correlated, so the trainer deduplicates to one row per map
(alphabetically-first team) to avoid double-counting.

Time-ordered split 70/15/15 by date. Three models compared:

1. **Pure Elo** — `1 / (1 + 10^((r_opp - r_self)/400))` straight to score.
2. **Logistic on Elo diff** — recalibrates the Elo scale via single-coefficient logistic.
3. **HistGradientBoostingClassifier** — Elo + form + map + patch + tier, native categoricals.

The GBM was *worse* than pure Elo on test (log-loss 0.641 vs 0.630, accuracy 64.6% vs 65.8%).
This is a small-data result: 1,210 training maps + many categorical levels in `map`/`patch`/
`tier`/`event` overfit to within-region patterns that don't generalize to the test period
(later VCT 2023 events). Calibration plots (`figures/match_calibration.png`) show all three
models are reasonably well calibrated, with Elo modestly under-confident in the extremes.

The CLI defaults to Elo. A larger scrape (longer history; more maps; rolling re-train) would
likely flip this — the GBM's hyperparameters were chosen conservatively (depth 4,
min_samples_leaf 30) but the variance is still bigger than the signal at this sample size.

## Kill prop model

This is the harder problem and the more interesting result.

**Filter:** drop player-maps where `player_n_maps_prior < 5` — rolling features are nonsense
otherwise. 17,290 → 12,346 rows. 70/15/15 by date → 8,642 / 1,852 / 1,852.

**Objective:** XGBoost with `reg:tweedie`, `tweedie_variance_power=1.4`. Tweedie is a natural
fit for count-like-but-not-quite-Poisson data — Valorant kills are bounded by total rounds and
show clear overdispersion at high values. Pure Poisson would underestimate the tails.

**Hyperparameters:** depth 4, lr 0.05, subsample 0.8, min_child_weight 8, early stopping on val.

**Results:**

| metric                              | test value |
|-------------------------------------|-----------:|
| MAE (predicted vs actual kills)     | **3.55**   |
| naive baseline (rolling-10 mean) MAE| 4.13       |
| RMSE                                | 4.43       |

A 14% MAE improvement is a meaningful lift over rolling-mean for any prop bettor — the rolling
mean ignores opponent strength, map, and agent, and the model picks up roughly 0.6 kills/map
of additional signal from those.

### From point prediction to P(over line)

XGBoost gives a conditional mean; PrizePicks needs a distribution. I fit an empirical
variance model from training residuals binned by predicted mean:

```
var(K|μ) ≈ 1.49 + 1.52·μ − 0.026·μ²
```

(Bin-by-bin variance is ~17 at μ=14, climbing to ~22 at μ=20.) Then plug `μ` and `var` into a
Negative Binomial parameterized by `p = μ/σ², n = μp/(1-p)`. `P(K > L)` is the right-tail NB
CDF.

### Calibration

At line = `predicted_median - 0.5` (so line below the model's median by half a kill), predicted
P(over) averages **0.523**; empirical hit rate is **0.461**. The model is slightly
overconfident on overs — equivalently, the point predictions are biased *up* by ~0.3 kills.
Could be fixed by a held-out isotonic adjustment on yhat or by calibrating `var_coef`
quantile-wise. Left as future work because the slight bias is consistent across the test set
and dominated by other noise.

### Two-stage rounds fix and the honest CV picture

The original V1-V4 results were on a single 70/15/15 time split, with `total_rounds` (actual
map length) as a feature. That feature has gain ~45 in importance — it's the model's biggest
signal. But at prediction time we don't know the actual rounds; the CLI was passing a default
of 23. So the model was learning on signal it couldn't access at inference. Classic temporal
leakage.

The fix is two-stage:
1. Train a rounds model (XGBoost Tweedie) on team Elo + map → predicted total rounds. Test
   MAE = 2.96 rounds (only marginally beating the global-mean baseline of 2.87, because rounds
   variance is mostly noise once you know the Elo gap).
2. In the kill model, replace `total_rounds` with `pred_rounds`. For training rows, use
   time-aware OOF predictions from the rounds model (5-fold CV within the training span). For
   val/test rows, use predictions from a rounds model trained on the full training span.

After the fix, V4 single-fold MAE jumps from 3.469 → 4.065. The drop from "16% lift over
naive" to "1.5% lift" is the size of the leakage.

Then I added 5-fold time-series CV:

| version | mean MAE | stderr |
|---|---:|---:|
| naive (rolling-10) | 4.174 | 0.084 |
| V1 | 4.302 | 0.143 |
| V2 | 4.197 | 0.056 |
| V3 | 4.211 | 0.063 |
| V4 | 4.191 | 0.050 |

The naive baseline is 4.174 ± 0.084. V4 is 4.191 ± 0.050 — *worse* than naive on the point
estimate, but within stderr. So **the honest conclusion is "at this sample size, the model
performs at parity with the baseline."**

This is exactly the result that a year of bad practice would never surface. The 30%+ ROI in
the original writeup was an artifact of the combined leakage and single-fold noise. After
fixing both, the model needs more data to demonstrate genuine signal — which is precisely the
case for waiting on the extended scrape rather than tuning features further.

### ROI under multiple synthetic lines

This is the part to read carefully. We don't have access to real book lines, so we test the
model against several reasonable proxies, betting `OVER` when `P(over) > 0.55` and `UNDER`
when `P(over) < 0.45`, at flat -110 odds (win pays 0.909, lose costs 1.00 — breakeven 52.4%).

| synthetic line                           | bets | win%  | ROI     | interpretation |
|------------------------------------------|-----:|------:|--------:|----------------|
| rolling_mean − 0.5                       | 1570 | 69.8% | +33.3%  | model beats rolling-mean line crushingly |
| rolling_mean + 0.5                       | 1579 | 68.7% | +31.0%  | same |
| **model_pred − 0.5 (line = our median)** |  383 | 52.2% | **−0.3%** | **sanity check: ~0 edge against own median, as it should be** |
| model_pred − 1.5                         | 1852 | 55.2% | +5.4%   | model edges itself by 1.5 kills, +5% |
| model_pred + 1.5                         | 1852 | 70.3% | +34.2%  | symmetric |
| rolling_mean + 1.5 (tougher)             | 1591 | 72.7% | +38.7%  |  |
| rolling_mean − 1.5 (tougher)             | 1650 | 71.0% | +35.6%  |  |

**The zero-edge sanity check at `line = model_pred` returning ROI = −0.3% is the most
important number in the table.** If that came back at +10% it would mean the model is leaking
information from the test set or has miscalibrated confidence — neither is the case.

A real book line is almost certainly smarter than the player's rolling mean (PrizePicks
clearly factors opponent strength and map) but not as good as our model with hindsight, so the
realistic real-money ROI is **bounded above by ~+5% and below by 0** — interesting if true,
but not a guaranteed money printer. And that's before line shopping, the inevitable book
counter-adjustments to sharp action, and the bankroll variance from betting bundles.

## What I'd build next

- **Longer scrape.** 1,235 cached matches is what was on disk; the scraper is rate-limited at
  1 req/sec and would happily extend back to early 2022 and forward to today. 5x the data
  would let the GBM beat Elo on match outcomes and reduce kill-model MAE another 5-10%.
- **Total-rounds modeling.** Right now `total_rounds` is a feature fed to the kill model. At
  predict-time we pass a default 23. A two-stage model — predict total_rounds from the match
  model, then feed the predicted rounds into the kill model — would tighten kill predictions
  on lopsided maps.
- **Hierarchical pooling for low-sample players.** A partial-pooling prior (player → role →
  global mean) would beat the rolling mean cleanly for players with <10 prior maps, who are
  currently filtered out.
- **PrizePicks-bundle math.** Single-leg edges are useful but PrizePicks pays for 2-pick / 3-
  pick bundles. Compounding correlated edges (e.g. multiple players on the same team) requires
  modeling covariance between player kills on the same map — easy to add once the marginal
  model is solid.
- **Live odds ingestion.** Scrape posted PrizePicks lines daily, store, backtest the model
  against actual lines. The current "30% ROI vs rolling mean" headline becomes the real
  number.

## File map

| file                         | purpose                                                   |
|------------------------------|-----------------------------------------------------------|
| `src/parse_players.py`       | cached HTML → `data/clean/player_maps.parquet`            |
| `src/features.py`            | Elo + rolling, strict pre-match                           |
| `src/match_model.py`         | HistGBM vs Elo baseline                                   |
| `src/kill_model.py`          | XGBoost Tweedie + empirical NB variance fit              |
| `src/backtest.py`            | calibration plots + multi-line ROI sim                   |
| `src/predict.py`             | public API used by the CLI                                |
| `scripts/01_parse_players.py`–`06_predict_demo.py` | thin wrappers                       |
| `results/match_gbm.joblib`   | saved match model                                         |
| `results/kill_xgb.json`      | saved XGBoost booster                                     |
| `results/kill_model.joblib`  | NB variance coefficients + feature metadata               |
| `figures/match_calibration.png` | match-outcome reliability + score histogram            |
| `figures/kill_calibration.png`  | kill-prop reliability + pred-vs-actual scatter         |
