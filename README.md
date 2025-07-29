# Valorant Predictions

PrizePicks/Polymarket-style predictive models for pro Valorant: **match outcomes**
(per-map win probability) and **player kill props** (Negative-Binomial over/under).

Built on cached vlr.gg HTML from the sibling `valorant-chamber-causal` project. 747 matches /
~3,500 team-maps / 17,290 player-maps from Sep 2022 – May 2023.

## Quickstart

```bash
pip install -r requirements.txt

python scripts/01_parse_players.py   # parse cached HTML -> player_maps.parquet
python scripts/02_build_features.py  # Elo + rolling features (strict pre-match)
python scripts/03_train_match.py     # match outcome model + Elo baseline
python scripts/04_train_kills.py     # NB kill prop model
python scripts/05_backtest.py        # calibration plots + ROI under several lines

# Predict a match
python scripts/06_predict_demo.py match --teams "LOUD" "Sentinels" --map Haven

# Predict a player kill prop
python scripts/06_predict_demo.py kills \
    --player "aspas" --agent jett --team "LOUD" --opponent "Sentinels" \
    --map Haven --line 17.5
```

## Headline results

**Match outcome (test set, 260 maps):**
| model                         | log-loss | Brier  | accuracy |
|-------------------------------|---------:|-------:|---------:|
| pure Elo (baseline)           | 0.6303   | 0.2200 |   65.8%  |
| logistic on Elo diff          | 0.6356   | 0.2209 |   65.8%  |
| HistGBM (Elo + form + map)    | 0.6409   | 0.2246 |   64.6%  |

> The GBM doesn't beat pure Elo at this sample size (1,210 training maps). Elo already encodes
> most of the signal; the additional form/map features add variance without enough data to absorb
> them. The CLI defaults to the Elo baseline.

**Player kill props — 5-fold time-series CV (honest version, post two-stage fix):**

| version | mean MAE | stderr | min fold | max fold |
|---------|---------:|-------:|---------:|---------:|
| naive (player's last-10 mean) | **4.174** | 0.084 | 3.980 | 4.426 |
| V1 (Elo + rolling + map + role) | 4.302 | 0.143 | 4.005 | 4.815 |
| V2 (+ teammate, recency, fatigue, tenure, patch-age) | 4.197 | 0.056 | 4.045 | 4.329 |
| V3 (+ player×map, player×agent, player×team) | 4.211 | 0.063 | 4.058 | 4.391 |
| V4 (+ team-comp, opp-comp, comp-familiarity) | 4.191 | 0.050 | 4.035 | 4.302 |

**At this sample size (~12k player-maps) the model is not meaningfully beating the rolling-mean
baseline.** V4 mean MAE (4.191) is within stderr of naive (4.174). The earlier single-fold result
of 3.469 ("16% lift") was a combination of (a) `total_rounds` leakage — the kill model used
actual map length as a feature at train time but had to guess at predict time, and (b) one
favorable test fold. Both issues are fixed:
1. Two-stage: rounds are now predicted from team Elo + map first, with OOF predictions on the
   training fold, then fed into the kill model — no train/test leakage on rounds.
2. 5-fold time-series CV: gives a confidence interval that exposes the previous single-fold
   result as one favorable draw.

Residuals fit a Negative Binomial with per-player dispersion adjustment (shrunk toward 1.0 with
weight `n / (n + 8)`); converted to P(over line) with the NB CDF.

**ROI sanity (single fold, post two-stage; vs synthetic lines at -110):**
After fixing the rounds leakage, the ROI against a `rolling_mean − 0.5` synthetic line drops
from +33% to **+14.5%** — and CV shows the model itself is at parity with naive, so even that
number is likely an artifact of betting against a poorly-set line on one particular fold. The
real-world signal in this dataset at this scale is **at the edge of detectability**. The
extended scrape (5-10× more data) is the path to a model with genuine edge.

See `WRITEUP.md` for the long-form analysis and caveats.

## Features captured (per player-map)

| feature group       | signals                                                            |
|---------------------|--------------------------------------------------------------------|
| baseline rolling    | last-10 kills / deaths / ACS / ADR / kills-per-round               |
| **recency**         | EW-weighted (halflife=5) kills + ACS; last-3 kills; l3-vs-l10 delta |
| **fatigue / rust**  | `days_since_last_map`, `maps_in_last_7d`                           |
| **roster**          | `maps_with_team` (tenure), `switched_teams_recently`               |
| **patch adaptation**| `days_on_patch` (per player × patch)                               |
| **teammate quality**| mean rolling kills + ACS of the 4 *other* players on the team      |
| match context       | team Elo, opponent Elo, Elo diff, Elo-derived win prob              |
| game state          | `total_rounds`, map, patch, agent_role                              |

## Extending the dataset

The chamber project's HTML cache covers Sep 2022 – May 2023 (752 matches). Run
`scripts/extend_scrape.py` to extend back to 2021 and forward to today — at 1 req/sec it
takes a few hours but is resume-friendly (already-cached URLs are skipped). The script writes
a new index at `data/raw/match_index_extended.json` so the chamber index isn't touched; just
re-run `scripts/01_parse_players.py` and the feature/model pipeline afterwards.

## File layout

```
src/
  parse_players.py    # cached HTML -> player_maps.parquet
  features.py         # team Elo + per-player rolling features
  match_model.py      # HistGBM + Elo baseline
  kill_model.py       # XGBoost Tweedie + empirical NB variance fit
  backtest.py         # calibration plots + multi-line ROI sim
  predict.py          # public API for the CLI
scripts/01..06        # thin wrappers around src/
data/clean/           # parquets (gitignore the raw HTML; live in chamber/)
results/              # saved models + test-set predictions
figures/              # calibration + scatter plots
```

## Caveats

- Sample = ~3,500 team-maps. Tight. Per-player effects for low-volume players are noisy
  (mitigated by `MIN_PRIOR_MAPS=5`).
- Lines from real books (PrizePicks, Polymarket) are not in this data — ROI is against
  synthetic lines.
- `total_rounds` is included as a kill-model feature. At predict-time we pass an *expected*
  rounds count (default 23). For sharper predictions, predict total_rounds first from the
  match model and feed the result in.
- Forfeits and walkovers are filtered (`total_rounds < 13`).
- Mojibake in some team names from upstream HTML cache (e.g. "LEVIAT�N"). Not normalized here;
  affects display only.
