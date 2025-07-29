# Valorant Predictions — PrizePicks/Polymarket-style modeling

## Goal
Two predictive models on pro Valorant data scraped from vlr.gg:
1. **Match outcome** — P(team A wins a given map / series).
2. **Player kill props** — predicted kill distribution per map for a named player; compute P(over L) for a PrizePicks line L.

Optimize for calibration + ROI against a flat baseline line (the implied median if no posted line is known).

## Data
Reuses the cached HTML from `../valorant-chamber-causal/data/raw_html/` (1235 match pages, Sep 2022 – May 2023; can be extended with a longer scrape).

- `maps.parquet` (from chamber project) — one row per map: teams, agents, score, half breakdown, event, region.
- `data/clean/player_maps.parquet` (built here) — one row per player per map: name, team, agent, kills, deaths, assists, ACS, ADR, KAST, HS%, FK/FD, plus the T/CT split where present.

## Features
**Team-level (Elo + form):**
- Online Elo per team (K=24, region-aware home advantage off).
- Map-specific Elo deviation (Bayesian shrinkage to overall team).
- Last-N-map win rate.
- Roster-stability proxy (Jaccard overlap of recent player rosters — flags lineup changes).
- Event tier dummy (VCT_Intl / VCT_Regional / Challengers / GameChangers / Other).
- Patch dummy.

**Player-level (for kill props):**
- Rolling avg kills/map (last 10, last 5).
- Rolling avg kills/round.
- Rolling ACS, ADR.
- Agent role one-hot (duelist / initiator / controller / sentinel).
- Opponent team Elo (kills are easier vs weaker teams).
- Player team Elo relative to opponent.
- Map dummies (player performance varies by map).
- Patch dummy.

## Models
**Match outcome (per map):** `sklearn HistGradientBoostingClassifier`. Target = team_a wins. Features = team-level only. Baseline = pure Elo logistic.

**Player kills (per map):** XGBoost regressor on kill count with Tweedie/Poisson objective (kills are count-y, right-skewed). Auxiliary: a quantile-regression XGBoost (q=0.5) to get a robust median estimate, then estimate dispersion empirically from residuals. Convert to P(over L) using a fitted Negative Binomial CDF on the predicted mean.

## Evaluation
Strict time-series split: train on the first 70% by date, validate on the next 15%, test on the last 15%. Metrics:
- Match: log-loss, Brier, calibration curve, accuracy at p>0.5; ROI vs flat 50/50 line.
- Kills: MAE, Poisson deviance, calibration of P(over L) at L = predicted-median (should be ~50% hit rate), ROI of "bet whenever |edge| > threshold" against a synthetic line at the rolling avg.

## CLI
`scripts/06_predict_demo.py` — given two teams + map + lineups + (optional) PrizePicks lines, prints:
- map win probability for each side
- per-player predicted kills (mean, p25, p50, p75)
- if a line is supplied: P(over) and Kelly-fraction edge

## Out of scope / explicit non-goals
- Live odds scraping (would tie us to a single book). We compute edges against user-supplied or implied lines.
- In-round / live-update prediction.
- Series-level "first map" / "total maps 2.5" props (could extend; the per-map building block is here).

## Honest caveats
- Sample is ~3000 maps across ~14k player-maps. That's tight for per-player effects, especially for low-volume players. Pooled / hierarchical priors would help; not implemented in v1 (left as future work).
- Reverse-causal contamination: forfeit maps and walkovers are in the data. We filter score=(13-0 with <16 total rounds) heuristically.
- Lines from PrizePicks/Polymarket are not in our data. ROI numbers in the writeup are *vs an implied line at the rolling player average* — a useful sanity check but not a real ROI against the books.
