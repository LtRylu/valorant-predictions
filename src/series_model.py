"""Series-level player kill prop: total kills across MAPS 1 + 2 of a series,
known ONLY pre-series (no map names, no agent picks).

This matches PrizePicks-style props like "Player X Maps 1-2 Combined Kills over 32.5".

Target: sum of kills in map_idx_in_match in {0, 1} for that (match, team, player).
Features (all pre-series):
  - team_elo, opp_elo, elo_diff, win_prob_elo (from team_map_features at the FIRST map's row)
  - player rolling-10 kills / ACS / ADR / deaths / KPR (everything in player_map_features at
    map_idx_in_match == 0, since that's the pre-match snapshot for the start of the series)
  - recency / fatigue
  - teammate aggregates
  - match format: number of maps played in this match (proxy for bo3 vs bo5 — known retroactively
    but can be inferred at predict time from the event's typical format)
  - explicitly NO `map` and NO `agent` features

Cross-validation: 5-fold time-series rolling window. Compare to naive 2*rolling-mean baseline.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
PM_IN = ROOT / "data" / "clean" / "player_maps.parquet"
PMF_IN = ROOT / "data" / "clean" / "player_map_features.parquet"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Strictly pre-series, no map/agent. (Agent role is borderline — at predict time a savvy bettor
# might know expected role from map vetos. Excluded here for the strictest interpretation.)
NUM_FEATURES = [
    "elo_pre", "opp_elo_pre", "elo_diff_pre", "win_prob_elo_pre",
    "player_n_maps_prior",
    "player_kills_l10", "player_deaths_l10", "player_acs_l10",
    "player_adr_l10", "player_kpr_l10",
    "player_kills_ew", "player_acs_ew",
    "player_kills_l3", "player_kills_l3_vs_l10",
    "days_since_last_map", "maps_in_last_7d",
    "maps_with_team", "switched_teams_recently",
    "teammate_kills_mean", "teammate_acs_mean", "teammate_count_known",
    "player_team_kills_mean", "player_team_n_prior", "player_team_delta",
    "n_maps_in_match",  # bo3 (2 or 3 maps) vs bo5 (3-5)
]
MIN_PRIOR_MAPS = 8


def build_dataset() -> pd.DataFrame:
    """One row per (match_id, team, player) where map_idx 0 and 1 both exist."""
    pm = pd.read_parquet(PM_IN)
    pmf = pd.read_parquet(PMF_IN)

    # Total maps played per match (for format inference).
    n_maps = pm.groupby("match_id")["map_idx_in_match"].nunique().rename("n_maps_in_match")
    pm = pm.merge(n_maps, on="match_id")

    # Series target: sum of kills over maps 1+2 (idx 0 and 1).
    s12 = (pm[pm["map_idx_in_match"].isin([0, 1])]
           .groupby(["match_id", "team", "player"])
           .agg(kills_maps12=("kills", "sum"),
                deaths_maps12=("deaths", "sum"),
                maps_played_s=("map_idx_in_match", "nunique"),
                date_first=("date", "min"),
                event=("event", "first"),
                opponent=("opponent", "first"),
                n_maps_in_match=("n_maps_in_match", "first"))
           .reset_index())
    # Keep only series where BOTH maps 1 and 2 were played by this player.
    s12 = s12[s12["maps_played_s"] == 2].copy()

    # Attach the player's pre-MAP-1 feature snapshot (i.e. pre-series features) from pmf.
    pmf_map1 = pmf[["match_id", "team", "player"] + NUM_FEATURES[:-1]].merge(
        pm[pm["map_idx_in_match"] == 0][["match_id", "team", "player"]],
        on=["match_id", "team", "player"], how="inner",
    )
    # NUM_FEATURES[-1] = "n_maps_in_match" lives on s12, not pmf.
    df = s12.merge(pmf_map1, on=["match_id", "team", "player"], how="inner")
    df = df.rename(columns={"date_first": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _make_X(df: pd.DataFrame):
    X = df[NUM_FEATURES].copy()
    return X


def run_cv(n_folds: int = 5):
    df = build_dataset()
    df = df[df["player_n_maps_prior"] >= MIN_PRIOR_MAPS].copy()
    df = df.dropna(subset=["player_kills_ew", "teammate_kills_mean"])
    print(f"[series] {len(df)} player-series rows (maps 1+2 both played, n_prior>={MIN_PRIOR_MAPS})")
    print(f"[series] date range: {df.date.min().date()} -> {df.date.max().date()}")
    print(f"[series] target mean={df.kills_maps12.mean():.1f}  std={df.kills_maps12.std():.1f}")

    n = len(df)
    start = int(0.50 * n)
    step = int(0.10 * n)
    folds = []
    for k in range(n_folds):
        lo = start + k * step
        hi = min(lo + step, n)
        if hi <= lo:
            break
        folds.append((lo, hi))
    print(f"[series] folds: train-end {[f[0] for f in folds]}  test sizes {[f[1]-f[0] for f in folds]}")

    naive_maes, model_maes, model_rmses = [], [], []
    print(f"\n{'fold':>4}  {'naive':>8}  {'xgb':>8}")
    print("-" * 26)
    for k, (lo, hi) in enumerate(folds):
        tr = df.iloc[:lo]
        te = df.iloc[lo:hi]
        y_tr = tr["kills_maps12"].to_numpy()
        y_te = te["kills_maps12"].to_numpy()
        # Naive: 2 x player's rolling-10 kills.
        yhat_naive = 2.0 * te["player_kills_l10"].to_numpy()
        mae_naive = mean_absolute_error(y_te, yhat_naive)
        # XGB.
        X_tr = _make_X(tr)
        X_te = _make_X(te)
        dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
        dte = xgb.DMatrix(X_te, label=y_te, enable_categorical=True)
        params = dict(
            objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
            max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_lambda=1.0, tree_method="hist",
        )
        booster = xgb.train(params, dtr, num_boost_round=400, verbose_eval=False)
        yhat = booster.predict(dte)
        mae = mean_absolute_error(y_te, yhat)
        rmse = mean_squared_error(y_te, yhat) ** 0.5
        naive_maes.append(mae_naive)
        model_maes.append(mae)
        model_rmses.append(rmse)
        print(f"{k+1:>4}  {mae_naive:>8.3f}  {mae:>8.3f}")

    def _stats(arr):
        a = np.asarray(arr)
        return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
    nm, ns = _stats(naive_maes)
    mm, ms = _stats(model_maes)
    rm, rs = _stats(model_rmses)
    print()
    print(f"naive 2x rolling-mean: MAE {nm:.3f} (+/- {ns:.3f})")
    print(f"xgb series-level    : MAE {mm:.3f} (+/- {ms:.3f})  RMSE {rm:.3f}")

    # Save a single model trained on all-but-last-fold for downstream prediction.
    final_tr = df.iloc[:folds[-1][0]]
    X_full = _make_X(final_tr)
    dtr_full = xgb.DMatrix(X_full, label=final_tr["kills_maps12"].to_numpy(),
                           enable_categorical=True)
    booster_final = xgb.train(
        dict(objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
             max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=10, reg_lambda=1.0, tree_method="hist"),
        dtr_full, num_boost_round=400, verbose_eval=False,
    )
    # Residual variance for NB.
    yhat_full = booster_final.predict(dtr_full)
    resid_sq = (final_tr["kills_maps12"].to_numpy() - yhat_full) ** 2
    sigma = float(np.sqrt(resid_sq.mean()))
    booster_final.save_model(str(RESULTS / "series_xgb.json"))
    joblib.dump({"booster_path": "series_xgb.json", "num_features": NUM_FEATURES,
                 "sigma": sigma, "min_prior_maps": MIN_PRIOR_MAPS},
                RESULTS / "series_model.joblib")
    print(f"\n[series] saved model -> {RESULTS / 'series_xgb.json'}  (residual sigma = {sigma:.2f})")

    # Feature importance.
    scores = booster_final.get_score(importance_type="gain")
    top = sorted(scores.items(), key=lambda x: -x[1])[:12]
    print("\n[series] feature importance (gain) — top 12:")
    for f, s in top:
        print(f"  {f:<30s} {s:.1f}")


if __name__ == "__main__":
    run_cv()
