"""Compute the full accuracy picture for the series-level kill model.

Runs the same 5-fold time-series CV as series_model.run_cv(), collects predictions, then
reports:
  - MAE, RMSE, R^2 (regression accuracy)
  - Hit rate when betting at a synthetic line = naive 2x rolling-mean
  - Hit rate at zero-edge sanity (line = model prediction)
  - Accuracy of OVER/UNDER classification at various confidence thresholds
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats as scs

from src.series_model import build_dataset, NUM_FEATURES, MIN_PRIOR_MAPS


def main():
    df = build_dataset()
    df = df[df["player_n_maps_prior"] >= MIN_PRIOR_MAPS].copy()
    df = df.dropna(subset=["player_kills_ew", "teammate_kills_mean"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    start = int(0.50 * n)
    step = int(0.10 * n)
    folds = []
    for k in range(5):
        lo = start + k * step
        hi = min(lo + step, n)
        folds.append((lo, hi))

    all_y, all_yhat, all_naive = [], [], []
    for (lo, hi) in folds:
        tr = df.iloc[:lo]; te = df.iloc[lo:hi]
        dtr = xgb.DMatrix(tr[NUM_FEATURES], label=tr["kills_maps12"], enable_categorical=True)
        dte = xgb.DMatrix(te[NUM_FEATURES], enable_categorical=True)
        params = dict(objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
                      max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=10, reg_lambda=1.0, tree_method="hist")
        booster = xgb.train(params, dtr, num_boost_round=400, verbose_eval=False)
        yhat = booster.predict(dte)
        all_y.append(te["kills_maps12"].to_numpy())
        all_yhat.append(yhat)
        all_naive.append(2.0 * te["player_kills_l10"].to_numpy())

    y = np.concatenate(all_y)
    yhat = np.concatenate(all_yhat)
    naive = np.concatenate(all_naive)

    # ===== regression accuracy =====
    mae_model = mean_absolute_error(y, yhat)
    rmse_model = mean_squared_error(y, yhat) ** 0.5
    r2_model = r2_score(y, yhat)
    mae_naive = mean_absolute_error(y, naive)
    rmse_naive = mean_squared_error(y, naive) ** 0.5
    r2_naive = r2_score(y, naive)

    print("=" * 65)
    print(f"SERIES MODEL — full pooled CV ({len(y)} held-out predictions)")
    print("=" * 65)
    print(f"{'metric':<20} {'model':>10} {'naive 2x':>10} {'delta':>10}")
    print("-" * 55)
    print(f"{'MAE (kills)':<20} {mae_model:>10.3f} {mae_naive:>10.3f} {mae_model-mae_naive:>+10.3f}")
    print(f"{'RMSE (kills)':<20} {rmse_model:>10.3f} {rmse_naive:>10.3f} {rmse_model-rmse_naive:>+10.3f}")
    print(f"{'R^2':<20} {r2_model:>10.3f} {r2_naive:>10.3f} {r2_model-r2_naive:>+10.3f}")
    print(f"{'within +/- 3 kills':<20} {(np.abs(yhat-y)<=3).mean()*100:>9.1f}% {(np.abs(naive-y)<=3).mean()*100:>9.1f}%")
    print(f"{'within +/- 5 kills':<20} {(np.abs(yhat-y)<=5).mean()*100:>9.1f}% {(np.abs(naive-y)<=5).mean()*100:>9.1f}%")
    print(f"{'within +/- 8 kills':<20} {(np.abs(yhat-y)<=8).mean()*100:>9.1f}% {(np.abs(naive-y)<=8).mean()*100:>9.1f}%")

    # ===== prop-bet accuracy =====
    # Convert yhat -> P(over line) via Normal with sigma fit on residuals.
    sigma = float(np.std(y - yhat, ddof=1))
    print(f"\nResidual sigma = {sigma:.2f} kills (used as Normal scale for P(over))")

    print("\n" + "=" * 65)
    print("PROP-BET ACCURACY (OVER/UNDER classification)")
    print("=" * 65)

    # Sanity check: line = model prediction. P(over)=50% by construction → hit rate must be ~50%.
    line_self = yhat - 0.5
    over_actual = (y > np.floor(line_self)).astype(int)
    p_over_self = 1 - scs.norm.cdf(line_self, loc=yhat, scale=sigma)
    side_self = (p_over_self > 0.5).astype(int)
    hit_self = (side_self == over_actual).mean()
    print(f"\n[sanity check: line = model prediction]   hit rate = {hit_self*100:.1f}%  (should be ~50%)")

    # Realistic line: line = naive 2x rolling mean (the cheap line a soft book might use).
    line = naive - 0.5
    p_over = 1 - scs.norm.cdf(line, loc=yhat, scale=sigma)
    over_actual = (y > np.floor(line)).astype(int)
    print("\n[hit rate vs naive 2x rolling-mean line, at various confidence thresholds]")
    print(f"{'thresh':>8} {'bets':>7} {'over%':>7} {'under%':>7} {'hit%':>7} {'ROI@-110':>9}")
    for thresh in [0.50, 0.52, 0.55, 0.58, 0.60, 0.65]:
        bet_over = p_over > thresh
        bet_under = p_over < (1 - thresh)
        bets = bet_over | bet_under
        n_bets = bets.sum()
        if n_bets == 0:
            continue
        n_over = bet_over.sum()
        n_under = bet_under.sum()
        wins = (bet_over & (over_actual == 1)) | (bet_under & (over_actual == 0))
        hit_rate = wins[bets].mean()
        roi = 0.909 * wins[bets].sum() / n_bets - 1.0 * (1 - wins[bets].sum() / n_bets)
        print(f"{thresh:>8.2f} {n_bets:>7} {100*n_over/n_bets:>6.1f}% {100*n_under/n_bets:>6.1f}% {hit_rate*100:>6.1f}% {roi*100:>+8.2f}%")

    print("\nReminder: -110 odds breakeven hit rate = 52.4%. PrizePicks 2-pick @3x ~58.8%.")


if __name__ == "__main__":
    main()
