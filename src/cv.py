"""Rolling-window time-series cross-validation for the kill model.

5 expanding-window folds:
  fold k: train on [0 : start + k*step), test on [start + k*step : start + (k+1)*step)

Reports mean and stderr of test MAE across folds for each feature-set variant. Lets us tell
whether V1->V2->V3->V4 lifts are real or within noise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parent.parent
PMF_IN = ROOT / "data" / "clean" / "player_map_features.parquet"

from src.kill_model import (
    NUM_FEATURES_BASE, NUM_FEATURES_V2, NUM_FEATURES_V3, NUM_FEATURES_V4,
    CAT_FEATURES, MIN_PRIOR_MAPS, _attach_pred_rounds, _make_dmatrix,
)


def _train_predict(df_tr: pd.DataFrame, df_te: pd.DataFrame, num_features: list[str]):
    X_tr, cats = _make_dmatrix(df_tr, num_features=num_features)
    X_te, _ = _make_dmatrix(df_te, cats, num_features=num_features)
    y_tr, y_te = df_tr["kills"].to_numpy(), df_te["kills"].to_numpy()
    dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
    dte = xgb.DMatrix(X_te, label=y_te, enable_categorical=True)
    params = dict(
        objective="reg:tweedie", tweedie_variance_power=1.4, eval_metric="rmse",
        max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=8, reg_lambda=1.0, tree_method="hist",
    )
    booster = xgb.train(params, dtr, num_boost_round=400, verbose_eval=False)
    yhat = booster.predict(dte)
    return mean_absolute_error(y_te, yhat)


def run(n_folds: int = 5):
    df = pd.read_parquet(PMF_IN)
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["player_n_maps_prior"] >= MIN_PRIOR_MAPS].copy()
    df = df.dropna(subset=[c for c in NUM_FEATURES_V4
                           if c.startswith(("player_kills_ew", "teammate_"))])
    df = df.sort_values("date").reset_index(drop=True)

    # Attach pred_rounds with a single big OOF pass using ALL rows as the training span. The
    # rounds-model OOF uses a 5-split internal CV inside `compute_oof_rounds`, so no row's
    # pred_rounds depends on its own actual_rounds.
    print("[cv] computing OOF pred_rounds for all rows (this is the slow step)...")
    df = _attach_pred_rounds(df, train_idx_end=len(df))

    n = len(df)
    # Use expanding windows: first 50% is the minimum training set, then each fold tests on
    # the next 10% of data.
    start = int(0.50 * n)
    step = int(0.10 * n)
    folds = []
    for k in range(n_folds):
        i_te_lo = start + k * step
        i_te_hi = min(i_te_lo + step, n)
        if i_te_hi <= i_te_lo:
            break
        folds.append((i_te_lo, i_te_hi))

    print(f"[cv] {n_folds} folds on {n} rows; train-end indices: "
          f"{[f[0] for f in folds]}; test sizes: {[f[1]-f[0] for f in folds]}")

    versions = [
        ("V1", NUM_FEATURES_BASE),
        ("V2", NUM_FEATURES_V2),
        ("V3", NUM_FEATURES_V3),
        ("V4", NUM_FEATURES_V4),
    ]
    naive_maes = []

    print(f"\n{'fold':>4}  {'naive':>7}  " + "  ".join(f"{v[0]:>7}" for v in versions))
    print("-" * (8 + 8 + 9 * len(versions)))
    results = {v[0]: [] for v in versions}
    for k, (lo, hi) in enumerate(folds):
        train = df.iloc[:lo]
        test = df.iloc[lo:hi]
        naive_mae = mean_absolute_error(
            test["kills"].to_numpy(), test["player_kills_l10"].to_numpy()
        )
        naive_maes.append(naive_mae)
        line = f"{k+1:>4}  {naive_mae:>7.3f}"
        for label, feats in versions:
            mae = _train_predict(train, test, feats)
            results[label].append(mae)
            line += f"  {mae:>7.3f}"
        print(line)

    print()
    print(f"{'metric':<24}  {'mean':>8}  {'stderr':>8}  {'min':>8}  {'max':>8}")
    print("-" * 65)
    def _stats(arr):
        a = np.asarray(arr)
        return a.mean(), a.std(ddof=1) / np.sqrt(len(a)), a.min(), a.max()
    m, se, mn, mx = _stats(naive_maes)
    print(f"{'naive (rolling-10)':<24}  {m:>8.3f}  {se:>8.3f}  {mn:>8.3f}  {mx:>8.3f}")
    for label, _ in versions:
        m, se, mn, mx = _stats(results[label])
        print(f"{'xgb ' + label:<24}  {m:>8.3f}  {se:>8.3f}  {mn:>8.3f}  {mx:>8.3f}")


if __name__ == "__main__":
    run()
