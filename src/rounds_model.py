"""Predict total rounds played on a map, given pre-match info only.

Why: in V1-V4 the kill model uses ACTUAL total_rounds as a feature. At training that's fine
(we know the map's actual length), but at predict time we'd have to know how the map will go
to use the kill model — which defeats the purpose. Currently the CLI defaults to
expected_rounds=23, which is biased high for blowouts.

This model predicts total_rounds (regression) from team Elo, opponent Elo, map. At prediction
time for kills, we plug the predicted-rounds output back in.

Two outputs:
  - mean predicted rounds
  - estimated std (from training residuals)

Strict time-ordered 70/15/15 split. XGBoost Tweedie objective (counts, right-skewed).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
TM_IN = ROOT / "data" / "clean" / "team_map_features.parquet"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

NUM_FEATURES = [
    "elo_pre", "opp_elo_pre", "elo_diff_pre", "win_prob_elo",
    "team_winrate_last10", "team_map_winrate_prior", "team_map_n_prior",
]
CAT_FEATURES = ["map", "patch"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # One row per map, not two. The team-side doesn't affect rounds — total_rounds is symmetric.
    df = (df.sort_values(["match_id", "map", "team"])
            .drop_duplicates(["match_id", "map"], keep="first")
            .reset_index(drop=True)
            .sort_values("date").reset_index(drop=True))
    return df


def _split(df: pd.DataFrame):
    n = len(df)
    return df.iloc[:int(0.70 * n)].copy(), df.iloc[int(0.70 * n):int(0.85 * n)].copy(), df.iloc[int(0.85 * n):].copy()


def _make_X(df: pd.DataFrame, cats: dict | None = None):
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    if cats is None:
        cats = {c: X[c].astype(str).fillna("nan").unique().tolist() for c in CAT_FEATURES}
    for c in CAT_FEATURES:
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats[c])
    return X, cats


def run():
    df = _prep(pd.read_parquet(TM_IN))
    print(f"[rounds] {len(df)} maps, {df.date.min().date()} -> {df.date.max().date()}")
    train, val, test = _split(df)
    print(f"[rounds] sizes: train={len(train)} val={len(val)} test={len(test)}")

    X_tr, cats = _make_X(train)
    X_va, _ = _make_X(val, cats)
    X_te, _ = _make_X(test, cats)
    y_tr = train["total_rounds"].to_numpy()
    y_va = val["total_rounds"].to_numpy()
    y_te = test["total_rounds"].to_numpy()

    # Baselines.
    naive_mean = float(y_tr.mean())
    print(f"\n[baseline: global mean = {naive_mean:.2f}]")
    print(f"  test MAE={mean_absolute_error(y_te, np.full_like(y_te, naive_mean, dtype=float)):.3f}")

    dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
    dva = xgb.DMatrix(X_va, label=y_va, enable_categorical=True)
    dte = xgb.DMatrix(X_te, label=y_te, enable_categorical=True)
    params = dict(
        objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
        max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=10, reg_lambda=1.0, tree_method="hist",
    )
    booster = xgb.train(params, dtr, num_boost_round=800,
                        evals=[(dtr, "train"), (dva, "val")],
                        early_stopping_rounds=40, verbose_eval=False)
    yhat_tr = booster.predict(dtr)
    yhat_va = booster.predict(dva)
    yhat_te = booster.predict(dte)
    print(f"\n[rounds xgb]")
    print(f"  val   MAE={mean_absolute_error(y_va, yhat_va):.3f}  RMSE={mean_squared_error(y_va, yhat_va)**0.5:.3f}")
    print(f"  test  MAE={mean_absolute_error(y_te, yhat_te):.3f}  RMSE={mean_squared_error(y_te, yhat_te)**0.5:.3f}")

    # Residual std from training (assumed homoscedastic — rounds are tightly bounded).
    sigma = float(np.std(y_tr - yhat_tr, ddof=1))
    print(f"[rounds] training residual sigma = {sigma:.2f}")

    # Save.
    booster.save_model(str(RESULTS / "rounds_xgb.json"))
    joblib.dump({
        "booster_path": "rounds_xgb.json",
        "num_features": NUM_FEATURES, "cat_features": CAT_FEATURES,
        "cat_categories": cats, "sigma": sigma,
    }, RESULTS / "rounds_model.joblib")
    print(f"[rounds] saved -> {RESULTS / 'rounds_xgb.json'}")


def compute_oof_rounds(df: pd.DataFrame, n_splits: int = 5) -> np.ndarray:
    """Time-aware out-of-fold predictions of total_rounds for every row in df.

    Fold k trains on rows [0 : k*fold), predicts rows [k*fold : (k+1)*fold).
    The first fold has too little training data; for those rows we fall back to the global
    training-set mean. Returns a length-N array aligned to df's order.
    """
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    fold = n // n_splits
    yhat = np.full(n, df["total_rounds"].mean())
    cats = None
    for k in range(1, n_splits):
        i_lo, i_hi = k * fold, (k + 1) * fold if k < n_splits - 1 else n
        tr = df.iloc[:i_lo]
        te = df.iloc[i_lo:i_hi]
        X_tr, cats = _make_X(tr, cats)
        X_te, _ = _make_X(te, cats)
        dtr = xgb.DMatrix(X_tr, label=tr["total_rounds"].to_numpy(), enable_categorical=True)
        dte = xgb.DMatrix(X_te, enable_categorical=True)
        params = dict(
            objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
            max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_lambda=1.0, tree_method="hist",
        )
        booster = xgb.train(params, dtr, num_boost_round=300, verbose_eval=False)
        yhat[i_lo:i_hi] = booster.predict(dte)
    return yhat


def predict_rounds(team_elo: float, opp_elo: float, map_name: str,
                   patch: str = "", team_winrate_last10: float = 0.5,
                   team_map_winrate_prior: float = 0.5, team_map_n_prior: int = 0,
                   ) -> tuple[float, float]:
    """Return (predicted_rounds, sigma)."""
    bundle = joblib.load(RESULTS / "rounds_model.joblib")
    booster = xgb.Booster()
    booster.load_model(str(RESULTS / bundle["booster_path"]))
    cats = bundle["cat_categories"]
    win_prob = 1.0 / (1.0 + 10 ** ((opp_elo - team_elo) / 400.0))
    row = {
        "elo_pre": team_elo, "opp_elo_pre": opp_elo,
        "elo_diff_pre": team_elo - opp_elo, "win_prob_elo": win_prob,
        "team_winrate_last10": team_winrate_last10,
        "team_map_winrate_prior": team_map_winrate_prior,
        "team_map_n_prior": team_map_n_prior,
        "map": map_name, "patch": patch,
    }
    X = pd.DataFrame([row])
    for c in CAT_FEATURES:
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats[c])
    d = xgb.DMatrix(X[NUM_FEATURES + CAT_FEATURES], enable_categorical=True)
    return float(booster.predict(d)[0]), float(bundle["sigma"])


if __name__ == "__main__":
    run()
