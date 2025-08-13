"""Match-outcome (per map) model.

Per-map binary classification: P(team wins map).

Note: each map produces TWO rows (one per team). They're perfectly correlated
(won_a = 1 - won_b). To avoid double-counting we keep only ONE row per map
(the alphabetically-first team) for training; predictions for the other side
are just 1 - p.

Pipeline: time-ordered split (train 70 / val 15 / test 15) by date.
Models: Elo-only logistic baseline + HistGradientBoostingClassifier with calibration.
Saves the fitted GBM to results/match_gbm.joblib for the predict CLI.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parent.parent
TM_IN = ROOT / "data" / "clean" / "team_map_features.parquet"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

FEATURES_BASE = [
    "elo_pre", "opp_elo_pre", "elo_diff_pre", "win_prob_elo",
    "team_n_maps_prior", "team_winrate_last10",
    "team_map_winrate_prior", "team_map_n_prior",
]
FEATURES_LINEUP = FEATURES_BASE + [
    "lineup_kills_mean", "lineup_acs_mean", "lineup_known_n",
    "lineup_avg_tenure", "lineup_roster_min_tenure", "lineup_any_switched",
    "opp_lineup_kills_mean", "opp_lineup_acs_mean", "opp_lineup_known_n",
    "opp_lineup_avg_tenure", "opp_lineup_roster_min_tenure", "opp_lineup_any_switched",
]
FEATURES = FEATURES_LINEUP
CATEGORICAL = ["map", "patch", "tier"]


def _tier(event: str) -> str:
    e = (event or "").lower()
    if "game changers" in e: return "GameChangers"
    if any(k in e for k in ["masters", "lock//in", "lock in", "valorant champions", "lcq"]): return "VCT_Intl"
    if "champions tour 2023" in e and any(k in e for k in ["league", "americas", "emea", "pacific"]): return "VCT_Regional"
    if any(k in e for k in ["challengers", "vrl", "vcl", "premier", "pro league"]): return "Challengers"
    return "Other"


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tier"] = df["event"].apply(_tier)
    # One row per (match_id, map): keep the alphabetically-first team.
    df = (df.sort_values(["match_id", "map", "team"])
            .drop_duplicates(["match_id", "map"], keep="first")
            .reset_index(drop=True))
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    i1 = int(0.70 * n)
    i2 = int(0.85 * n)
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def _xy(df: pd.DataFrame, cat_categories: dict | None = None):
    """Build X using HistGBM's native categorical support: keep cats as `category` dtype
    so the model handles them without one-hot blow-up.
    """
    X = df[FEATURES + CATEGORICAL].copy()
    if cat_categories is None:
        cat_categories = {c: X[c].astype(str).fillna("nan").unique().tolist() for c in CATEGORICAL}
    for c in CATEGORICAL:
        cats = cat_categories[c]
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats)
    y = df["won"].astype(int).to_numpy()
    return X, y, cat_categories


def run():
    df = _prep(pd.read_parquet(TM_IN))
    print(f"[match] {len(df)} unique maps, {df.date.min().date()} -> {df.date.max().date()}")
    train, val, test = _split(df)
    print(f"[match] sizes: train={len(train)} val={len(val)} test={len(test)}")

    # Drop rows where lineup features are NaN (early-history, can't form lineup mean).
    for d in (train, val, test):
        d.dropna(subset=["lineup_kills_mean", "opp_lineup_kills_mean"], inplace=True)
    print(f"[match] after lineup-NaN drop: train={len(train)} val={len(val)} test={len(test)}")

    X_tr, y_tr, cat_cats = _xy(train)
    X_va, y_va, _ = _xy(val, cat_cats)
    X_te, y_te, _ = _xy(test, cat_cats)

    # Baseline: Elo win prob, scored directly.
    p_elo_va = val["win_prob_elo"].to_numpy()
    p_elo_te = test["win_prob_elo"].to_numpy()
    p_elo_va = np.clip(p_elo_va, 1e-4, 1 - 1e-4)
    p_elo_te = np.clip(p_elo_te, 1e-4, 1 - 1e-4)
    print("\n[baseline: pure Elo prob]")
    print(f"  val  log_loss={log_loss(y_va, p_elo_va):.4f}  brier={brier_score_loss(y_va, p_elo_va):.4f}  acc={((p_elo_va>0.5)==y_va).mean():.3f}")
    print(f"  test log_loss={log_loss(y_te, p_elo_te):.4f}  brier={brier_score_loss(y_te, p_elo_te):.4f}  acc={((p_elo_te>0.5)==y_te).mean():.3f}")

    # Baseline: logistic on Elo diff only (recalibrates the scale).
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(train[["elo_diff_pre"]], y_tr)
    p_lr_va = lr.predict_proba(val[["elo_diff_pre"]])[:, 1]
    p_lr_te = lr.predict_proba(test[["elo_diff_pre"]])[:, 1]
    print("\n[baseline: logistic on Elo diff]")
    print(f"  val  log_loss={log_loss(y_va, p_lr_va):.4f}  brier={brier_score_loss(y_va, p_lr_va):.4f}  acc={((p_lr_va>0.5)==y_va).mean():.3f}")
    print(f"  test log_loss={log_loss(y_te, p_lr_te):.4f}  brier={brier_score_loss(y_te, p_lr_te):.4f}  acc={((p_lr_te>0.5)==y_te).mean():.3f}")

    # HistGBM with native categorical support.
    gbm = HistGradientBoostingClassifier(
        max_iter=400, max_depth=4, learning_rate=0.04,
        min_samples_leaf=30, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15,
        categorical_features=CATEGORICAL,
        random_state=42,
    )
    gbm.fit(X_tr, y_tr)
    p_gbm_va = gbm.predict_proba(X_va)[:, 1]
    p_gbm_te = gbm.predict_proba(X_te)[:, 1]
    print("\n[gbm raw]")
    print(f"  val  log_loss={log_loss(y_va, p_gbm_va):.4f}  brier={brier_score_loss(y_va, p_gbm_va):.4f}  acc={((p_gbm_va>0.5)==y_va).mean():.3f}")
    print(f"  test log_loss={log_loss(y_te, p_gbm_te):.4f}  brier={brier_score_loss(y_te, p_gbm_te):.4f}  acc={((p_gbm_te>0.5)==y_te).mean():.3f}")

    # Manual isotonic calibration fit on val set.
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4)
    iso.fit(p_gbm_va, y_va)
    p_cal_te = iso.transform(p_gbm_te)
    print("\n[gbm + isotonic on val]")
    print(f"  test log_loss={log_loss(y_te, p_cal_te):.4f}  brier={brier_score_loss(y_te, p_cal_te):.4f}  acc={((p_cal_te>0.5)==y_te).mean():.3f}")

    # Save artifacts.
    joblib.dump({"gbm": gbm, "isotonic": iso, "features": FEATURES,
                 "categorical": CATEGORICAL, "cat_categories": cat_cats},
                RESULTS / "match_gbm.joblib")
    # Predictions for downstream backtest.
    test_out = test.copy()
    test_out["p_elo"] = p_elo_te
    test_out["p_gbm"] = p_gbm_te
    test_out["p_gbm_cal"] = p_cal_te
    test_out.to_parquet(RESULTS / "match_test_preds.parquet", index=False)
    print(f"\n[match] saved model -> {RESULTS / 'match_gbm.joblib'}")
    print(f"[match] saved test preds -> {RESULTS / 'match_test_preds.parquet'}")


if __name__ == "__main__":
    run()
