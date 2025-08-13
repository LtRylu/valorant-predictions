"""Player kill prop model.

Predicts a player's kill count for a single map. Used for PrizePicks-style over/under.

Approach:
  - Filter to player-maps where the player has >= 5 prior maps (so rolling features exist).
  - XGBoost regressor with Tweedie objective (variance_power=1.3) on raw kill count.
  - Features: player rolling kills/deaths/ACS/ADR/KPR (last 10), elo diff, total rounds (this
    map's actual rounds — but at PREDICT time we'd pass an *expected* rounds; for backtest we use
    the actual to isolate the kills-rate signal), agent role, map (categorical), patch (categorical),
    role (categorical).
  - Companion: empirical residual std as a function of predicted mean -> negative-binomial
    parameters -> P(over L).

Evaluation:
  - MAE on test (validate vs naive "predict rolling mean").
  - Calibration of P(over L) at L = rolling_mean (should be ~50% hit rate).
  - PrizePicks-style ROI: bet when |edge| > threshold; payout 2x if hit (PrizePicks "Power Play"
    is 2-pick @ 3x but that compounds — single-leg breakeven at -110 odds = 52.4%).
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
PMF_IN = ROOT / "data" / "clean" / "player_map_features.parquet"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

NUM_FEATURES_BASE = [
    "elo_pre", "opp_elo_pre", "elo_diff_pre", "win_prob_elo_pre",
    "player_n_maps_prior",
    "player_kills_l10", "player_deaths_l10", "player_acs_l10",
    "player_adr_l10", "player_kpr_l10",
    "pred_rounds",  # was total_rounds (actual) — now the two-stage rounds-model prediction.
]
NUM_FEATURES_V2 = NUM_FEATURES_BASE + [
    # recency / hot-cold
    "player_kills_ew", "player_acs_ew",
    "player_kills_l3", "player_kills_l3_vs_l10",
    # fatigue / rust
    "days_since_last_map", "maps_in_last_7d",
    # roster
    "maps_with_team", "switched_teams_recently",
    # patch adaptation
    "days_on_patch",
    # teammates
    "teammate_kills_mean", "teammate_acs_mean", "teammate_count_known",
]
NUM_FEATURES_V3 = NUM_FEATURES_V2 + [
    # explicit player x context interactions
    "player_map_kills_mean", "player_map_n_prior", "player_map_delta",
    "player_agent_kills_mean", "player_agent_n_prior", "player_agent_delta",
    "player_team_kills_mean", "player_team_n_prior", "player_team_delta",
]
NUM_FEATURES_V4 = NUM_FEATURES_V3 + [
    # team x map x comp interactions
    "team_n_duelists", "team_n_initiators", "team_n_controllers", "team_n_sentinels",
    "opp_n_duelists", "opp_n_initiators", "opp_n_controllers", "opp_n_sentinels",
    "team_comp_n_prior", "team_comp_winrate_prior",
    "opp_comp_n_prior", "opp_comp_winrate_prior",
    "team_same_role_others",
]
# The active feature list — V4 is the latest.
NUM_FEATURES = NUM_FEATURES_V4
CAT_FEATURES = ["map", "patch", "agent_role"]
MIN_PRIOR_MAPS = 5


def _split(df: pd.DataFrame):
    n = len(df)
    i1 = int(0.70 * n)
    i2 = int(0.85 * n)
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["player_n_maps_prior"] >= MIN_PRIOR_MAPS].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


def _attach_pred_rounds(df: pd.DataFrame, train_idx_end: int) -> pd.DataFrame:
    """Add `pred_rounds` column to df.

    For training rows (index < train_idx_end): OOF predictions via time-aware k-fold inside
    the training span.  For val/test rows: predictions from a single rounds model trained on
    the entire training span.  This means no row's pred_rounds is influenced by its own
    actual_rounds, while still using the maximum amount of train data downstream.
    """
    from src.rounds_model import compute_oof_rounds, _make_X, _prep as _r_prep

    tm = pd.read_parquet(ROOT / "data" / "clean" / "team_map_features.parquet")
    tm = _r_prep(tm)

    # Match df rows to tm via (match_id, map) — the same (match_id, map) appears twice in tm
    # (one row per team), but we kept the alphabetically-first team during _r_prep so it's unique.
    tm_keyed = tm.set_index(["match_id", "map"])

    # Build a per-(match_id, map) pred_rounds map.
    # Step 1: train-fold OOF predictions over the training span (sorted by date).
    train_keys = (
        df.iloc[:train_idx_end][["match_id", "map", "date"]]
        .drop_duplicates(["match_id", "map"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Convert these to the tm row order to compute OOF.
    train_tm = tm[
        tm[["match_id", "map"]].apply(tuple, axis=1).isin(
            set(map(tuple, train_keys[["match_id", "map"]].to_numpy().tolist()))
        )
    ].sort_values("date").reset_index(drop=True)
    print(f"[two-stage] computing OOF rounds for {len(train_tm)} train maps (5-fold time CV)...")
    oof = compute_oof_rounds(train_tm, n_splits=5)
    train_tm["pred_rounds"] = oof

    # Step 2: train a single rounds model on the full training span and predict on val+test.
    import xgboost as xgb
    from src.rounds_model import NUM_FEATURES as RM_NUM, CAT_FEATURES as RM_CAT

    test_keys = (
        df.iloc[train_idx_end:][["match_id", "map", "date"]]
        .drop_duplicates(["match_id", "map"])
    )
    test_tm = tm[
        tm[["match_id", "map"]].apply(tuple, axis=1).isin(
            set(map(tuple, test_keys[["match_id", "map"]].to_numpy().tolist()))
        )
    ]
    X_tr_full, cats = _make_X(train_tm)
    X_te_full, _ = _make_X(test_tm, cats)
    dtr = xgb.DMatrix(X_tr_full, label=train_tm["total_rounds"].to_numpy(),
                      enable_categorical=True)
    dte = xgb.DMatrix(X_te_full, enable_categorical=True)
    params = dict(
        objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
        max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=10, reg_lambda=1.0, tree_method="hist",
    )
    booster = xgb.train(params, dtr, num_boost_round=400, verbose_eval=False)
    test_tm = test_tm.copy()
    test_tm["pred_rounds"] = booster.predict(dte)

    # Step 3: join pred_rounds back onto every player-map row of df.
    pred_table = pd.concat([
        train_tm[["match_id", "map", "pred_rounds"]],
        test_tm[["match_id", "map", "pred_rounds"]],
    ], ignore_index=True).drop_duplicates(subset=["match_id", "map"], keep="first")
    df = df.copy().merge(pred_table, on=["match_id", "map"], how="left")
    # Fallback: if any pred_rounds is NaN (map missing from team_map_features), use global mean.
    if df["pred_rounds"].isna().any():
        global_mean = float(tm["total_rounds"].mean())
        df["pred_rounds"] = df["pred_rounds"].fillna(global_mean)
    # Sanity: pred_rounds should differ from total_rounds with MAE comparable to rounds_model test MAE.
    diff_mae = float((df["pred_rounds"] - df["total_rounds"]).abs().mean())
    print(f"[two-stage] |pred_rounds - actual| mean abs error = {diff_mae:.2f} rounds")
    return df


def _make_dmatrix(df: pd.DataFrame, cat_categories: dict | None = None,
                  num_features: list[str] | None = None):
    nums = num_features or NUM_FEATURES
    X = df[nums + CAT_FEATURES].copy()
    if cat_categories is None:
        cat_categories = {c: X[c].astype(str).fillna("nan").unique().tolist() for c in CAT_FEATURES}
    for c in CAT_FEATURES:
        cats = cat_categories[c]
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats)
    return X, cat_categories


def _negbin_p_over(mean, var, line) -> np.ndarray:
    """P(K > line) under negative binomial parameterized by mean + variance.
    NB pmf in scipy: nbinom(n, p) with mean = n(1-p)/p; var = n(1-p)/p^2.
    We invert: p = mean / var, n = mean * p / (1 - p). Requires var > mean.
    line may be a scalar OR a same-shape array (one line per row).
    """
    mean = np.asarray(mean, dtype=float)
    var = np.maximum(np.asarray(var, dtype=float), mean * 1.05 + 1e-6)
    p_param = mean / var
    n_param = mean * p_param / np.maximum(1 - p_param, 1e-6)
    line_arr = np.asarray(line, dtype=float)
    L = np.floor(line_arr).astype(int)  # P(K > L+.5) == P(K > L) for integer K and .5 lines.
    return 1.0 - stats.nbinom.cdf(L, n=n_param, p=p_param)


def _train_one(df_tr, df_va, df_te, num_features, label: str):
    X_tr, cat_cats = _make_dmatrix(df_tr, num_features=num_features)
    X_va, _ = _make_dmatrix(df_va, cat_cats, num_features=num_features)
    X_te, _ = _make_dmatrix(df_te, cat_cats, num_features=num_features)
    y_tr, y_va, y_te = df_tr["kills"].to_numpy(), df_va["kills"].to_numpy(), df_te["kills"].to_numpy()
    dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
    dva = xgb.DMatrix(X_va, label=y_va, enable_categorical=True)
    dte = xgb.DMatrix(X_te, label=y_te, enable_categorical=True)
    params = dict(
        objective="reg:tweedie", tweedie_variance_power=1.4, eval_metric="rmse",
        max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=8, reg_lambda=1.0, tree_method="hist",
    )
    booster = xgb.train(params, dtr, num_boost_round=800,
                        evals=[(dtr, "train"), (dva, "val")],
                        early_stopping_rounds=40, verbose_eval=False)
    yhat_tr, yhat_va, yhat_te = booster.predict(dtr), booster.predict(dva), booster.predict(dte)
    print(f"[{label}]")
    print(f"  val   MAE={mean_absolute_error(y_va, yhat_va):.3f}  RMSE={mean_squared_error(y_va, yhat_va)**0.5:.3f}")
    print(f"  test  MAE={mean_absolute_error(y_te, yhat_te):.3f}  RMSE={mean_squared_error(y_te, yhat_te)**0.5:.3f}")
    return booster, cat_cats, yhat_tr, yhat_va, yhat_te


def run():
    df = _prep(pd.read_parquet(PMF_IN))
    df = df.dropna(subset=[c for c in NUM_FEATURES_V4 if c.startswith(("player_kills_ew", "teammate_"))])
    print(f"[kills] {len(df)} rows after filters")
    print(f"        date range: {df.date.min().date()} -> {df.date.max().date()}")

    # --- TWO-STAGE: attach pred_rounds (OOF on train, single-model on val+test) ---
    n = len(df)
    train_end = int(0.70 * n)
    df = _attach_pred_rounds(df, train_end)

    train, val, test = _split(df)
    print(f"[kills] sizes: train={len(train)} val={len(val)} test={len(test)}")

    y_te = test["kills"].to_numpy()

    # Baseline: predict the player's rolling mean kills.
    yhat_naive_te = test["player_kills_l10"].to_numpy()
    print(f"\n[baseline: rolling-mean line]")
    print(f"  test  MAE={mean_absolute_error(y_te, yhat_naive_te):.3f}  RMSE={mean_squared_error(y_te, yhat_naive_te)**0.5:.3f}")

    # Run four models: V1 vs V2 vs V3 vs V4.
    print("\n--- V1 (Elo + rolling + map + role) ---")
    _train_one(train, val, test, NUM_FEATURES_BASE, "xgb v1")
    print("\n--- V2 (V1 + teammate + recency + fatigue + patch-age + tenure) ---")
    _train_one(train, val, test, NUM_FEATURES_V2, "xgb v2")
    print("\n--- V3 (V2 + player_x_map + player_x_agent + player_x_team) ---")
    _train_one(train, val, test, NUM_FEATURES_V3, "xgb v3")
    print("\n--- V4 (V3 + team_comp + opp_comp + comp_familiarity) ---")
    booster, cat_cats, yhat_tr, yhat_va, yhat_te = _train_one(train, val, test, NUM_FEATURES_V4, "xgb v4")

    # Feature importance from V2 (gain).
    try:
        scores = booster.get_score(importance_type="gain")
        top = sorted(scores.items(), key=lambda x: -x[1])[:15]
        print("\n[v2 feature importance (gain) — top 15]")
        for f, s in top:
            print(f"  {f:<28s} {s:.1f}")
    except Exception as e:
        print(f"[importance err] {e}")

    # === downstream uses V2 ===
    y_tr = train["kills"].to_numpy()
    y_va = val["kills"].to_numpy()

    # Empirical residual variance as a function of predicted mean.  Bin train residuals.
    resid_tr = y_tr - yhat_tr
    # Fit a simple model: var(K|mu) = a + b*mu + c*mu^2 via OLS on bin variances.
    bins = pd.qcut(yhat_tr, q=10, duplicates="drop")
    var_by_bin = pd.DataFrame({"mu": yhat_tr, "r": resid_tr, "bin": bins}).groupby("bin", observed=True).agg(
        mu_mean=("mu", "mean"), var=("r", "var"), n=("r", "size")
    )
    print("\n[residual variance by predicted-mean bin (train)]")
    print(var_by_bin.round(3))
    # Quadratic fit (force var >= 1.1*mu so NB is valid).
    mu_arr = var_by_bin["mu_mean"].to_numpy()
    var_arr = var_by_bin["var"].to_numpy()
    # Linear regression: var = a + b*mu
    A = np.column_stack([np.ones_like(mu_arr), mu_arr, mu_arr ** 2])
    coef, *_ = np.linalg.lstsq(A, var_arr, rcond=None)
    print(f"[var-model] var(K|mu) ~ {coef[0]:.2f} + {coef[1]:.2f}*mu + {coef[2]:.3f}*mu^2")

    def var_fn(mu: np.ndarray) -> np.ndarray:
        return np.maximum(coef[0] + coef[1] * mu + coef[2] * mu ** 2, mu * 1.1 + 1.0)

    # --- PER-PLAYER DISPERSION ADJUSTMENT (Fix 5) ---
    # Some players are consistent fraggers; others are streaky. The global var(K|mu) over- or
    # under-disperses depending on the player. Compute a per-player ratio:
    #   scale_p = mean( (y - yhat)^2 ) / mean( var_fn(yhat) )   on player p's training rows
    # Shrink each player's scale toward 1.0 with weight = n / (n + n0), n0 = 8 maps.
    # At predict time we multiply the variance by the player's scale.
    n0 = 8.0
    train_df = train.copy()
    train_df["yhat"] = yhat_tr
    train_df["resid_sq"] = (train_df["kills"] - yhat_tr) ** 2
    train_df["expected_var"] = var_fn(yhat_tr)
    pp = (train_df.groupby("player")
                  .agg(n=("kills", "size"),
                       mean_resid_sq=("resid_sq", "mean"),
                       mean_exp_var=("expected_var", "mean")))
    pp["raw_scale"] = pp["mean_resid_sq"] / pp["mean_exp_var"].clip(lower=1e-6)
    pp["scale"] = (pp["n"] * pp["raw_scale"] + n0 * 1.0) / (pp["n"] + n0)
    # Cap to a reasonable range to avoid degenerate NB.
    pp["scale"] = pp["scale"].clip(lower=0.6, upper=2.0)
    player_scales: dict[str, float] = pp["scale"].to_dict()
    print(f"\n[var per-player] {len(player_scales)} players; scale percentiles:")
    print(pp["scale"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(3).to_string())

    def var_fn_per_player(mu: np.ndarray, players: pd.Series) -> np.ndarray:
        base = var_fn(mu)
        scales = players.map(player_scales).fillna(1.0).to_numpy()
        return np.maximum(base * scales, mu * 1.05 + 1.0)

    # Calibration check using per-player variance.
    var_te = var_fn_per_player(yhat_te, test["player"])
    var_te_global = var_fn(yhat_te)
    p_over_pp = _negbin_p_over(yhat_te, var_te, yhat_te - 0.5)
    p_over_gl = _negbin_p_over(yhat_te, var_te_global, yhat_te - 0.5)
    actual_over = (y_te > np.floor(yhat_te - 0.5)).astype(int)
    print(f"\n[calibration] P(over yhat-0.5):")
    print(f"  global var      pred={p_over_gl.mean():.3f}  actual={actual_over.mean():.3f}")
    print(f"  per-player var  pred={p_over_pp.mean():.3f}  actual={actual_over.mean():.3f}")

    # PrizePicks-style ROI sim. Synthetic line = player's rolling kills mean (the naive line).
    # Bet over if model P(over) > 0.55, under if < 0.45. Payout: -110 odds (single leg), so
    # win pays $0.91 per $1 staked; loss costs $1.
    synth_line = test["player_kills_l10"].to_numpy() - 0.5
    # ROI uses the per-player variance (more accurate distribution per row).
    p_over = _negbin_p_over(yhat_te, var_te, synth_line)
    actual = (y_te > np.floor(synth_line)).astype(int)
    edges = np.where(p_over > 0.55, "over", np.where(p_over < 0.45, "under", "no"))
    bets = edges != "no"
    n_bets = bets.sum()
    wins = ((edges == "over") & (actual == 1)) | ((edges == "under") & (actual == 0))
    n_wins = (wins & bets).sum()
    # PnL at -110: each win = +0.909, each loss = -1.
    pnl_units = 0.909 * n_wins - 1.0 * (n_bets - n_wins)
    roi = pnl_units / max(n_bets, 1)
    print(f"\n[roi sim vs rolling-mean synthetic line, thresh=0.55/0.45 at -110]")
    print(f"  bets={n_bets} / {len(y_te)}  win_rate={n_wins/max(n_bets,1):.3f}  ROI={roi:+.3%}")
    print(f"  (breakeven win rate at -110 = 52.4%)")

    # Save model + var coefficients.
    booster.save_model(str(RESULTS / "kill_xgb.json"))
    joblib.dump({"booster_path": "kill_xgb.json", "var_coef": coef.tolist(),
                 "num_features": NUM_FEATURES, "cat_features": CAT_FEATURES,
                 "cat_categories": cat_cats, "min_prior_maps": MIN_PRIOR_MAPS,
                 "player_scales": player_scales},
                RESULTS / "kill_model.joblib")
    # Save test preds for downstream backtest.
    out = test.copy()
    out["pred_kills"] = yhat_te
    out["pred_var"] = var_te
    out["p_over_rolling_mean_line"] = p_over
    out.to_parquet(RESULTS / "kill_test_preds.parquet", index=False)
    print(f"\n[kills] saved model -> {RESULTS/'kill_xgb.json'} + metadata in kill_model.joblib")
    print(f"[kills] saved test preds -> {RESULTS/'kill_test_preds.parquet'}")


if __name__ == "__main__":
    run()
