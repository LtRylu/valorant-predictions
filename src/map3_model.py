"""Map-3 kill model (the 'decider' kill prop).

At the time this prediction is needed, we know:
  1. All of map 1 and map 2 from THIS series: each player's actual kills, deaths, agents,
     ACS, scores, sides — strong in-series form signal.
  2. The map 3 map name (the bo3 decider — both teams have agreed via veto).
  3. The agent each player is locked in on for map 3.
  4. All of the pre-series rolling features (last-10 kills, opp Elo, etc.).

This is the model with the *most* information; it should outperform the series model.

Target: kills on map_idx_in_match == 2 for that (match, team, player).
Features:
  - In-series form: kills, deaths, ACS, ADR on map 1 + map 2 of THIS match.
  - Map 1 and Map 2 outcomes (player's team won/lost), total rounds.
  - Map 3 context: map name, agent_role.
  - Pre-series snapshot: rolling-10 kills/ACS/etc from pmf at map 1.
  - Player x map, player x agent histories from pmf at map 1.

Honest caveat: small sample (~2,000 player-map3 rows after filters). Time-series CV with
fewer folds.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats as scs
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
PM_IN = ROOT / "data" / "clean" / "player_maps.parquet"
PMF_IN = ROOT / "data" / "clean" / "player_map_features.parquet"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

NUM_FEATURES = [
    # pre-series team strength
    "elo_pre", "opp_elo_pre", "elo_diff_pre", "win_prob_elo_pre",
    # pre-series player rolling
    "player_n_maps_prior",
    "player_kills_l10", "player_deaths_l10", "player_acs_l10",
    "player_adr_l10", "player_kpr_l10",
    "player_kills_ew", "player_acs_ew",
    "player_kills_l3", "player_kills_l3_vs_l10",
    "days_since_last_map",
    "maps_with_team",
    "teammate_kills_mean", "teammate_acs_mean",
    "player_team_kills_mean",
    # player x agent / x map (now informed because we KNOW the map and agent)
    "player_map_kills_mean", "player_map_n_prior", "player_map_delta",
    "player_agent_kills_mean", "player_agent_n_prior", "player_agent_delta",
    # IN-SERIES form: maps 1 + 2 results
    "kills_map1", "kills_map2", "kills_maps12_mean",
    "acs_map1", "acs_map2", "acs_maps12_mean",
    "adr_map1", "adr_map2", "adr_maps12_mean",
    "deaths_map1", "deaths_map2",
    "fk_map1", "fk_map2", "fd_map1", "fd_map2",
    "rounds_map1", "rounds_map2", "rounds_maps12_total",
    "won_map1", "won_map2",
    "series_score_diff_after_map2",  # +1 if winning, -1 if losing, 0 if 1-1
    "agent_changed_from_map12",  # boolean: did player swap agent between map 1/2 and map 3?
]
CAT_FEATURES = ["map", "agent_role", "patch"]
MIN_PRIOR_MAPS = 5


def _agent_role(agent: str) -> str:
    DUELISTS = {"jett", "raze", "phoenix", "reyna", "yoru", "neon", "iso"}
    INITIATORS = {"sova", "skye", "kayo", "breach", "fade", "gekko"}
    CONTROLLERS = {"omen", "brimstone", "viper", "astra", "harbor"}
    SENTINELS = {"chamber", "killjoy", "cypher", "sage", "deadlock"}
    a = (agent or "").lower()
    if a in DUELISTS: return "duelist"
    if a in INITIATORS: return "initiator"
    if a in CONTROLLERS: return "controller"
    if a in SENTINELS: return "sentinel"
    return "unknown"


def build_dataset() -> pd.DataFrame:
    pm = pd.read_parquet(PM_IN)
    pmf = pd.read_parquet(PMF_IN)

    m3 = pm[pm["map_idx_in_match"] == 2].copy()
    m12 = pm[pm["map_idx_in_match"].isin([0, 1])].copy()
    # Pivot map 1 vs map 2 per (match_id, team, player).
    m12_wide = (m12.pivot_table(
        index=["match_id", "team", "player"],
        columns="map_idx_in_match",
        values=["kills", "deaths", "acs", "adr", "fk", "fd", "total_rounds", "won", "agent"],
        aggfunc="first",
    ))
    m12_wide.columns = [f"{a}_map{int(b)+1}" for a, b in m12_wide.columns]
    m12_wide = m12_wide.reset_index()

    df = m3.merge(m12_wide, on=["match_id", "team", "player"], how="inner")
    # Drop players who didn't play both map 1 and map 2 of this series (substitutions).
    before = len(df)
    df = df.dropna(subset=["kills_map1", "kills_map2", "won_map1", "won_map2"]).copy()
    print(f"[map3] dropped {before - len(df)} rows where player missed map 1 or 2")
    # Build derived fields.
    df["kills_maps12_mean"] = (df["kills_map1"] + df["kills_map2"]) / 2.0
    df["acs_maps12_mean"] = (df["acs_map1"].astype(float) + df["acs_map2"].astype(float)) / 2.0
    df["adr_maps12_mean"] = (df["adr_map1"].astype(float) + df["adr_map2"].astype(float)) / 2.0
    df["rounds_maps12_total"] = df["total_rounds_map1"] + df["total_rounds_map2"]
    df["series_score_diff_after_map2"] = (df["won_map1"].astype(int) +
                                          df["won_map2"].astype(int) - 1)
    df["agent_changed_from_map12"] = (
        (df["agent_map1"].astype(str) != df["agent"].astype(str)).astype(int) |
        (df["agent_map2"].astype(str) != df["agent"].astype(str)).astype(int)
    ).astype(int)
    # Rename for readability.
    df = df.rename(columns={
        "fk_map1": "fk_map1", "fk_map2": "fk_map2",
        "fd_map1": "fd_map1", "fd_map2": "fd_map2",
        "total_rounds_map1": "rounds_map1", "total_rounds_map2": "rounds_map2",
        "won_map1": "won_map1", "won_map2": "won_map2",
    })
    df["agent_role"] = df["agent"].apply(_agent_role)

    # Merge pre-series rolling features from pmf, joined on the SAME map as map 1 of the
    # series (so pmf gives us the rolling stats AS OF the start of map 1 — the right "pre-series"
    # snapshot). Join on (match, team, player, map) to be unique.
    map1_lookup = pm[pm["map_idx_in_match"] == 0][["match_id", "team", "player", "map"]].rename(
        columns={"map": "map_at_idx0"}
    )
    pmf_m1 = pmf.merge(
        map1_lookup.rename(columns={"map_at_idx0": "map"}),
        on=["match_id", "team", "player", "map"], how="inner",
    )
    pre_cols = [c for c in NUM_FEATURES if c.startswith(("elo_", "opp_", "win_prob",
                                                         "player_n_maps", "player_kills_l", "player_deaths_l",
                                                         "player_acs_l", "player_adr_l", "player_kpr_l",
                                                         "player_kills_ew", "player_acs_ew",
                                                         "player_kills_l3", "days_since_last", "maps_with_team",
                                                         "teammate_", "player_team_", "player_map_",
                                                         "player_agent_"))]
    df = df.merge(pmf_m1[["match_id", "team", "player"] + pre_cols],
                  on=["match_id", "team", "player"], how="left")
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["kills_map1", "kills_map2", "kills_l10".replace("l10", "l10")
                           if False else "player_kills_l10"])
    return df.sort_values("date").reset_index(drop=True)


def _make_X(df: pd.DataFrame, cats: dict | None = None):
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    if cats is None:
        cats = {c: X[c].astype(str).fillna("nan").unique().tolist() for c in CAT_FEATURES}
    for c in CAT_FEATURES:
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats[c])
    return X, cats


def run_cv(n_folds: int = 4):
    df = build_dataset()
    df = df[df["player_n_maps_prior"] >= MIN_PRIOR_MAPS].copy()
    print(f"[map3] {len(df)} map-3 rows after filter")
    print(f"[map3] date range: {df.date.min().date()} -> {df.date.max().date()}")
    print(f"[map3] kills mean={df.kills.mean():.2f}  std={df.kills.std():.2f}")

    n = len(df)
    start = int(0.50 * n)
    step = max(1, (n - start) // n_folds)
    folds = [(start + k*step, min(start + (k+1)*step, n)) for k in range(n_folds)]
    folds = [f for f in folds if f[1] > f[0]]
    print(f"[map3] folds: train-end {[f[0] for f in folds]}  test sizes {[f[1]-f[0] for f in folds]}")

    all_y, all_yhat, all_naive_rolling, all_naive_inseries = [], [], [], []

    print(f"\n{'fold':>4}  {'naive_l10':>10}  {'naive_m12':>10}  {'xgb':>10}")
    print("-" * 45)
    cats = None
    for k, (lo, hi) in enumerate(folds):
        tr = df.iloc[:lo]; te = df.iloc[lo:hi]
        X_tr, cats = _make_X(tr, cats)
        X_te, _ = _make_X(te, cats)
        y_tr = tr["kills"].to_numpy()
        y_te = te["kills"].to_numpy()

        naive_l10 = te["player_kills_l10"].to_numpy()
        naive_m12 = te["kills_maps12_mean"].to_numpy()

        dtr = xgb.DMatrix(X_tr, label=y_tr, enable_categorical=True)
        dte = xgb.DMatrix(X_te, label=y_te, enable_categorical=True)
        params = dict(
            objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
            max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=8, reg_lambda=1.0, tree_method="hist",
        )
        booster = xgb.train(params, dtr, num_boost_round=400, verbose_eval=False)
        yhat = booster.predict(dte)

        all_y.append(y_te); all_yhat.append(yhat)
        all_naive_rolling.append(naive_l10); all_naive_inseries.append(naive_m12)

        print(f"{k+1:>4}  {mean_absolute_error(y_te, naive_l10):>10.3f}  "
              f"{mean_absolute_error(y_te, naive_m12):>10.3f}  "
              f"{mean_absolute_error(y_te, yhat):>10.3f}")

    y = np.concatenate(all_y); yhat = np.concatenate(all_yhat)
    nl = np.concatenate(all_naive_rolling); nm = np.concatenate(all_naive_inseries)

    print()
    print("=" * 70)
    print("POOLED ACCURACY (across all CV folds)")
    print("=" * 70)
    for name, pred in [("naive: player rolling-10", nl),
                       ("naive: maps 1+2 mean", nm),
                       ("xgb map-3 model", yhat)]:
        mae = mean_absolute_error(y, pred)
        rmse = mean_squared_error(y, pred) ** 0.5
        r2 = r2_score(y, pred)
        within3 = (np.abs(pred - y) <= 3).mean() * 100
        within5 = (np.abs(pred - y) <= 5).mean() * 100
        print(f"  {name:<28s}  MAE={mae:.3f}  RMSE={rmse:.3f}  R^2={r2:+.3f}  "
              f"within3={within3:.1f}%  within5={within5:.1f}%")

    # Final model trained through second-to-last fold.
    sigma = float(np.std(y - yhat, ddof=1))
    final_tr = df.iloc[:folds[-1][0]]
    X_full, cats_full = _make_X(final_tr, cats)
    dtr_full = xgb.DMatrix(X_full, label=final_tr["kills"].to_numpy(),
                           enable_categorical=True)
    booster_final = xgb.train(
        dict(objective="reg:tweedie", tweedie_variance_power=1.3, eval_metric="rmse",
             max_depth=4, eta=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=8, reg_lambda=1.0, tree_method="hist"),
        dtr_full, num_boost_round=400, verbose_eval=False,
    )
    booster_final.save_model(str(RESULTS / "map3_xgb.json"))
    joblib.dump({"booster_path": "map3_xgb.json", "num_features": NUM_FEATURES,
                 "cat_features": CAT_FEATURES, "cat_categories": cats_full,
                 "sigma": sigma, "min_prior_maps": MIN_PRIOR_MAPS},
                RESULTS / "map3_model.joblib")
    print(f"\n[map3] residual sigma = {sigma:.2f}  saved to {RESULTS / 'map3_xgb.json'}")

    # Feature importance.
    scores = booster_final.get_score(importance_type="gain")
    top = sorted(scores.items(), key=lambda x: -x[1])[:15]
    print("\n[map3] feature importance (gain) — top 15:")
    for f, s in top:
        print(f"  {f:<32s} {s:.1f}")

    # Prop-bet table vs naive line.
    print("\n=== PROP-BET ACCURACY vs maps-1+2 mean line (smarter than rolling-10) ===")
    line = nm - 0.5
    p_over = 1 - scs.norm.cdf(line, loc=yhat, scale=sigma)
    over_actual = (y > np.floor(line)).astype(int)
    print(f"{'thresh':>8} {'bets':>6} {'hit%':>7} {'ROI@-110':>9}")
    for t in [0.50, 0.55, 0.60, 0.65]:
        bet_over = p_over > t
        bet_under = p_over < (1 - t)
        bets = bet_over | bet_under
        if bets.sum() == 0: continue
        wins = (bet_over & (over_actual == 1)) | (bet_under & (over_actual == 0))
        hit = wins[bets].mean()
        roi = 0.909 * wins[bets].sum() / bets.sum() - 1.0 * (1 - wins[bets].sum() / bets.sum())
        print(f"{t:>8.2f} {bets.sum():>6} {hit*100:>6.1f}% {roi*100:>+8.2f}%")


if __name__ == "__main__":
    run_cv()
