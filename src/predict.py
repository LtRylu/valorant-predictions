"""CLI: predict match outcome + player kill props for an upcoming match.

Usage examples:
  python scripts/06_predict_demo.py --teams "LOUD" "Sentinels" --map Haven --bo3

  python scripts/06_predict_demo.py --teams "LOUD" "Sentinels" --map Haven \
    --player "Less" --agent killjoy --line 16.5

What it does:
  1. Loads the latest team Elos from the saved player_map_features parquet (since features.py
     already iterated maps in date order, the LAST observation per team is its current Elo).
  2. Loads each player's current rolling features (last-N from features parquet).
  3. Runs the match-outcome model (defaults to Elo baseline; --use-gbm switches to HistGBM).
  4. Runs the kill model for each requested player + agent + map; reports predicted kills, P(over
     line), and an edge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
PMF = ROOT / "data" / "clean" / "player_map_features.parquet"
TMF = ROOT / "data" / "clean" / "team_map_features.parquet"
RESULTS = ROOT / "results"

from src.features import _agent_role
from src.kill_model import _negbin_p_over, NUM_FEATURES, CAT_FEATURES


def _expected_elo(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def _latest_team_elo(team: str, tmf: pd.DataFrame) -> tuple[float, str]:
    """Return team's most-recent Elo state.
    The features parquet stores PRE-MATCH Elo for the row. After the row's match we'd update.
    So the latest *current* Elo is the post-match Elo from the team's last appearance.
    We recompute the post-match value by reading the row's elo_pre and applying the K-step update
    using the row's outcome.
    """
    sub = tmf[tmf["team"] == team].sort_values("date")
    if sub.empty:
        return 1500.0, "(team not in training data; defaulting to 1500)"
    last = sub.iloc[-1]
    r_pre = float(last["elo_pre"])
    opp_pre = float(last["opp_elo_pre"])
    won = int(last["won"])
    K = 24.0
    e = _expected_elo(r_pre, opp_pre)
    r_post = r_pre + K * (won - e)
    asof = pd.to_datetime(last["date"]).date()
    return r_post, f"(last seen {asof}, n_maps_total={int(last['team_n_maps_prior']) + 1})"


def _latest_player_features(player: str, pmf: pd.DataFrame) -> dict | None:
    sub = pmf[pmf["player"] == player].sort_values("date")
    if sub.empty:
        return None
    last = sub.iloc[-1]
    # The last row's pre-match features are stale by exactly one map. For a quick-and-dirty
    # current estimate we update the player's rolling stats using the last observation.
    # For simplicity (and because rolling means are robust), we just return the pre-match
    # features from the LAST row plus the realised kills/deaths/etc included in the rolling avg.
    return dict(
        player_kills_l10=float(last["player_kills_l10"]) if pd.notna(last["player_kills_l10"]) else float("nan"),
        player_deaths_l10=float(last["player_deaths_l10"]) if pd.notna(last["player_deaths_l10"]) else float("nan"),
        player_acs_l10=float(last["player_acs_l10"]) if pd.notna(last["player_acs_l10"]) else float("nan"),
        player_adr_l10=float(last["player_adr_l10"]) if pd.notna(last["player_adr_l10"]) else float("nan"),
        player_kpr_l10=float(last["player_kpr_l10"]) if pd.notna(last["player_kpr_l10"]) else float("nan"),
        player_n_maps_prior=int(last["player_n_maps_prior"]) + 1,
        last_seen=pd.to_datetime(last["date"]).date(),
    )


def predict_match(team_a: str, team_b: str, map_name: str, *,
                  patch: str | None = None, use_gbm: bool = False) -> dict:
    tmf = pd.read_parquet(TMF)
    r_a, note_a = _latest_team_elo(team_a, tmf)
    r_b, note_b = _latest_team_elo(team_b, tmf)
    p_elo = _expected_elo(r_a, r_b)

    out = {
        "team_a": team_a, "team_b": team_b, "map": map_name,
        "elo_a": round(r_a, 1), "elo_b": round(r_b, 1),
        "p_a_win_elo": round(p_elo, 3),
        "note_a": note_a, "note_b": note_b,
    }

    if use_gbm:
        bundle = joblib.load(RESULTS / "match_gbm.joblib")
        gbm = bundle["gbm"]
        # Need same features as training. For prediction we use defaults for rolling fields.
        last_a = tmf[tmf["team"] == team_a].sort_values("date").iloc[-1]
        last_b = tmf[tmf["team"] == team_b].sort_values("date").iloc[-1]
        row = {
            "elo_pre": r_a, "opp_elo_pre": r_b,
            "elo_diff_pre": r_a - r_b, "win_prob_elo": p_elo,
            "team_n_maps_prior": int(last_a["team_n_maps_prior"]) + 1,
            "team_winrate_last10": float(last_a["team_winrate_last10"]),
            "team_map_winrate_prior": float(last_a["team_map_winrate_prior"]),
            "team_map_n_prior": int(last_a["team_map_n_prior"]),
            "map": map_name,
            "patch": patch or "",
            "tier": "VCT_Regional",
        }
        X = pd.DataFrame([row])
        for c in bundle["categorical"]:
            X[c] = pd.Categorical(X[c].astype(str), categories=bundle["cat_categories"][c])
        p_gbm = float(gbm.predict_proba(X)[0, 1])
        p_cal = float(bundle["isotonic"].transform(np.array([p_gbm]))[0])
        out["p_a_win_gbm"] = round(p_gbm, 3)
        out["p_a_win_gbm_calibrated"] = round(p_cal, 3)
    return out


def predict_series_kills(player: str, team: str, opponent: str, n_maps_in_match: int = 3,
                         line: float | None = None) -> dict:
    """Maps 1-2 combined kills, given only team + opponent + format. No map/agent input.

    The model was trained without `map` or `agent` features. At predict time we look up the
    player's latest rolling-stat snapshot, current team Elo, opponent Elo, and the series format
    (bo3 = 3 maps_in_match, bo5 = 5).
    """
    from src.series_model import NUM_FEATURES as SF
    pmf = pd.read_parquet(PMF)
    tmf = pd.read_parquet(TMF)
    sub = pmf[pmf["player"] == player].sort_values("date")
    if sub.empty:
        return {"error": f"player '{player}' not in training data"}
    last = sub.iloc[-1]
    r_self, _ = _latest_team_elo(team, tmf)
    r_opp, _ = _latest_team_elo(opponent, tmf)
    win_prob = _expected_elo(r_self, r_opp)

    bundle = joblib.load(RESULTS / "series_model.joblib")
    booster = xgb.Booster()
    booster.load_model(str(RESULTS / bundle["booster_path"]))

    row = {
        "elo_pre": r_self, "opp_elo_pre": r_opp,
        "elo_diff_pre": r_self - r_opp, "win_prob_elo_pre": win_prob,
        "player_n_maps_prior": int(last["player_n_maps_prior"]) + 1,
        "player_kills_l10": float(last["player_kills_l10"]),
        "player_deaths_l10": float(last["player_deaths_l10"]),
        "player_acs_l10": float(last["player_acs_l10"]),
        "player_adr_l10": float(last["player_adr_l10"]),
        "player_kpr_l10": float(last["player_kpr_l10"]),
        "player_kills_ew": float(last["player_kills_ew"]),
        "player_acs_ew": float(last["player_acs_ew"]),
        "player_kills_l3": float(last["player_kills_l3"]),
        "player_kills_l3_vs_l10": float(last["player_kills_l3_vs_l10"]),
        "days_since_last_map": float(last["days_since_last_map"]),
        "maps_in_last_7d": int(last["maps_in_last_7d"]),
        "maps_with_team": int(last["maps_with_team"]),
        "switched_teams_recently": int(last["switched_teams_recently"]),
        "teammate_kills_mean": float(last["teammate_kills_mean"]),
        "teammate_acs_mean": float(last["teammate_acs_mean"]),
        "teammate_count_known": int(last["teammate_count_known"]),
        "player_team_kills_mean": float(last["player_team_kills_mean"]),
        "player_team_n_prior": int(last["player_team_n_prior"]),
        "player_team_delta": float(last["player_team_delta"]),
        "n_maps_in_match": int(n_maps_in_match),
    }
    X = pd.DataFrame([row])[SF]
    d = xgb.DMatrix(X, enable_categorical=True)
    yhat = float(booster.predict(d)[0])
    sigma = float(bundle["sigma"])

    # Normal approximation (kills sum across 2 maps -> roughly Gaussian by CLT).
    from scipy import stats as scs
    q25 = float(yhat + scs.norm.ppf(0.25) * sigma)
    q50 = float(yhat)
    q75 = float(yhat + scs.norm.ppf(0.75) * sigma)

    out = dict(
        player=player, team=team, opponent=opponent, n_maps_in_match=n_maps_in_match,
        pred_kills_maps12=round(yhat, 2),
        sigma=round(sigma, 2),
        q25=round(q25, 1), q50=round(q50, 1), q75=round(q75, 1),
        rolling_2x_naive=round(2 * float(last["player_kills_l10"]), 2),
        last_seen=str(pd.to_datetime(last["date"]).date()),
    )
    if line is not None:
        p_over = float(1 - scs.norm.cdf(line, loc=yhat, scale=sigma))
        side = "OVER" if p_over > 0.5 else "UNDER"
        ev = 0.909 * p_over - 1.0 * (1 - p_over) if side == "OVER" else \
             0.909 * (1 - p_over) - 1.0 * p_over
        out["line"] = line
        out["p_over"] = round(p_over, 3)
        out["recommend"] = side if (p_over > 0.55 or p_over < 0.45) else "PASS"
        out["expected_value_at_-110"] = round(ev, 3)
    return out


def predict_kills(player: str, agent: str, map_name: str, team: str, opponent: str,
                  expected_rounds: int = 23, line: float | None = None,
                  patch: str | None = None) -> dict:
    pmf = pd.read_parquet(PMF)
    tmf = pd.read_parquet(TMF)

    pfeat = _latest_player_features(player, pmf)
    if pfeat is None:
        return {"error": f"player '{player}' not in training data"}

    r_self, _ = _latest_team_elo(team, tmf)
    r_opp, _ = _latest_team_elo(opponent, tmf)

    bundle = joblib.load(RESULTS / "kill_model.joblib")
    booster = xgb.Booster()
    booster.load_model(str(RESULTS / bundle["booster_path"]))

    row = dict(
        elo_pre=r_self,
        opp_elo_pre=r_opp,
        elo_diff_pre=r_self - r_opp,
        win_prob_elo_pre=_expected_elo(r_self, r_opp),
        player_n_maps_prior=pfeat["player_n_maps_prior"],
        player_kills_l10=pfeat["player_kills_l10"],
        player_deaths_l10=pfeat["player_deaths_l10"],
        player_acs_l10=pfeat["player_acs_l10"],
        player_adr_l10=pfeat["player_adr_l10"],
        player_kpr_l10=pfeat["player_kpr_l10"],
        total_rounds=expected_rounds,
        map=map_name,
        patch=patch or "",
        agent_role=_agent_role(agent),
    )
    X = pd.DataFrame([row])
    for c in CAT_FEATURES:
        cats = bundle["cat_categories"][c]
        X[c] = pd.Categorical(X[c].astype(str).fillna("nan"), categories=cats)

    d = xgb.DMatrix(X[NUM_FEATURES + CAT_FEATURES], enable_categorical=True)
    yhat = float(booster.predict(d)[0])
    coef = np.array(bundle["var_coef"])
    var = max(coef[0] + coef[1] * yhat + coef[2] * yhat ** 2, yhat * 1.1 + 1.0)

    from scipy import stats as scs
    p_param = yhat / var
    n_param = yhat * p_param / max(1 - p_param, 1e-6)
    q25 = scs.nbinom.ppf(0.25, n=n_param, p=p_param)
    q50 = scs.nbinom.ppf(0.50, n=n_param, p=p_param)
    q75 = scs.nbinom.ppf(0.75, n=n_param, p=p_param)

    out = dict(
        player=player, agent=agent, map=map_name,
        team=team, opponent=opponent,
        pred_kills=round(yhat, 2),
        pred_var=round(var, 2),
        q25=int(q25), q50=int(q50), q75=int(q75),
        rolling_kills_l10=round(pfeat["player_kills_l10"], 2),
        last_seen=str(pfeat["last_seen"]),
    )
    if line is not None:
        p_over = float(_negbin_p_over(np.array([yhat]), np.array([var]), np.array([line]))[0])
        # Edge vs a fair line (P=0.5): expected value per $1 stake at -110.
        ev = 0.909 * p_over - 1.0 * (1 - p_over) if p_over > 0.524 else \
             0.909 * (1 - p_over) - 1.0 * p_over
        side = "OVER" if p_over > 0.5 else "UNDER"
        out["line"] = line
        out["p_over"] = round(p_over, 3)
        out["recommend"] = side if (p_over > 0.55 or p_over < 0.45) else "PASS"
        out["expected_value_at_-110"] = round(ev, 3)
    return out
