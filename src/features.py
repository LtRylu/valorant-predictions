"""Build feature tables for match-outcome and kill-prop models.

Strict temporal causality: every feature for row r is computed from observations strictly
before r's date. We iterate maps in chronological order and update online state after
emitting each feature row.

Outputs (under data/clean/):
  team_map_features.parquet   — one row per (match_id, map, team) with pre-match team features.
  player_map_features.parquet — one row per (match_id, map, player) with pre-match player +
                                opponent team features + teammate aggregates + recency + fatigue.
"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PM_IN = ROOT / "data" / "clean" / "player_maps.parquet"
TM_OUT = ROOT / "data" / "clean" / "team_map_features.parquet"
PMF_OUT = ROOT / "data" / "clean" / "player_map_features.parquet"

ELO_INITIAL = 1500.0
ELO_K = 24.0
ROLL_N_TEAM = 10
ROLL_N_PLAYER = 10
EW_HALFLIFE = 5.0  # exponential half-life in maps for recency-weighted features
ROLL_N_PLAYER_SHORT = 3

DUELISTS = {"jett", "raze", "phoenix", "reyna", "yoru", "neon", "iso"}
INITIATORS = {"sova", "skye", "kayo", "breach", "fade", "gekko"}
CONTROLLERS = {"omen", "brimstone", "viper", "astra", "harbor"}
SENTINELS = {"chamber", "killjoy", "cypher", "sage", "deadlock"}


def _agent_role(agent: str) -> str:
    a = (agent or "").lower()
    if a in DUELISTS: return "duelist"
    if a in INITIATORS: return "initiator"
    if a in CONTROLLERS: return "controller"
    if a in SENTINELS: return "sentinel"
    return "unknown"


def _expected_elo(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(PM_IN).copy()
    # Build a (match, map, team) frame from the player-map rows.
    map_df = (
        df.drop_duplicates(subset=["match_id", "map", "team"])
        .loc[:, ["match_id", "date", "event", "patch", "map", "team", "opponent",
                 "team_score", "opp_score", "total_rounds", "won"]]
        .sort_values(["date", "match_id", "map", "team"])
        .reset_index(drop=True)
    )

    # ---- TEAM-LEVEL ROLLING STATE ----
    elo: dict[str, float] = defaultdict(lambda: ELO_INITIAL)
    team_recent_wins: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_TEAM))
    team_map_recent: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=ROLL_N_TEAM))
    team_n_maps: dict[str, int] = defaultdict(int)

    team_feat_rows = []
    # Each match-map produces TWO team-rows; we process them as a pair so the Elo update sees both.
    grouped = map_df.groupby(["match_id", "map"], sort=False)
    for (mid, mp), g in grouped:
        if len(g) != 2:
            continue
        # Sort so team_a row is first by some deterministic rule (by team name) — irrelevant for features.
        g = g.sort_values("team").reset_index(drop=True)
        a = g.iloc[0]
        b = g.iloc[1]
        r_a, r_b = elo[a["team"]], elo[b["team"]]
        # Pre-match features for both rows.
        for self_row, opp_row, self_pre, opp_pre in [(a, b, r_a, r_b), (b, a, r_b, r_a)]:
            self_team = self_row["team"]
            opp_team = self_row["opponent"]
            mp_name = self_row["map"]
            recent_wins = list(team_recent_wins[self_team])
            recent_map_wins = list(team_map_recent[(self_team, mp_name)])
            team_feat_rows.append({
                "match_id": mid,
                "map": mp_name,
                "date": self_row["date"],
                "event": self_row["event"],
                "patch": self_row["patch"],
                "team": self_team,
                "opponent": opp_team,
                "team_score": self_row["team_score"],
                "opp_score": self_row["opp_score"],
                "total_rounds": self_row["total_rounds"],
                "won": int(self_row["won"]),
                "elo_pre": self_pre,
                "opp_elo_pre": opp_pre,
                "elo_diff_pre": self_pre - opp_pre,
                "win_prob_elo": _expected_elo(self_pre, opp_pre),
                "team_n_maps_prior": team_n_maps[self_team],
                "team_winrate_last10": (np.mean(recent_wins) if recent_wins else 0.5),
                "team_map_winrate_prior": (np.mean(recent_map_wins) if recent_map_wins else 0.5),
                "team_map_n_prior": len(recent_map_wins),
            })
        # Update Elo using the actual outcome.
        s_a = 1.0 if a["won"] else 0.0
        e_a = _expected_elo(r_a, r_b)
        elo[a["team"]] = r_a + ELO_K * (s_a - e_a)
        elo[b["team"]] = r_b + ELO_K * ((1.0 - s_a) - (1.0 - e_a))
        # Update rolling.
        team_recent_wins[a["team"]].append(int(a["won"]))
        team_recent_wins[b["team"]].append(int(b["won"]))
        team_map_recent[(a["team"], a["map"])].append(int(a["won"]))
        team_map_recent[(b["team"], b["map"])].append(int(b["won"]))
        team_n_maps[a["team"]] += 1
        team_n_maps[b["team"]] += 1

    team_feat = pd.DataFrame(team_feat_rows)
    team_feat.to_parquet(TM_OUT, index=False)
    print(f"[features] wrote {len(team_feat)} team-map rows -> {TM_OUT}")
    # We will augment team_feat with player-lineup aggregates AFTER the player-map loop runs,
    # since those features depend on each player's pre-match rolling state. Done at the end.

    # ---- TEAM-MAP COMP STATE (pre-match counters) ----
    # Track how many times each team has played each (map, comp_tuple) combination.
    team_map_comp_count: dict[tuple[str, str, tuple], int] = defaultdict(int)
    team_map_comp_wins: dict[tuple[str, str, tuple], int] = defaultdict(int)

    # ---- PLAYER-LEVEL ROLLING STATE ----
    # We use deques for the windowed (last-N) stats and a separate full history list
    # ONLY for fatigue (need the timestamp of every recent map). The full list is bounded by
    # pruning entries older than 14 days during the loop, so memory stays small.
    df_sorted = df.sort_values(["date", "match_id", "map", "team"]).reset_index(drop=True)
    p_recent_k: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))
    p_recent_d: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))
    p_recent_acs: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))
    p_recent_adr: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))
    p_recent_rounds: dict[str, deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))
    p_n_maps: dict[str, int] = defaultdict(int)
    p_last_date: dict[str, pd.Timestamp] = {}
    p_recent_dates: dict[str, list] = defaultdict(list)  # for 7d-fatigue count
    p_team_history: dict[str, list] = defaultdict(list)  # for player-team tenure
    p_patch_first_seen: dict[tuple[str, str], pd.Timestamp] = {}  # (player, patch) -> first map date
    # NEW: explicit interaction stats.
    p_map_kills: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))   # (player, map) -> kills history
    p_agent_kills: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER)) # (player, agent)
    p_team_kills: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=ROLL_N_PLAYER))  # (player, team)

    # For teammate-aggregate features we precompute the player snapshot AS-OF a date by
    # caching the most recent rolling-kills value per player in this dict.
    p_kills_cache: dict[str, float] = {}
    p_acs_cache: dict[str, float] = {}

    # Pre-index team_feat by (match_id, map, team) for the opponent-Elo lookup.
    tf_key = team_feat.set_index(["match_id", "map", "team"])

    def _ew_mean(seq: list[float], halflife: float = EW_HALFLIFE) -> float:
        if not seq:
            return float("nan")
        # Most recent value has weight 1; weight decays as 0.5^(i/halflife) going backward.
        n = len(seq)
        weights = np.array([0.5 ** (i / halflife) for i in range(n - 1, -1, -1)])
        return float(np.sum(np.array(seq) * weights) / weights.sum())

    # ---- Pre-compute teammate aggregates per (match_id, map, team) ----
    # We need the four other players' pre-match rolling kills for each row. To do this safely
    # (no leakage), we make a single pass: while emitting features for a row, we look up the
    # cached "as-of now" rolling values for the OTHER players on the team. The cache is updated
    # only after the entire team-map's rows have been emitted.

    # Group rows by (match_id, map) so we can emit all 10 players of a map together.
    pmf_rows = []
    for (mid, mp), g in df_sorted.groupby(["match_id", "map"], sort=False):
        # Pre-compute, for every player in g, their CURRENT cached rolling-kills snapshot.
        team_to_snapshots: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
        for _, r in g.iterrows():
            team_to_snapshots[r["team"]].append((
                r["player"],
                p_kills_cache.get(r["player"], float("nan")),
                p_acs_cache.get(r["player"], float("nan")),
            ))

        # Pre-compute per-team comp: sorted tuple of agents + role distribution.
        team_comp_info: dict[str, dict] = {}
        for team_name, sub in g.groupby("team", sort=False):
            agents = sorted(str(a or "").lower() for a in sub["agent"].tolist())
            roles = [_agent_role(a) for a in agents]
            comp_tuple = tuple(agents)
            team_comp_info[team_name] = {
                "comp_tuple": comp_tuple,
                "n_duelists": sum(1 for r in roles if r == "duelist"),
                "n_initiators": sum(1 for r in roles if r == "initiator"),
                "n_controllers": sum(1 for r in roles if r == "controller"),
                "n_sentinels": sum(1 for r in roles if r == "sentinel"),
            }

        # Now emit each row's feature dict, including teammate aggregates from the snapshots.
        for _, r in g.iterrows():
            player = r["player"]
            team = r["team"]
            row_date = pd.Timestamp(r["date"])

            try:
                tf = tf_key.loc[(mid, mp, team)]
                elo_pre = float(tf["elo_pre"])
                opp_elo_pre = float(tf["opp_elo_pre"])
                win_prob = float(tf["win_prob_elo"])
            except KeyError:
                elo_pre = opp_elo_pre = ELO_INITIAL
                win_prob = 0.5

            prior_k = list(p_recent_k[player])
            prior_d = list(p_recent_d[player])
            prior_acs = list(p_recent_acs[player])
            prior_adr = list(p_recent_adr[player])
            prior_rd = list(p_recent_rounds[player])

            # --- recency-weighted features ---
            ew_kills = _ew_mean(prior_k)
            ew_acs = _ew_mean(prior_acs)
            kills_l3 = (float(np.mean(prior_k[-ROLL_N_PLAYER_SHORT:]))
                        if len(prior_k) >= 1 else float("nan"))
            # Hot/cold delta: how far off is the player's last 3 from their last 10?
            kills_l3_vs_l10 = (
                kills_l3 - float(np.mean(prior_k))
                if prior_k and len(prior_k) >= 1 else 0.0
            )

            # --- fatigue / rust ---
            last_date = p_last_date.get(player)
            days_since_last = (row_date - last_date).days if last_date is not None else 999
            # Prune dates older than 7 days, then count.
            recent_dates = [d for d in p_recent_dates[player] if (row_date - d).days <= 7]
            p_recent_dates[player] = recent_dates  # in-place trim
            maps_last_7d = len(recent_dates)

            # --- player-team tenure ---
            same_team_history = p_team_history[player]
            maps_with_team = sum(1 for t in same_team_history if t == team)
            switched_teams = (
                int(same_team_history[-1] != team) if same_team_history else 0
            )

            # --- patch adaptation ---
            patch = r["patch"] or ""
            first_seen_key = (player, patch)
            if first_seen_key not in p_patch_first_seen:
                # this map IS their first time on this patch -> days_on_patch = 0
                days_on_patch = 0
            else:
                days_on_patch = (row_date - p_patch_first_seen[first_seen_key]).days

            # --- teammate aggregates: mean kills/ACS of the OTHER four on this team ---
            snapshot = team_to_snapshots.get(team, [])
            others_kills = [k for (p, k, a) in snapshot if p != player and not np.isnan(k)]
            others_acs = [a for (p, k, a) in snapshot if p != player and not np.isnan(a)]
            teammate_kills_mean = float(np.mean(others_kills)) if others_kills else float("nan")
            teammate_acs_mean = float(np.mean(others_acs)) if others_acs else float("nan")
            teammate_count_known = len(others_kills)

            # --- NEW V4: team comp + opponent comp + comp familiarity ---
            ci = team_comp_info[team]
            oi = team_comp_info.get(r["opponent"], {
                "comp_tuple": (), "n_duelists": 0, "n_initiators": 0,
                "n_controllers": 0, "n_sentinels": 0,
            })
            team_comp_key = (team, mp, ci["comp_tuple"])
            opp_comp_key = (r["opponent"], mp, oi["comp_tuple"])
            team_comp_n_prior = team_map_comp_count[team_comp_key]
            team_comp_wins_prior = team_map_comp_wins[team_comp_key]
            team_comp_winrate = (team_comp_wins_prior / team_comp_n_prior
                                 if team_comp_n_prior > 0 else 0.5)
            opp_comp_n_prior = team_map_comp_count[opp_comp_key]
            opp_comp_winrate = (team_map_comp_wins[opp_comp_key] / opp_comp_n_prior
                                if opp_comp_n_prior > 0 else 0.5)

            # --- NEW V3: explicit player x context interactions ---
            agent = r["agent"]
            map_hist = list(p_map_kills[(player, mp)])
            agent_hist = list(p_agent_kills[(player, agent)])
            team_hist = list(p_team_kills[(player, team)])
            # Per-(player, map): mean kills on this specific map; how many prior plays here.
            player_map_kills_mean = float(np.mean(map_hist)) if map_hist else float("nan")
            player_map_n_prior = len(map_hist)
            # Per-(player, agent): mean kills on this agent. Captures agent-specific player skill.
            player_agent_kills_mean = float(np.mean(agent_hist)) if agent_hist else float("nan")
            player_agent_n_prior = len(agent_hist)
            # Per-(player, team): mean kills with this team. Captures synergy / role-fit on team.
            player_team_kills_mean = float(np.mean(team_hist)) if team_hist else float("nan")
            player_team_n_prior = len(team_hist)
            # Deltas: how does this map / agent / team rank vs the player's overall average?
            overall_mean = float(np.mean(prior_k)) if prior_k else float("nan")
            player_map_delta = (player_map_kills_mean - overall_mean) if (map_hist and prior_k) else 0.0
            player_agent_delta = (player_agent_kills_mean - overall_mean) if (agent_hist and prior_k) else 0.0
            player_team_delta = (player_team_kills_mean - overall_mean) if (team_hist and prior_k) else 0.0

            pmf_rows.append({
                "match_id": mid,
                "date": r["date"],
                "event": r["event"],
                "patch": patch,
                "map": mp,
                "team": team,
                "opponent": r["opponent"],
                "player": player,
                "agent": r["agent"],
                "agent_role": _agent_role(r["agent"]),
                "elo_pre": elo_pre,
                "opp_elo_pre": opp_elo_pre,
                "elo_diff_pre": elo_pre - opp_elo_pre,
                "win_prob_elo_pre": win_prob,
                # baseline rolling
                "player_n_maps_prior": p_n_maps[player],
                "player_kills_l10": (float(np.mean(prior_k)) if prior_k else np.nan),
                "player_deaths_l10": (float(np.mean(prior_d)) if prior_d else np.nan),
                "player_acs_l10": (float(np.mean(prior_acs)) if prior_acs else np.nan),
                "player_adr_l10": (float(np.mean(prior_adr)) if prior_adr else np.nan),
                "player_kpr_l10": (
                    float(np.sum(prior_k) / np.sum(prior_rd))
                    if prior_rd and np.sum(prior_rd) > 0 else np.nan
                ),
                # NEW: recency-weighted
                "player_kills_ew": ew_kills,
                "player_acs_ew": ew_acs,
                "player_kills_l3": kills_l3,
                "player_kills_l3_vs_l10": kills_l3_vs_l10,
                # NEW: fatigue/rust
                "days_since_last_map": min(days_since_last, 365),  # cap for sanity
                "maps_in_last_7d": maps_last_7d,
                # NEW: roster
                "maps_with_team": maps_with_team,
                "switched_teams_recently": switched_teams,
                # NEW: patch adaptation
                "days_on_patch": days_on_patch,
                # NEW: teammates
                "teammate_kills_mean": teammate_kills_mean,
                "teammate_acs_mean": teammate_acs_mean,
                "teammate_count_known": teammate_count_known,
                # NEW V4: team comp
                "team_n_duelists": ci["n_duelists"],
                "team_n_initiators": ci["n_initiators"],
                "team_n_controllers": ci["n_controllers"],
                "team_n_sentinels": ci["n_sentinels"],
                "opp_n_duelists": oi["n_duelists"],
                "opp_n_initiators": oi["n_initiators"],
                "opp_n_controllers": oi["n_controllers"],
                "opp_n_sentinels": oi["n_sentinels"],
                "team_comp_n_prior": team_comp_n_prior,
                "team_comp_winrate_prior": team_comp_winrate,
                "opp_comp_n_prior": opp_comp_n_prior,
                "opp_comp_winrate_prior": opp_comp_winrate,
                # Role count of player's slot: how many *others* on team share my role?
                "team_same_role_others": (
                    {"duelist": ci["n_duelists"], "initiator": ci["n_initiators"],
                     "controller": ci["n_controllers"], "sentinel": ci["n_sentinels"]}
                    .get(_agent_role(r["agent"]), 1) - 1
                ),
                # NEW V3: explicit player x context interactions
                "player_map_kills_mean": player_map_kills_mean,
                "player_map_n_prior": player_map_n_prior,
                "player_map_delta": player_map_delta,
                "player_agent_kills_mean": player_agent_kills_mean,
                "player_agent_n_prior": player_agent_n_prior,
                "player_agent_delta": player_agent_delta,
                "player_team_kills_mean": player_team_kills_mean,
                "player_team_n_prior": player_team_n_prior,
                "player_team_delta": player_team_delta,
                # outcome + side info
                "total_rounds": r["total_rounds"],
                "kills": r["kills"],
                "deaths": r["deaths"],
                "won": int(r["won"]),
            })

        # After emitting all rows for this (match, map), advance the per-player state.
        for _, r in g.iterrows():
            player = r["player"]
            row_date = pd.Timestamp(r["date"])
            p_recent_k[player].append(r["kills"])
            p_recent_d[player].append(r["deaths"])
            if not np.isnan(r["acs"]):
                p_recent_acs[player].append(r["acs"])
            if not np.isnan(r["adr"]):
                p_recent_adr[player].append(r["adr"])
            p_recent_rounds[player].append(r["total_rounds"])
            p_n_maps[player] += 1
            p_last_date[player] = row_date
            p_recent_dates[player].append(row_date)
            p_team_history[player].append(r["team"])
            # Update teammate-snapshot caches AFTER this map, not before.
            p_kills_cache[player] = float(np.mean(p_recent_k[player]))
            if p_recent_acs[player]:
                p_acs_cache[player] = float(np.mean(p_recent_acs[player]))
            # Patch first-seen.
            patch = r["patch"] or ""
            if (player, patch) not in p_patch_first_seen:
                p_patch_first_seen[(player, patch)] = row_date
            # Update interaction histories (after emission).
            p_map_kills[(player, r["map"])].append(r["kills"])
            p_agent_kills[(player, r["agent"])].append(r["kills"])
            p_team_kills[(player, r["team"])].append(r["kills"])

        # After all per-row emissions for this (match, map), update the team-comp counters
        # using actual outcomes. Each team-comp tuple gets a play + (maybe) a win.
        for team_name, info in team_comp_info.items():
            key = (team_name, mp, info["comp_tuple"])
            team_map_comp_count[key] += 1
            # Did this team win this map? Look at the first row matching team.
            team_rows = g[g["team"] == team_name]
            if len(team_rows) > 0 and int(team_rows.iloc[0]["won"]) == 1:
                team_map_comp_wins[key] += 1

    pmf = pd.DataFrame(pmf_rows)
    pmf.to_parquet(PMF_OUT, index=False)
    print(f"[features] wrote {len(pmf)} player-map feature rows -> {PMF_OUT}")

    # ---- PLAYER-AWARE TEAM-MAP AUGMENTATION ----
    # For each team-map, aggregate the team's 5 starters' pre-match rolling stats. These
    # features let the match model see "this team's stars are playing" rather than just team Elo.
    team_lineup = (
        pmf.groupby(["match_id", "map", "team"])
        .agg(
            lineup_kills_mean=("player_kills_l10", "mean"),
            lineup_acs_mean=("player_acs_l10", "mean"),
            lineup_known_n=("player_n_maps_prior", lambda s: int((s >= 5).sum())),
            lineup_avg_tenure=("maps_with_team", "mean"),
            lineup_roster_min_tenure=("maps_with_team", "min"),
            lineup_any_switched=("switched_teams_recently", "max"),
        )
        .reset_index()
    )
    team_feat2 = team_feat.merge(team_lineup, on=["match_id", "map", "team"], how="left")
    # Opponent-side aggregates: same data but indexed by opponent.
    opp_lineup = team_lineup.rename(
        columns={
            "team": "opponent",
            "lineup_kills_mean": "opp_lineup_kills_mean",
            "lineup_acs_mean": "opp_lineup_acs_mean",
            "lineup_known_n": "opp_lineup_known_n",
            "lineup_avg_tenure": "opp_lineup_avg_tenure",
            "lineup_roster_min_tenure": "opp_lineup_roster_min_tenure",
            "lineup_any_switched": "opp_lineup_any_switched",
        }
    )
    team_feat2 = team_feat2.merge(opp_lineup, on=["match_id", "map", "opponent"], how="left")
    team_feat2.to_parquet(TM_OUT, index=False)
    print(f"[features] re-wrote {len(team_feat2)} team-map rows w/ lineup features -> {TM_OUT}")
    return team_feat2, pmf


if __name__ == "__main__":
    build()
