"""Demo CLI for match + player-kill predictions.

Examples:
  python scripts/06_predict_demo.py match --teams "LOUD" "Sentinels" --map Haven
  python scripts/06_predict_demo.py kills --player "Less" --agent killjoy \
    --team "LOUD" --opponent "Sentinels" --map Haven --line 16.5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.predict import predict_match, predict_kills, predict_series_kills


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("match", help="Predict match (per-map) outcome.")
    pm.add_argument("--teams", nargs=2, required=True, metavar=("TEAM_A", "TEAM_B"))
    pm.add_argument("--map", required=True)
    pm.add_argument("--patch", default=None)
    pm.add_argument("--use-gbm", action="store_true", help="Use GBM instead of pure Elo")

    pk = sub.add_parser("kills", help="Predict a single player's kill prop.")
    pk.add_argument("--player", required=True)
    pk.add_argument("--agent", required=True)
    pk.add_argument("--team", required=True)
    pk.add_argument("--opponent", required=True)
    pk.add_argument("--map", required=True)
    pk.add_argument("--line", type=float, default=None,
                    help="PrizePicks-style over/under line (e.g. 16.5).")
    pk.add_argument("--expected-rounds", type=int, default=23)
    pk.add_argument("--patch", default=None)

    # Series-level: maps 1-2 combined kills with no map/agent input.
    ps = sub.add_parser("series", help="Predict maps 1-2 combined kills for a player.")
    ps.add_argument("--player", required=True)
    ps.add_argument("--team", required=True)
    ps.add_argument("--opponent", required=True)
    ps.add_argument("--n-maps-in-match", type=int, default=3, help="3 for bo3, 5 for bo5")
    ps.add_argument("--line", type=float, default=None)

    args = ap.parse_args()
    if args.cmd == "match":
        out = predict_match(args.teams[0], args.teams[1], args.map,
                            patch=args.patch, use_gbm=args.use_gbm)
    elif args.cmd == "kills":
        out = predict_kills(args.player, args.agent, args.map,
                            args.team, args.opponent,
                            expected_rounds=args.expected_rounds,
                            line=args.line, patch=args.patch)
    elif args.cmd == "series":
        out = predict_series_kills(args.player, args.team, args.opponent,
                                   n_maps_in_match=args.n_maps_in_match, line=args.line)
    else:
        raise SystemExit(f"unknown command: {args.cmd}")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
