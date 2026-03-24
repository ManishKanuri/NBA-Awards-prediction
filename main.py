#!/usr/bin/env python3
"""
CLI for NBA data collection, player archetypes (clustering), MVP ranking, and title odds proxy.

Uses stats.nba.com via nba_api. Outputs are probabilistic / exploratory, not betting advice.
"""

from __future__ import annotations

import argparse
import sys

from nba_prediction.archetypes import fit_predict_archetypes
from nba_prediction.championship_model import championship_probs_current_season, train_championship_model
from nba_prediction.config import DEFAULT_SEASON, MVP_WINNERS
from nba_prediction.data_loader import fetch_player_stats_season, fetch_team_advanced_season
from nba_prediction.mvp_model import mvp_rankings_current_season, train_mvp_model


def cmd_collect(args: argparse.Namespace) -> None:
    fetch_player_stats_season(args.season, use_cache=not args.refresh)
    fetch_team_advanced_season(args.season, use_cache=not args.refresh)
    print(f"Cached player + team tables for {args.season} under data/cache/.")


def cmd_archetypes(args: argparse.Namespace) -> None:
    df = fit_predict_archetypes(
        args.season,
        n_clusters=args.clusters,
        min_minutes=args.min_minutes,
        use_cache=not args.refresh,
    )
    cols = ["PLAYER_NAME", "TEAM_ABBREVIATION", "ARCHETYPE_LABEL", "ARCHETYPE_ID", "MIN", "PTS", "AST", "REB"]
    cols = [c for c in cols if c in df.columns]
    print(df[cols].head(args.top).to_string(index=False))


def cmd_mvp(args: argparse.Namespace) -> None:
    seasons = list(MVP_WINNERS.keys())
    if args.quick:
        seasons = seasons[-6:]
    clf, feats, metrics = train_mvp_model(seasons=seasons, use_cache=not args.refresh)
    print("Backtest (leave-one-season-out, did highest MVP_PROB row = actual MVP?):")
    print(metrics)
    rank = mvp_rankings_current_season(
        args.season, clf, feats, use_cache=not args.refresh, top_n=args.top
    )
    print(f"\nTop {args.top} MVP_PROB for {args.season}:")
    print(rank.to_string(index=False))


def cmd_title(args: argparse.Namespace) -> None:
    from nba_prediction.config import CHAMPIONS_BY_SEASON_END_YEAR

    years = sorted(CHAMPIONS_BY_SEASON_END_YEAR.keys())
    if args.quick:
        years = years[-8:]
    clf, feats, metrics = train_championship_model(end_years=years, use_cache=not args.refresh)
    print("Backtest (leave-one-season-out, did highest TITLE_PROB team = champion?):")
    print(metrics)
    rank = championship_probs_current_season(args.season, clf, feats, use_cache=not args.refresh, top_n=args.top)
    print(f"\nTop {args.top} TITLE_PROB for {args.season} (regular-season stats only):")
    print(rank.to_string(index=False))


def cmd_all(args: argparse.Namespace) -> None:
    cmd_collect(args)
    cmd_archetypes(args)
    cmd_mvp(args)
    cmd_title(args)


def main() -> None:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--season", default=DEFAULT_SEASON, help="NBA season string, e.g. 2024-25")
    parent.add_argument("--refresh", action="store_true", help="Ignore disk cache and refetch from API")

    p = argparse.ArgumentParser(description="NBA stats: archetypes, MVP proxy, title proxy.")
    sub = p.add_subparsers(dest="command", required=True)

    pc = sub.add_parser("collect", parents=[parent], help="Download and cache raw league tables")
    pc.set_defaults(func=cmd_collect)

    pa = sub.add_parser("archetypes", parents=[parent], help="K-means player roles from base+advanced stats")
    pa.add_argument("--clusters", type=int, default=5)
    pa.add_argument("--min-minutes", type=float, default=12.0)
    pa.add_argument("--top", type=int, default=25)
    pa.set_defaults(func=cmd_archetypes)

    pm = sub.add_parser("mvp", parents=[parent], help="Train MVP model on past winners; rank current season")
    pm.add_argument("--quick", action="store_true", help="Train on fewer past seasons (faster)")
    pm.add_argument("--top", type=int, default=15)
    pm.set_defaults(func=cmd_mvp)

    pt = sub.add_parser("title", parents=[parent], help="Train champion model on past champs; rank current teams")
    pt.add_argument("--quick", action="store_true", help="Train on fewer past seasons")
    pt.add_argument("--top", type=int, default=10)
    pt.set_defaults(func=cmd_title)

    pall = sub.add_parser("all", parents=[parent], help="Run collect, archetypes, mvp, title")
    pall.add_argument("--clusters", type=int, default=5)
    pall.add_argument("--min-minutes", type=float, default=12.0)
    pall.add_argument("--quick", action="store_true")
    pall.add_argument("--top", type=int, default=12)
    pall.set_defaults(func=cmd_all)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
