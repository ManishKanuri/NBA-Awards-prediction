"""Fetch and cache NBA stats via nba_api (stats.nba.com)."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguedashplayerstats, leaguedashteamstats
from nba_api.stats.static import players as static_players
from nba_api.stats.static import teams as static_teams

from .config import CACHE_DIR, DATA_DIR

# Polite delay between API calls (stats.nba.com rate-limits aggressively).
_DELAY_S = 0.7
_MAX_ATTEMPTS = 5


def _call_with_retry(fetch_fn):
    """Retry transient timeouts from stats.nba.com."""
    last_err: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            time.sleep(_DELAY_S)
            return fetch_fn()
        except Exception as e:  # noqa: BLE001 — nba_api may raise various HTTP errors
            last_err = e
            time.sleep(min(30.0, 2.0**attempt))
    assert last_err is not None
    raise last_err


def _ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.csv.gz"


def _maybe_load_cache(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path, compression="gzip", low_memory=False)
    return None


def _save_cache(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False, compression="gzip")


def fetch_player_stats_season(
    season: str = "2024-25",
    *,
    use_cache: bool = True,
    per_mode: str = "PerGame",
) -> pd.DataFrame:
    """
    League-wide player stats for one regular season.
    per_mode: PerGame, Totals, Per36, Per100Possessions
    """
    _ensure_dirs()
    key = f"players_{season.replace('-', '_')}_{per_mode}"
    path = _cache_path(key)
    if use_cache:
        cached = _maybe_load_cache(path)
        if cached is not None:
            return cached

    def _fetch():
        ep = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            season_type_all_star="Regular Season",
            per_mode_detailed=per_mode,
            timeout=120,
        )
        return ep.get_data_frames()[0]

    df = _call_with_retry(_fetch)
    _save_cache(df, path)
    return df


def fetch_player_advanced_season(season: str = "2024-25", *, use_cache: bool = True) -> pd.DataFrame:
    """Advanced box (PACE, usage-like columns vary by endpoint)."""
    _ensure_dirs()
    key = f"players_adv_{season.replace('-', '_')}"
    path = _cache_path(key)
    if use_cache:
        cached = _maybe_load_cache(path)
        if cached is not None:
            return cached

    def _fetch():
        ep = leaguedashplayerstats.LeagueDashPlayerStats(
            season=season,
            season_type_all_star="Regular Season",
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            timeout=120,
        )
        return ep.get_data_frames()[0]

    df = _call_with_retry(_fetch)
    _save_cache(df, path)
    return df


def fetch_team_advanced_season(season: str = "2024-25", *, use_cache: bool = True) -> pd.DataFrame:
    _ensure_dirs()
    key = f"teams_adv_{season.replace('-', '_')}"
    path = _cache_path(key)
    if use_cache:
        cached = _maybe_load_cache(path)
        if cached is not None:
            return cached

    def _fetch():
        ep = leaguedashteamstats.LeagueDashTeamStats(
            season=season,
            season_type_all_star="Regular Season",
            measure_type_detailed_defense="Advanced",
            per_mode_detailed="PerGame",
            timeout=120,
        )
        return ep.get_data_frames()[0]

    df = _call_with_retry(_fetch)
    _save_cache(df, path)
    return df


def static_player_index() -> pd.DataFrame:
    rows = static_players.get_players()
    return pd.DataFrame(rows)


def static_team_index() -> pd.DataFrame:
    rows = static_teams.get_teams()
    return pd.DataFrame(rows)
