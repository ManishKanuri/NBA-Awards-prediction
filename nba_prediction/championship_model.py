"""Regular-season team strength -> championship likelihood (historical labels)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import LeaveOneGroupOut

from .config import CHAMPIONS_BY_SEASON_END_YEAR
from .data_loader import fetch_team_advanced_season, static_team_index


def end_year_to_season_label(end_year: int) -> str:
    """Finals year 2024 -> regular season '2023-24'."""
    return f"{end_year - 1}-{(end_year % 100):02d}"


def build_championship_training(
    end_years: list[int] | None = None,
    *,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    end_years = sorted(end_years or list(CHAMPIONS_BY_SEASON_END_YEAR.keys()))
    teams_meta = static_team_index()
    abbr_to_id = dict(zip(teams_meta["abbreviation"], teams_meta["id"]))

    chunks: list[pd.DataFrame] = []
    y_list: list[int] = []
    g_list: list[int] = []

    for i, ey in enumerate(end_years):
        if ey not in CHAMPIONS_BY_SEASON_END_YEAR:
            continue
        if i:
            time.sleep(1.0)
        season = end_year_to_season_label(ey)
        df = fetch_team_advanced_season(season, use_cache=use_cache)
        champ = CHAMPIONS_BY_SEASON_END_YEAR[ey]
        tid = abbr_to_id.get(champ)
        sub = df.copy()
        sub["_end_year"] = ey
        label = (sub["TEAM_ID"] == tid).astype(np.int8).values
        chunks.append(sub)
        y_list.extend(label.tolist())
        g_list.extend([ey] * len(sub))

    full = pd.concat(chunks, ignore_index=True)
    y = np.array(y_list, dtype=np.int8)
    groups = np.array(g_list)

    exclude = {
        "TEAM_ID",
        "TEAM_NAME",
        "CFID",
        "CFPARAMS",
        "Unnamed: 0",
        "_end_year",
    }
    feat_cols = [c for c in full.columns if c not in exclude and full[c].dtype != object]
    X = full[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return full, y, groups, feat_cols


def train_championship_model(
    end_years: list[int] | None = None,
    *,
    use_cache: bool = True,
) -> tuple[HistGradientBoostingClassifier, list[str], dict]:
    full, y, groups, feat_cols = build_championship_training(end_years=end_years, use_cache=use_cache)
    X = full[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.08,
        max_iter=180,
        random_state=42,
        class_weight="balanced",
    )
    logo = LeaveOneGroupOut()
    hits = 0
    total = 0
    for train_idx, test_idx in logo.split(X, y, groups):
        clf.fit(X.iloc[train_idx], y[train_idx])
        proba = clf.predict_proba(X.iloc[test_idx])[:, 1]
        test_df = full.iloc[test_idx]
        test_y = y[test_idx]
        test_g = groups[test_idx]
        for ey in np.unique(test_g):
            m = test_g == ey
            if not m.any():
                continue
            best = np.argmax(proba[m])
            total += 1
            if test_y[m][best] == 1:
                hits += 1

    clf.fit(X, y)
    metrics = {"logo_top1_champion_accuracy": hits / total if total else 0.0, "seasons_evaluated": total}
    return clf, feat_cols, metrics


def championship_probs_current_season(
    season: str,
    clf: HistGradientBoostingClassifier,
    feat_cols: list[str],
    *,
    use_cache: bool = True,
    top_n: int = 10,
) -> pd.DataFrame:
    df = fetch_team_advanced_season(season, use_cache=use_cache)
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    p = clf.predict_proba(X)[:, 1]
    out = df[["TEAM_NAME", "TEAM_ID"]].copy()
    out["TITLE_PROB"] = p
    return out.sort_values("TITLE_PROB", ascending=False).head(top_n)
