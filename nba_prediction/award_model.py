"""Generic single-winner (MVP-style) and multi-winner (All-NBA First) player award models."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import LeaveOneGroupOut

from .data_loader import fetch_player_advanced_season, fetch_player_stats_season
from .features import find_mvp_row_index, merge_player_base_advanced, player_feature_matrix


def _label_row_from_names(sub: pd.DataFrame, names: list[str]) -> np.ndarray:
    s = sub.reset_index(drop=True)
    y = np.zeros(len(s), dtype=np.int8)
    for nm in names:
        idx = find_mvp_row_index(s, nm)
        if idx is not None and 0 <= idx < len(y):
            y[idx] = 1
    return y


def _label_single(sub: pd.DataFrame, name: str) -> np.ndarray:
    return _label_row_from_names(sub, [name])


def build_single_winner_training_frame(
    winners: dict[str, str],
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    seasons = seasons or list(winners.keys())
    chunks: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    g_parts: list[str] = []

    for i, sk in enumerate(seasons):
        if sk not in winners:
            continue
        if i:
            time.sleep(0.8)
        base = fetch_player_stats_season(sk, use_cache=use_cache, per_mode="PerGame")
        adv = fetch_player_advanced_season(sk, use_cache=use_cache)
        merged = merge_player_base_advanced(base, adv)
        X, _, row_idx = player_feature_matrix(merged, min_minutes=min_minutes)
        sub = merged.loc[row_idx].copy()
        sub["_season"] = sk
        y = _label_single(sub, winners[sk])
        chunks.append(sub)
        y_parts.append(y)
        g_parts.extend([sk] * len(sub))

    full = pd.concat(chunks, ignore_index=True)
    y = np.concatenate(y_parts)
    groups = np.array(g_parts)
    X, feat_names, row_idx = player_feature_matrix(full, min_minutes=0.0)
    y = y[row_idx.to_numpy()]
    groups = groups[row_idx.to_numpy()]
    full = full.loc[row_idx].reset_index(drop=True)
    return full, y, groups, feat_names


def train_single_winner_model(
    winners: dict[str, str],
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
) -> tuple[HistGradientBoostingClassifier, list[str], dict]:
    full, y, groups, feat_names = build_single_winner_training_frame(
        winners, seasons=seasons, min_minutes=min_minutes, use_cache=use_cache
    )
    X = full[feat_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    clf = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.06,
        max_iter=200,
        random_state=42,
        class_weight="balanced",
    )
    logo = LeaveOneGroupOut()
    hits = 0
    total = 0
    for train_idx, test_idx in logo.split(X, y, groups):
        clf.fit(X.iloc[train_idx], y[train_idx])
        proba = clf.predict_proba(X.iloc[test_idx])[:, 1]
        test_y = y[test_idx]
        test_g = groups[test_idx]
        for season in np.unique(test_g):
            m = test_g == season
            if not m.any():
                continue
            local_p = proba[m]
            local_y = test_y[m]
            best = int(np.argmax(local_p))
            total += 1
            if local_y[best] == 1:
                hits += 1

    clf.fit(X, y)
    metrics = {"logo_top1_accuracy": hits / total if total else 0.0, "seasons_evaluated": total}
    return clf, feat_names, metrics


def build_multi_winner_training_frame(
    winners: dict[str, list[str]],
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, list[str]]:
    seasons = seasons or list(winners.keys())
    chunks: list[pd.DataFrame] = []
    y_parts: list[np.ndarray] = []
    g_parts: list[str] = []

    for i, sk in enumerate(seasons):
        if sk not in winners:
            continue
        if i:
            time.sleep(0.8)
        base = fetch_player_stats_season(sk, use_cache=use_cache, per_mode="PerGame")
        adv = fetch_player_advanced_season(sk, use_cache=use_cache)
        merged = merge_player_base_advanced(base, adv)
        X, _, row_idx = player_feature_matrix(merged, min_minutes=min_minutes)
        sub = merged.loc[row_idx].copy()
        sub["_season"] = sk
        y = _label_row_from_names(sub, winners[sk])
        chunks.append(sub)
        y_parts.append(y)
        g_parts.extend([sk] * len(sub))

    full = pd.concat(chunks, ignore_index=True)
    y = np.concatenate(y_parts)
    groups = np.array(g_parts)
    X, feat_names, row_idx = player_feature_matrix(full, min_minutes=0.0)
    y = y[row_idx.to_numpy()]
    groups = groups[row_idx.to_numpy()]
    full = full.loc[row_idx].reset_index(drop=True)
    return full, y, groups, feat_names


def train_multi_winner_model(
    winners: dict[str, list[str]],
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
    top_k_check: int = 25,
) -> tuple[HistGradientBoostingClassifier, list[str], dict]:
    full, y, groups, feat_names = build_multi_winner_training_frame(
        winners, seasons=seasons, min_minutes=min_minutes, use_cache=use_cache
    )
    X = full[feat_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    clf = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.06,
        max_iter=220,
        random_state=42,
        class_weight="balanced",
    )
    logo = LeaveOneGroupOut()
    cov_sum = 0.0
    cov_n = 0
    for train_idx, test_idx in logo.split(X, y, groups):
        clf.fit(X.iloc[train_idx], y[train_idx])
        proba = clf.predict_proba(X.iloc[test_idx])[:, 1]
        test_y = y[test_idx]
        test_g = groups[test_idx]
        for season in np.unique(test_g):
            m = test_g == season
            if not m.any():
                continue
            ly = test_y[m]
            n_true = int(ly.sum())
            if n_true == 0:
                continue
            local_p = proba[m]
            order = np.argsort(local_p)[::-1][:top_k_check]
            true_idx = np.where(ly == 1)[0]
            found = len(set(order.tolist()) & set(true_idx.tolist()))
            cov_sum += found / n_true
            cov_n += 1

    clf.fit(X, y)
    metrics = {
        f"logo_avg_recall_at_{top_k_check}": cov_sum / cov_n if cov_n else 0.0,
        "seasons_evaluated": cov_n,
    }
    return clf, feat_names, metrics


def rank_players_by_model(
    season: str,
    clf: HistGradientBoostingClassifier,
    feat_names: list[str],
    prob_col: str,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
    top_n: int = 15,
) -> pd.DataFrame:
    base = fetch_player_stats_season(season, use_cache=use_cache, per_mode="PerGame")
    adv = fetch_player_advanced_season(season, use_cache=use_cache)
    merged = merge_player_base_advanced(base, adv)
    X, _, row_idx = player_feature_matrix(merged, min_minutes=min_minutes)
    for c in feat_names:
        if c not in X.columns:
            X[c] = 0.0
    X = X[feat_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    p = clf.predict_proba(X)[:, 1]
    sub = merged.loc[row_idx, ["PLAYER_NAME", "TEAM_ABBREVIATION", "MIN", "PTS", "AST", "REB"]].copy()
    sub[prob_col] = p
    return sub.sort_values(prob_col, ascending=False).head(top_n)
