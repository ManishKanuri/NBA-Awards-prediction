"""Player “archetypes” as five traditional roles: PG, SG, SF, PF, C (k-means + centroid rules)."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .data_loader import fetch_player_advanced_season, fetch_player_stats_season
from .features import merge_player_base_advanced, player_feature_matrix

POSITION_ORDER = ("PG", "SG", "SF", "PF", "C")


def _row_val(centers: pd.DataFrame, col: str, i: int) -> float:
    if col not in centers.columns:
        return 0.0
    return float(centers[col].iloc[i])


def _position_labels_from_centers(centers: pd.DataFrame, n: int) -> dict[int, str]:
    """
    Map each cluster id 0..n-1 to PG/SG/SF/PF/C using centroid stats (not league positions).
    Greedy: PG=max assists, C=max interior, SG=max perimeter scoring, PF=next big, SF=remaining.
    """
    idx_list = list(range(n))
    assignments: dict[int, str] = {}
    used: set[int] = set()

    def take_best(score_fn, label: str) -> None:
        best_i: int | None = None
        best_v = -1e18
        for i in idx_list:
            if i in used:
                continue
            v = score_fn(i)
            if v > best_v:
                best_v = v
                best_i = i
        if best_i is not None:
            assignments[best_i] = label
            used.add(best_i)

    take_best(lambda i: _row_val(centers, "AST", i), "PG")
    take_best(lambda i: _row_val(centers, "REB", i) + 2.0 * _row_val(centers, "BLK", i), "C")
    take_best(lambda i: _row_val(centers, "FG3A", i) + 0.35 * _row_val(centers, "PTS", i), "SG")
    take_best(lambda i: _row_val(centers, "REB", i) + 0.45 * _row_val(centers, "BLK", i), "PF")
    for i in idx_list:
        if i not in used:
            assignments[i] = "SF"
    return assignments


def fit_predict_archetypes(
    season: str,
    *,
    n_clusters: int = 5,
    min_minutes: float = 12.0,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    k-means (default 5) on numeric player features; label clusters as PG/SG/SF/PF/C.
    Labels reflect cluster shapes, not official NBA position designations.
    """
    if n_clusters != 5:
        n_clusters = 5

    base = fetch_player_stats_season(season, use_cache=use_cache, per_mode="PerGame")
    adv = fetch_player_advanced_season(season, use_cache=use_cache)
    merged = merge_player_base_advanced(base, adv)
    X, feat_names, row_idx = player_feature_matrix(merged, min_minutes=min_minutes)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    archetype_id = km.fit_predict(Xs)

    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=feat_names)
    name_per_cluster = _position_labels_from_centers(centers, n_clusters)

    out = merged.loc[row_idx].copy()
    out["ARCHETYPE_ID"] = archetype_id
    out["ARCHETYPE_LABEL"] = [name_per_cluster[a] for a in archetype_id]
    return out.sort_values("MIN", ascending=False)
