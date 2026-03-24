"""MVP likelihood from historical winners + regular-season player features."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .award_model import rank_players_by_model, train_single_winner_model
from .config import MVP_WINNERS


def build_mvp_training_frame(
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
):
    from .award_model import build_single_winner_training_frame

    return build_single_winner_training_frame(
        MVP_WINNERS, seasons=seasons, min_minutes=min_minutes, use_cache=use_cache
    )


def train_mvp_model(
    seasons: list[str] | None = None,
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
) -> tuple[HistGradientBoostingClassifier, list[str], dict]:
    clf, feats, metrics = train_single_winner_model(
        MVP_WINNERS, seasons=seasons, min_minutes=min_minutes, use_cache=use_cache
    )
    # keep legacy metric key for CLI / docs
    if "logo_top1_accuracy" in metrics:
        metrics = {
            "logo_top1_mvp_accuracy": metrics["logo_top1_accuracy"],
            "seasons_evaluated": metrics["seasons_evaluated"],
        }
    return clf, feats, metrics


def mvp_rankings_current_season(
    season: str,
    clf: HistGradientBoostingClassifier,
    feat_names: list[str],
    *,
    min_minutes: float = 20.0,
    use_cache: bool = True,
    top_n: int = 15,
) -> pd.DataFrame:
    return rank_players_by_model(
        season,
        clf,
        feat_names,
        "MVP_PROB",
        min_minutes=min_minutes,
        use_cache=use_cache,
        top_n=top_n,
    )
