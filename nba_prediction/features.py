"""Feature selection and table joins for modeling."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _norm_name(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"[^a-z\s]", "", s)
    return " ".join(s.split())


def merge_player_base_advanced(base: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    """Join regular PerGame base with Advanced (same season)."""
    id_col = "PLAYER_ID"
    drop_dup_cols = {"PLAYER_NAME", "NICKNAME", "TEAM_ID", "TEAM_ABBREVIATION", "AGE", "GP"}
    adv_cols = [c for c in adv.columns if c not in drop_dup_cols or c == id_col]
    adv_trim = adv[[c for c in adv_cols if c in adv.columns]].copy()
    merged = base.merge(adv_trim, on=id_col, how="left", suffixes=("", "_adv"))
    # Drop duplicated column names if any
    merged = merged.loc[:, ~merged.columns.duplicated()]
    return merged


def player_feature_matrix(
    df: pd.DataFrame, min_minutes: float = 15.0
) -> tuple[pd.DataFrame, list[str], pd.Index]:
    """
    Numeric features for ML; returns (X, feature_names, row index into input df).
    """
    work = df.copy()
    if "MIN" in work.columns:
        work["MIN"] = pd.to_numeric(work["MIN"], errors="coerce").fillna(0.0)
        work = work[work["MIN"] >= min_minutes]

    exclude = {
        "PLAYER_ID",
        "PLAYER_NAME",
        "NICKNAME",
        "TEAM_ID",
        "TEAM_ABBREVIATION",
        "TEAM_NAME",
        "AGE",
        "GP",
        "W",
        "L",
        "MIN",
        "CFID",
        "CFPARAMS",
        "Unnamed: 0",
    }
    num_cols: list[str] = []
    for c in work.columns:
        if c in exclude:
            continue
        if work[c].dtype == object:
            continue
        num_cols.append(c)

    X = work[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X, num_cols, work.index


def find_mvp_row_index(df: pd.DataFrame, mvp_display_name: str) -> int | None:
    """Return row index of best name match to MVP string."""
    from rapidfuzz import fuzz, process

    names = df["PLAYER_NAME"].astype(str).tolist()
    target = _norm_name(mvp_display_name)
    best = process.extractOne(target, [_norm_name(n) for n in names], scorer=fuzz.token_sort_ratio)
    if best is None:
        return None
    _, score, idx = best
    if score < 75:
        return None
    return int(idx)
