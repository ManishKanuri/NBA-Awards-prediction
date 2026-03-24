"""
FastAPI server for the NBA prediction UI. Run:

    uvicorn server:app --reload --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from nba_prediction.archetypes import POSITION_ORDER, fit_predict_archetypes
from nba_prediction.award_model import rank_players_by_model, train_multi_winner_model, train_single_winner_model
from nba_prediction.championship_model import championship_probs_current_season, train_championship_model
from nba_prediction.config import (
    ALL_NBA_FIRST,
    CHAMPIONS_BY_SEASON_END_YEAR,
    DEFAULT_SEASON,
    DPOY_WINNERS,
    MVP_WINNERS,
    ROTY_WINNERS,
)
from nba_prediction.mvp_model import mvp_rankings_current_season, train_mvp_model

STATIC_DIR = Path(__file__).resolve().parent / "static"

_mvp_bundle: dict[str, tuple[Any, list[str], dict] | None] = {"quick": None, "full": None}
_roty_bundle: dict[str, tuple[Any, list[str], dict] | None] = {"quick": None, "full": None}
_dpoy_bundle: dict[str, tuple[Any, list[str], dict] | None] = {"quick": None, "full": None}
_allnba_bundle: dict[str, tuple[Any, list[str], dict] | None] = {"quick": None, "full": None}
_title_bundle: dict[str, tuple[Any, list[str], dict] | None] = {"quick": None, "full": None}


def _df_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", double_precision=4))


def _invalidate_mvp_caches() -> None:
    _mvp_bundle["quick"] = None
    _mvp_bundle["full"] = None


def _invalidate_roty_caches() -> None:
    _roty_bundle["quick"] = None
    _roty_bundle["full"] = None


def _invalidate_dpoy_caches() -> None:
    _dpoy_bundle["quick"] = None
    _dpoy_bundle["full"] = None


def _invalidate_allnba_caches() -> None:
    _allnba_bundle["quick"] = None
    _allnba_bundle["full"] = None


def _invalidate_title_caches() -> None:
    _title_bundle["quick"] = None
    _title_bundle["full"] = None


def _season_choices() -> list[str]:
    keys = sorted(MVP_WINNERS.keys(), reverse=True)
    if DEFAULT_SEASON not in keys:
        keys.insert(0, DEFAULT_SEASON)
    return keys


class ArchetypesBody(BaseModel):
    season: str = Field(default=DEFAULT_SEASON)
    refresh: bool = False
    min_minutes: float = Field(default=12.0, ge=0.0)
    top: int = Field(default=40, ge=5, le=150)


class AwardTrainBody(BaseModel):
    season: str = Field(default=DEFAULT_SEASON)
    refresh: bool = False
    quick_train: bool = True
    top: int = Field(default=15, ge=5, le=50)


class AllNbaBody(BaseModel):
    season: str = Field(default=DEFAULT_SEASON)
    refresh: bool = False
    quick_train: bool = True
    top: int = Field(default=20, ge=5, le=50)


class ChatBody(BaseModel):
    message: str = Field(..., min_length=1, max_length=2500)
    season: str = Field(default=DEFAULT_SEASON)
    refresh: bool = False
    quick_train: bool = True
    top_n: int = Field(default=8, ge=3, le=25)


app = FastAPI(title="NBA Lab", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR)), name="assets")


@app.get("/")
async def root_page():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        raise HTTPException(404, "static/index.html missing")
    return FileResponse(index)


@app.get("/api/meta")
async def meta():
    return {
        "default_season": DEFAULT_SEASON,
        "seasons": _season_choices(),
        "mvp_history_seasons": len(MVP_WINNERS),
        "roty_history_seasons": len(ROTY_WINNERS),
        "dpoy_history_seasons": len(DPOY_WINNERS),
        "all_nba_history_seasons": len(ALL_NBA_FIRST),
        "champion_history_seasons": len(CHAMPIONS_BY_SEASON_END_YEAR),
        "position_order": list(POSITION_ORDER),
    }


def _run_archetypes(body: ArchetypesBody) -> dict[str, Any]:
    df = fit_predict_archetypes(
        body.season,
        n_clusters=5,
        min_minutes=body.min_minutes,
        use_cache=not body.refresh,
    )
    cols = [
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "ARCHETYPE_LABEL",
        "ARCHETYPE_ID",
        "MIN",
        "PTS",
        "AST",
        "REB",
    ]
    cols = [c for c in cols if c in df.columns]
    slim = df[cols].head(body.top)
    counts = df["ARCHETYPE_LABEL"].value_counts().reindex(list(POSITION_ORDER), fill_value=0)
    position_counts = {str(k): int(v) for k, v in counts.items()}
    return {
        "season": body.season,
        "rows": _df_records(slim),
        "total_players_clustered": int(len(df)),
        "position_counts": position_counts,
    }


def _run_mvp(body: AwardTrainBody) -> dict[str, Any]:
    use_cache = not body.refresh
    key = "quick" if body.quick_train else "full"
    if body.refresh:
        _invalidate_mvp_caches()
    if _mvp_bundle[key] is None:
        seasons = list(MVP_WINNERS.keys())
        if body.quick_train:
            seasons = seasons[-6:]
        clf, feats, metrics = train_mvp_model(seasons=seasons, use_cache=use_cache)
        _mvp_bundle[key] = (clf, feats, metrics)
    else:
        clf, feats, metrics = _mvp_bundle[key]
    rank = mvp_rankings_current_season(
        body.season, clf, feats, use_cache=use_cache, top_n=body.top
    )
    return {
        "season": body.season,
        "metrics": metrics,
        "quick_train": body.quick_train,
        "rows": _df_records(rank),
        "prob_key": "MVP_PROB",
    }


def _run_roty(body: AwardTrainBody) -> dict[str, Any]:
    use_cache = not body.refresh
    key = "quick" if body.quick_train else "full"
    if body.refresh:
        _invalidate_roty_caches()
    if _roty_bundle[key] is None:
        seasons = list(ROTY_WINNERS.keys())
        if body.quick_train:
            seasons = seasons[-6:]
        clf, feats, metrics = train_single_winner_model(
            ROTY_WINNERS, seasons=seasons, min_minutes=12.0, use_cache=use_cache
        )
        _roty_bundle[key] = (clf, feats, metrics)
    else:
        clf, feats, metrics = _roty_bundle[key]

    rank = rank_players_by_model(
        body.season,
        clf,
        feats,
        "ROTY_PROB",
        min_minutes=12.0,
        use_cache=use_cache,
        top_n=body.top,
    )
    return {
        "season": body.season,
        "metrics": metrics,
        "quick_train": body.quick_train,
        "rows": _df_records(rank),
        "prob_key": "ROTY_PROB",
    }


def _run_dpoy(body: AwardTrainBody) -> dict[str, Any]:
    use_cache = not body.refresh
    key = "quick" if body.quick_train else "full"
    if body.refresh:
        _invalidate_dpoy_caches()
    if _dpoy_bundle[key] is None:
        seasons = list(DPOY_WINNERS.keys())
        if body.quick_train:
            seasons = seasons[-6:]
        clf, feats, metrics = train_single_winner_model(
            DPOY_WINNERS, seasons=seasons, min_minutes=15.0, use_cache=use_cache
        )
        _dpoy_bundle[key] = (clf, feats, metrics)
    else:
        clf, feats, metrics = _dpoy_bundle[key]

    rank = rank_players_by_model(
        body.season,
        clf,
        feats,
        "DPOY_PROB",
        min_minutes=15.0,
        use_cache=use_cache,
        top_n=body.top,
    )
    return {
        "season": body.season,
        "metrics": metrics,
        "quick_train": body.quick_train,
        "rows": _df_records(rank),
        "prob_key": "DPOY_PROB",
    }


def _run_allnba(body: AllNbaBody) -> dict[str, Any]:
    use_cache = not body.refresh
    key = "quick" if body.quick_train else "full"
    if body.refresh:
        _invalidate_allnba_caches()
    if _allnba_bundle[key] is None:
        seasons = list(ALL_NBA_FIRST.keys())
        if body.quick_train:
            seasons = seasons[-8:]
        clf, feats, metrics = train_multi_winner_model(
            ALL_NBA_FIRST, seasons=seasons, min_minutes=18.0, use_cache=use_cache
        )
        _allnba_bundle[key] = (clf, feats, metrics)
    else:
        clf, feats, metrics = _allnba_bundle[key]

    rank = rank_players_by_model(
        body.season,
        clf,
        feats,
        "FIRST_TEAM_PROB",
        min_minutes=18.0,
        use_cache=use_cache,
        top_n=body.top,
    )
    return {
        "season": body.season,
        "metrics": metrics,
        "quick_train": body.quick_train,
        "rows": _df_records(rank),
        "prob_key": "FIRST_TEAM_PROB",
    }


def _run_title(body: AwardTrainBody) -> dict[str, Any]:
    use_cache = not body.refresh
    key = "quick" if body.quick_train else "full"
    if body.refresh:
        _invalidate_title_caches()

    if _title_bundle[key] is None:
        years = sorted(CHAMPIONS_BY_SEASON_END_YEAR.keys())
        if body.quick_train:
            years = years[-8:]
        clf, feats, metrics = train_championship_model(end_years=years, use_cache=use_cache)
        _title_bundle[key] = (clf, feats, metrics)
    else:
        clf, feats, metrics = _title_bundle[key]

    rank = championship_probs_current_season(
        body.season, clf, feats, use_cache=use_cache, top_n=body.top
    )
    out = rank.copy()
    if "TEAM_NAME" in out.columns:
        out["TEAM_NAME"] = out["TEAM_NAME"].astype(str)
    return {
        "season": body.season,
        "metrics": metrics,
        "quick_train": body.quick_train,
        "rows": _df_records(out),
        "prob_key": "TITLE_PROB",
    }


def _detect_chat_intents(message: str) -> list[str]:
    t = message.lower().strip()
    if re.search(r"\b(everything|all of it|full rundown|summarize all|all awards|give me all)\b", t):
        return ["mvp", "roty", "dpoy", "allnba", "title"]
    intents: list[str] = []
    checks: list[tuple[str, str]] = [
        ("mvp", r"\b(mvp|most valuable player)\b"),
        ("roty", r"\b(roty|rookie of the year|\brookie\b)"),
        ("dpoy", r"\b(dpoy|defensive player of the year)\b|\bdefensive player\b"),
        ("allnba", r"\b(all-nba|all nba|first team all|first-team all)\b"),
        (
            "title",
            r"\b(championship|champ\b|win the finals?|win it all|the chip|title\b|who wins the ring)\b",
        ),
        ("archetypes", r"\b(archetype|position cluster|playstyle|role cluster|who plays like)\b"),
    ]
    for name, pat in checks:
        if re.search(pat, t):
            intents.append(name)
    return intents


def _chat_help(season: str) -> str:
    return (
        f"I can run the **NBA Lab** models for **{season}** and summarize what they favor.\n\n"
        "Try asking, for example:\n"
        "• Who will win **MVP**?\n"
        "• Who will be **Rookie of the Year**?\n"
        "• Who will win **DPOY**?\n"
        "• Who will make **First Team All-NBA**?\n"
        "• Who will win the **championship**?\n"
        "• Say **everything** for a compact rundown of MVP, ROTY, DPOY, All-NBA 1st, and title scores.\n\n"
        "Outputs are **model scores** from past winners/patterns — not official NBA or betting lines."
    )


def _fmt_player_block(rows: list[dict[str, Any]], prob_key: str, n: int) -> str:
    if not rows:
        return "No rows returned.\n"
    lines: list[str] = []
    for i, r in enumerate(rows[:n]):
        try:
            s = float(r.get(prob_key, 0))
            snippet = f"{s:.4f}"
        except (TypeError, ValueError):
            snippet = "—"
        team = r.get("TEAM_ABBREVIATION", "—")
        lines.append(f"{i + 1}. **{r.get('PLAYER_NAME', '?')}** ({team}) — score {snippet}")
    return "\n".join(lines) + "\n"


def _fmt_team_block(rows: list[dict[str, Any]], prob_key: str, n: int) -> str:
    if not rows:
        return "No rows returned.\n"
    lines = []
    for i, r in enumerate(rows[:n]):
        try:
            s = float(r.get(prob_key, 0))
            snippet = f"{s:.4f}"
        except (TypeError, ValueError):
            snippet = "—"
        lines.append(f"{i + 1}. **{r.get('TEAM_NAME', '?')}** — score {snippet}")
    return "\n".join(lines) + "\n"


def _fmt_archetype_summary(d: dict[str, Any]) -> str:
    pc = d.get("position_counts") or {}
    total = d.get("total_players_clustered", 0)
    dist = ", ".join(f"**{k}**: {pc.get(k, 0)}" for k in POSITION_ORDER)
    return f"**{int(total)}** players clustered. Counts: {dist}.\n"


def _run_chat(body: ChatBody) -> dict[str, str]:
    season = body.season
    intents = _detect_chat_intents(body.message)
    if not intents:
        return {"reply": _chat_help(season)}

    award_top = body.top_n
    ab = AwardTrainBody(
        season=season,
        refresh=body.refresh,
        quick_train=body.quick_train,
        top=max(award_top, 12),
    )
    anb = AllNbaBody(
        season=season,
        refresh=body.refresh,
        quick_train=body.quick_train,
        top=max(award_top, 12),
    )
    arch_body = ArchetypesBody(
        season=season, refresh=body.refresh, min_minutes=12.0, top=15
    )

    chunks: list[str] = [f"**{season}** — model summary (not official picks):\n"]

    for intent in intents:
        if intent == "mvp":
            d = _run_mvp(ab)
            chunks.append("### MVP (proxy)\n")
            chunks.append(_fmt_player_block(d["rows"], "MVP_PROB", award_top))
        elif intent == "roty":
            d = _run_roty(ab)
            chunks.append("### Rookie of the Year (proxy)\n")
            chunks.append(_fmt_player_block(d["rows"], "ROTY_PROB", award_top))
        elif intent == "dpoy":
            d = _run_dpoy(ab)
            chunks.append("### Defensive Player of the Year (proxy)\n")
            chunks.append(_fmt_player_block(d["rows"], "DPOY_PROB", award_top))
        elif intent == "allnba":
            d = _run_allnba(anb)
            chunks.append("### First Team All-NBA (proxy)\n")
            chunks.append(_fmt_player_block(d["rows"], "FIRST_TEAM_PROB", award_top))
        elif intent == "title":
            d = _run_title(ab)
            chunks.append("### Championship / title (regular-season team proxy)\n")
            chunks.append(_fmt_team_block(d["rows"], "TITLE_PROB", min(award_top, 6)))
        elif intent == "archetypes":
            d = _run_archetypes(arch_body)
            chunks.append("### Position-style clusters\n")
            chunks.append(_fmt_archetype_summary(d))

    chunks.append(
        "\n_Use **Quick train** and **Season** in the header to change speed and year._"
    )
    return {"reply": "\n".join(chunks)}


@app.post("/api/chat")
async def api_chat(body: ChatBody):
    try:
        return await asyncio.to_thread(_run_chat, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/archetypes")
async def api_archetypes(body: ArchetypesBody):
    try:
        return await asyncio.to_thread(_run_archetypes, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/mvp")
async def api_mvp(body: AwardTrainBody):
    try:
        return await asyncio.to_thread(_run_mvp, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/roty")
async def api_roty(body: AwardTrainBody):
    try:
        return await asyncio.to_thread(_run_roty, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/dpoy")
async def api_dpoy(body: AwardTrainBody):
    try:
        return await asyncio.to_thread(_run_dpoy, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/allnba")
async def api_allnba(body: AllNbaBody):
    try:
        return await asyncio.to_thread(_run_allnba, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e


@app.post("/api/title")
async def api_title(body: AwardTrainBody):
    try:
        return await asyncio.to_thread(_run_title, body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, detail=str(e)) from e
