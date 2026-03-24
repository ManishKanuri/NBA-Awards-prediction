# NBA Lab

**NBA Lab** is a Python project that pulls statistics from the NBA Stats API (via [`nba-api`](https://github.com/swar/nba_api)), builds simple machine-learning views of players and teams, and exposes them through a **command-line interface** and a **local web app** with an assistant-style chat. It is built and maintained by **Manish Kanuri**.

This is an **exploratory / educational** tool. Model outputs are **not** official NBA predictions, media voting forecasts, or betting advice.

## Features

- **Position-style clusters** (PG, SG, SF, PF, C) from k-means on merged per-game and advanced player stats.
- **Award-style proxies** trained on historical labels: MVP, Rookie of the Year (ROTY), Defensive Player of the Year (DPOY), and First Team All-NBA (five players per season).
- **Championship proxy** at the team level from regular-season advanced stats vs past champions.
- **Web UI** (`server.py`): tabs for each model, NBA-themed layout, and a **chat endpoint** that runs the same pipelines from natural questions (e.g. “Who will win MVP?”).
- **Disk cache** for API responses under `data/cache/` (ignored by git; recreated on demand).

## Requirements

- Python **3.9+** (3.10+ recommended)
- Network access to `stats.nba.com` (the upstream API may rate-limit or time out; retries are built in)

## Setup

```bash
cd Experiment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Command-line usage

Shared options (on each subcommand): `--season 2024-25`, `--refresh` to bypass disk cache.

```bash
python main.py collect --season 2024-25
python main.py archetypes --season 2024-25
python main.py mvp --season 2024-25
python main.py mvp --quick --season 2023-24
python main.py title --season 2024-25
python main.py all --season 2024-25 --quick
```

Subcommands: `collect`, `archetypes`, `mvp`, `title`, `all`.

## Web app

```bash
source .venv/bin/activate
uvicorn server:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in a browser. Use the **Season** control and optional **Quick train** / **Refresh API cache** before running tabs or the assistant.

API docs (FastAPI): **http://127.0.0.1:8000/docs**

### Assistant chat

The UI posts to **`POST /api/chat`** with a `message` and the same `season` / training flags. Example intents: MVP, ROTY, DPOY, All-NBA first team, championship/title, or “everything” for a combined summary.

## Project layout

| Path | Purpose |
|------|--------|
| `nba_prediction/` | Core package: data loading, features, archetypes, award models, MVP/title logic, `config.py` with historical award lists |
| `main.py` | CLI entry point |
| `server.py` | FastAPI app + static UI + `/api/*` routes |
| `static/` | Frontend (`index.html`, `styles.css`, `app.js`) |
| `requirements.txt` | Python dependencies |

## License / attribution

- **Data:** NBA Statistics (stats.nba.com) via `nba_api`.
- Use this project responsibly; respect NBA and `nba_api` terms of use.

## Author

**Manish Kanuri** — NBA Lab.
