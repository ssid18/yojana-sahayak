# Yojana Sahayak

A multilingual (Hindi / Hinglish / English) assistant that helps people find Indian
government schemes they may be eligible for, with every answer cited to the official
source. See [context.md](context.md) for goals, architecture and the plan.

> **Status:** Week 1, step 1 (project skeleton). Only a `/health` endpoint exists so far.

> **Disclaimer:** This is an independent informational tool, not an official government
> service. Always verify eligibility and application details on the official scheme portal.

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 for the project if needed.

```powershell
uv sync                      # create .venv and install dependencies
Copy-Item .env.example .env  # then fill in values (GROQ_API_KEY is needed from step 4)
```

If you use Anaconda, uv may warn that `VIRTUAL_ENV` doesn't match `.venv`. The warning is
harmless: `uv run` always uses the project's `.venv`.

## Run

```powershell
uv run uvicorn app.main:create_app --factory --reload
# then open http://127.0.0.1:8000/health
```

## Test and lint

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Tests never download documents, load embedding models or call external APIs.
