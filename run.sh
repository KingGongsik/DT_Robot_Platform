#!/usr/bin/env bash
# DT_Robot_Platform 웹 서버 켜기 → 브라우저에서 http://localhost:8000
# 처음 한 번: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && bash scripts/fetch_assets.sh
cd "$(dirname "$0")"
PORT="${PORT:-8000}"
exec .venv/bin/uvicorn app.server:app --host "${HOST:-127.0.0.1}" --port "$PORT"
