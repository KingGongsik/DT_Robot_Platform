#!/usr/bin/env bash
# 웹 서버만 켜기 (http://localhost:8000) — 더블클릭(안 되면 오른쪽 클릭 → "프로그램으로 실행")
exec bash "$(dirname "$(readlink -f "$0")")/scripts/web.sh" server
