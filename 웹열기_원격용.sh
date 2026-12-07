#!/usr/bin/env bash
# 서버 켜고 GPU 없이 그리는 크롬으로 웹 열기 (원격 접속했을 때) — 더블클릭(안 되면 오른쪽 클릭 → "프로그램으로 실행")
exec bash "$(dirname "$(readlink -f "$0")")/scripts/web.sh" remote
