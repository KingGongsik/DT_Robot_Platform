#!/usr/bin/env bash
# 서버 켜고 브라우저로 웹 열기 (이 PC 앞에서) — 더블클릭(안 되면 오른쪽 클릭 → "프로그램으로 실행")
exec bash "$(dirname "$(readlink -f "$0")")/scripts/web.sh" open
