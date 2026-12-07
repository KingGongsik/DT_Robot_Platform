#!/usr/bin/env bash
# 웹 켜기 / 열기 — 런처(더블클릭)에서 부른다. 터미널에서도: bash scripts/web.sh server|open|remote
#   server : 서버만 켠다 (이 창을 닫거나 Ctrl+C 하면 꺼짐)
#   open   : 서버가 꺼져 있으면 켜고, 기본 브라우저로 웹을 연다 (이 PC 앞에서)
#   remote : 서버가 꺼져 있으면 켜고, GPU 없이 그리는 크롬 창으로 연다 (Chrome 원격 데스크톱으로 접속했을 때)
set -uo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"; cd "$ROOT"
MODE="${1:-open}"; PORT="${PORT:-8000}"; URL="http://localhost:$PORT"

# 더블클릭으로 불렸으면 터미널 창을 열어서 다시 실행 (서버 기록이 보이고, 창을 닫으면 서버도 꺼짐)
if [[ ! -t 0 ]] && command -v gnome-terminal >/dev/null; then
    exec gnome-terminal --title="DT Robot Platform 웹" -- bash "$ROOT/scripts/web.sh" "$MODE"
fi

up() { curl -sf -o /dev/null "$URL/api/workspaces"; }
pause() { echo; read -rp "엔터를 누르면 창이 닫혀요." _; }

if [[ ! -x .venv/bin/uvicorn ]]; then
    echo "처음 한 번 설치가 필요해요. 이 창에 아래를 붙여 넣고 엔터:"
    echo "  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && bash scripts/fetch_assets.sh"
    pause; exit 1
fi

# 브라우저는 setsid 로 이 창과 완전히 떼어서 연다 (안 떼면 이 창이 닫힐 때 브라우저도 같이 죽는다)
open_browser() {
    case "$MODE" in
        remote)   # 따로 쓰는 크롬 프로필: 이미 켜진 크롬과 섞이지 않아야 소프트웨어 렌더링 옵션이 먹는다
            setsid -f google-chrome --user-data-dir="$HOME/.config/dtp-chrome-lite" --no-first-run --new-window \
                --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist \
                "$URL/?lite=1" </dev/null >/dev/null 2>&1 ;;
        open) setsid -f xdg-open "$URL/" </dev/null >/dev/null 2>&1 ;;
    esac
}

if up; then
    echo "서버가 이미 켜져 있어요 → $URL"
    [[ "$MODE" == server ]] && { pause; exit 0; }
    open_browser; echo "브라우저를 열었어요."; sleep 2; exit 0
fi

echo "서버를 켜요 → $URL"
echo "이 창을 닫거나 Ctrl+C 를 누르면 서버가 꺼져요."
echo
if [[ "$MODE" != server ]]; then
    ( for _ in $(seq 1 60); do up && { open_browser; break; }; sleep 0.5; done ) &
fi
.venv/bin/uvicorn app.server:app --host 127.0.0.1 --port "$PORT"
echo; echo "서버가 꺼졌어요. (포트 $PORT 를 다른 프로그램이 쓰고 있으면 켜지지 않아요)"
pause
