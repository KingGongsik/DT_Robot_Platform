#!/usr/bin/env bash
# 근거 프로젝트(mobile_manipulation)에서 로봇 모델·메시·정책 가중치를 복사해 온다.
# 바이너리(메시 STL, 정책 .npz)는 git에 안 올라가므로 새로 받은 PC에서는 이 스크립트를 한 번 실행한다.
#   bash scripts/fetch_assets.sh            (기본 경로)
#   MM=/다른/경로/mobile_manipulation bash scripts/fetch_assets.sh
set -euo pipefail
MM="${MM:-$HOME/Robot/Modu/project/mobile_manipulation}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
A="$HERE/app/sim/assets"
mkdir -p "$A/mjcf/scenes" "$HERE/app/models"
cp "$MM/assets/mjcf/r100_m1013.xml"          "$A/mjcf/"
cp "$MM/assets/mjcf/scenes/step1_wall.xml"   "$A/mjcf/scenes/"
# 로봇 메시: r100_m1013.xml 이 쓰는 파일만
python3 - "$MM" "$A" <<'PY'
import re, shutil, sys, pathlib
mm, a = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
x = (mm / "assets/mjcf/r100_m1013.xml").read_text()
meshdir = re.search(r'meshdir="([^"]+)"', x).group(1)
src = (mm / "assets/mjcf" / meshdir).resolve()
dst = (a / "mjcf" / meshdir).resolve()
n = 0
for f in re.findall(r'file="([^"]+\.(?:stl|obj|STL|OBJ))"', x):
    (dst / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / f, dst / f); n += 1
print(f"[fetch] 로봇 메시 {n}개 → {dst}")
PY
cp "$MM/step4_factory/models/step1_best_actor.npz" "$HERE/app/models/"
echo "[fetch] 정책 → app/models/step1_best_actor.npz"
# 이어서 학습용: SAC 전체 (정책 + 크리틱 + 온도)
mkdir -p "$HERE/app/models/step1_sac"
cp "$MM"/step1_reaching/models/step1_best/{config.json,model.safetensors,train_config.json} "$HERE/app/models/step1_sac/"
echo "[fetch] SAC 체크포인트 → app/models/step1_sac/"
echo "[fetch] 끝"
