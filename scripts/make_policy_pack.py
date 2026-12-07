"""학습한 정책 → 정책 꾸러미 (.zip, dtp-policy). 다른 곳(예: mobile_manipulation)에서 학습한 정책을 우리 웹 검증으로 가져올 때.

    .venv/bin/python scripts/make_policy_pack.py --model <LeRobot SAC 모델 폴더> --name "이름" [--out policy_exports/x.zip]
    .venv/bin/python scripts/make_policy_pack.py --mm      # mobile_manipulation 의 Step 1 정책 3개를 한 번에

규격: docs/04_정책_꾸러미_규격.md. 원본 폴더는 읽기만 한다.
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MM = Path.home() / "Robot/Modu/project/mobile_manipulation"
MM_PACKS = [   # (모델 폴더, 꾸러미 이름, 파일 이름, 학습 때 성적, 설명)
    ("step1_reaching/models/step1_best", "Step 1 정렬 SAC · 평평한 벽 (관측 21)", "mm_step1_sac_flat",
     {"success": "99/100", "where": "mobile_manipulation Step 1 MuJoCo 평평한 벽", "mean_time_s": 1.3, "center_mm": 3.3},
     "HIL-SERL (키보드 개입 10분 + 8시간 30분), 체크포인트 1,145,000"),
    ("step1_reaching/models/step1_best_obs25", "Step 1 정렬 SAC · 입력 25 형식 (actor 는 평평한 벽과 같음)", "mm_step1_sac_obs25",
     {"where": "평평한 벽 정책의 입력을 25 로 늘린 출발점 (늘린 4 입력 가중치 0). 벽 모양 확장 학습은 무너져 저장 안 됨"},
     "관측 25 형식 시험용 — 평평한 벽 정책과 같은 행동"),
    # step1_best_obs25_newcritic 은 actor 가 위와 완전히 같음 (크리틱만 다름) → 검증할 정책으로는 같은 것이라 뺌
]


def pack(model_dir: Path, name: str, out: Path, reported: dict | None = None, note: str = "", project: str = "") -> Path:
    cfg = json.loads((model_dir / "config.json").read_text())
    od = cfg["input_features"]["observation.state"]["shape"][0]
    ad = cfg["output_features"]["action"]["shape"][0]
    pol = {
        "format": "dtp-policy", "format_version": "0.1", "name": name,
        "interface": "r100_m1013.step1_align", "framework": "lerobot-sac",
        "files": {"weights": "model.safetensors", "config": "config.json"},
        "robot": {"id": "r100_m1013", "name": "R100 + M1013", "tool": "pointer"},
        "observation": {"dim": od, "key": "observation.state", "normalization": "없음 (LeRobot 0.4.4 RL)"},
        "action": {"dim": ad, "meaning": "[dx, dy, dz, 그리퍼(무시)] × 2 cm, tanh(평균)"},
        "control_hz": 10,
        "source": {"project": project or model_dir.parts[-4] if len(model_dir.parts) > 4 else "", "model_dir": str(model_dir).replace(str(Path.home()), "~"),
                   "trainer": "LeRobot 0.4.4 SAC (HIL-SERL)", "simulator": "MuJoCo", "note": note,
                   "packed": time.strftime("%Y-%m-%d %H:%M")},
        "reported": reported or {},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("policy.json", json.dumps(pol, ensure_ascii=False, indent=1))
        z.write(model_dir / "model.safetensors", "model.safetensors")
        z.write(model_dir / "config.json", "config.json")
    print(f"[pack] {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}  ({out.stat().st_size // 1024} KB, 관측 {od} · 행동 {ad})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--name"); ap.add_argument("--out")
    ap.add_argument("--mm", action="store_true", help="mobile_manipulation Step 1 정책 3개")
    a = ap.parse_args()
    if a.mm:
        for rel, name, fn, rep, note in MM_PACKS:
            pack(MM / rel, name, ROOT / "policy_exports" / f"{fn}.zip", rep, note, "mobile_manipulation")
    else:
        m = Path(a.model).expanduser()
        pack(m, a.name or m.name, Path(a.out) if a.out else ROOT / "policy_exports" / f"{m.name}.zip")
