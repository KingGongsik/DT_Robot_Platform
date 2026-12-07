"""외부 정책 꾸러미 (dtp-policy) 불러오기 — 다른 곳에서 학습한 정책을 트윈 검증에 쓴다.

꾸러미 = .zip (또는 폴더) 하나:
  policy.json     무엇인지 (로봇·동작·입출력 약속·출처·학습 때 성적)   규격: docs/04_정책_꾸러미_규격.md
  model.safetensors + config.json   (framework "lerobot-sac")
  또는 actor.npz                    (framework "numpy-sac-actor")

불러오면 data/policies/<id>/ 에 풀고, 검사 → actor.npz (numpy 로 계산하는 actor) 를 만든다.
검증은 interface 가 맞는 장면으로 돈다. 지금 지원: r100_m1013.step1_align (관측 21 또는 25, 행동 4, 10 Hz).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PDATA = ROOT / "data" / "policies"

# 플랫폼이 아는 입출력 약속 → 이 약속을 지키는 정책이면 우리 트윈 장면에서 돌릴 수 있다
INTERFACES = {
    "r100_m1013.step1_align": {
        "robot": "R100 + M1013", "robot_id": "r100_m1013", "tool": "pointer", "task": "panel_align",
        "task_name": "벽·패널의 점 정면 5 cm 앞으로 정렬", "obs_dims": [21, 25], "act_dim": 4, "hz": 10,
        "obs": {21: "21 (관절 6 · 속도 6 · 툴 끝 3 · 목표 3 · 오차 3)",
                25: "25 (관절 6 · 속도 6 · 툴 끝 3 · 목표 3 · 오차 3 · 면 법선 3 · 벽까지 거리 1)"},
        "action": "툴 끝 이동 3 (+ 무시 1) × 2 cm",
        "scenarios": "패널 점 정렬 (검증 화면에서 트윈 설비 면을 클릭)",
    },
}
FRAMEWORKS = ("lerobot-sac", "numpy-sac-actor")
NEED = ("format", "name", "interface", "framework")
_DT = {"F32": np.float32, "F64": np.float64, "F16": np.float16, "BF16": None, "I64": np.int64, "I32": np.int32}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """safetensors 를 numpy 로 (torch·safetensors 패키지 없이). 형식: 8바이트 길이 + JSON 머리 + 값"""
    b = Path(path).read_bytes()
    n = struct.unpack("<Q", b[:8])[0]
    head = json.loads(b[8:8 + n])
    out, base = {}, 8 + n
    for k, v in head.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        if v["dtype"] == "BF16":
            u = np.frombuffer(b[base + s:base + e], np.uint16).astype(np.uint32) << 16
            a = u.view(np.float32)
        else:
            a = np.frombuffer(b[base + s:base + e], _DT[v["dtype"]])
        out[k] = a.reshape(v["shape"]).astype(np.float64)
    return out


ACTOR_KEYS = ("encoder.state_encoder.0.weight", "encoder.state_encoder.0.bias", "encoder.state_encoder.1.weight",
              "encoder.state_encoder.1.bias", "network.net.0.weight", "network.net.0.bias", "network.net.1.weight",
              "network.net.1.bias", "network.net.3.weight", "network.net.3.bias", "network.net.4.weight",
              "network.net.4.bias", "mean_layer.weight", "mean_layer.bias")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def import_pack(src: Path) -> dict:
    """.zip 또는 폴더 → data/policies/<id>/ . 검사 결과를 담은 meta 를 준다 (bad 가 있으면 passed False)."""
    src = Path(src)
    if src.is_dir():
        tmp = PDATA / "_tmp.zip"
        PDATA.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w") as z:
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    z.write(f, f.relative_to(src))
        src = tmp
    zh = _sha(src)
    pid = "p" + zh[:9]
    d = PDATA / pid
    if d.exists():
        shutil.rmtree(d)
    raw = d / "raw"
    raw.mkdir(parents=True)
    with zipfile.ZipFile(src) as z:
        for info in z.infolist():             # 경로 탈출(../) 막기
            t = (raw / info.filename).resolve()
            if not str(t).startswith(str(raw.resolve())):
                raise ValueError(f"zip 안에 잘못된 경로: {info.filename}")
        z.extractall(raw)
    checks = []

    def check(cid, status, label, detail=""):
        checks.append({"id": cid, "status": status, "label": label, "detail": detail})

    pj = next(iter(sorted(raw.rglob("policy.json"), key=lambda p: len(p.parts))), None)
    pol: dict = {}
    if pj is None:
        check("policy_json", "bad", "policy.json", "없음")
    else:
        base = pj.parent
        try:
            pol = json.loads(pj.read_text(encoding="utf-8-sig"))
        except ValueError as e:
            check("policy_json", "bad", "policy.json", f"JSON 오류: {e}")
        if pol:
            miss = [k for k in NEED if not pol.get(k)]
            check("policy_json", "bad" if miss or pol.get("format") != "dtp-policy" else "ok", "policy.json",
                  f"빠진 항목: {miss}" if miss else f"dtp-policy {pol.get('format_version', '?')} · {pol.get('name')}")
    itf = INTERFACES.get(pol.get("interface", ""))
    if pol:
        check("interface", "ok" if itf else "bad", "입출력 약속 (interface)",
              f"{pol.get('interface')} → {itf['robot']} · {itf['task_name']}" if itf else
              f"{pol.get('interface')} 은 아직 모름 (지원: {', '.join(INTERFACES)})")
    actor = None
    if pol and pol.get("framework") in FRAMEWORKS:
        fw = pol["framework"]
        try:
            if fw == "lerobot-sac":
                wf = base / pol.get("files", {}).get("weights", "model.safetensors")
                sd = read_safetensors(wf)
                actor = {k[len("actor."):]: v for k, v in sd.items() if k.startswith("actor.")}
            else:
                wf = base / pol.get("files", {}).get("weights", "actor.npz")
                actor = {k: np.asarray(v, np.float64) for k, v in np.load(wf).items()}
            miss = [k for k in ACTOR_KEYS if k not in actor]
            if miss:
                check("weights", "bad", "가중치", f"actor 층이 없음: {miss[:3]}")
                actor = None
            else:
                check("weights", "ok", "가중치", f"{wf.name} · {fw} · {wf.stat().st_size // 1024} KB")
        except Exception as e:                      # noqa: BLE001 — 받은 파일이 깨졌을 수 있다
            check("weights", "bad", "가중치", f"읽기 실패: {type(e).__name__}: {e}")
    elif pol:
        check("weights", "bad", "가중치", f"framework '{pol.get('framework')}' 는 아직 못 읽음 (지원: {', '.join(FRAMEWORKS)})")
    obs_dim = act_dim = None
    if actor is not None:
        obs_dim = int(actor["encoder.state_encoder.0.weight"].shape[1]); act_dim = int(actor["mean_layer.weight"].shape[0])
        ok = itf and obs_dim in itf["obs_dims"] and act_dim == itf["act_dim"]
        decl = (pol.get("observation") or {}).get("dim"), (pol.get("action") or {}).get("dim")
        agree = all(x is None or x == y for x, y in zip(decl, (obs_dim, act_dim)))
        check("shape", "ok" if ok and agree else "bad", "입출력 크기",
              f"관측 {obs_dim} · 행동 {act_dim}" + ("" if agree else f" (policy.json 에는 {decl[0]} · {decl[1]})")
              + ("" if ok or not itf else f" · 이 약속은 관측 {itf['obs_dims']} · 행동 {itf['act_dim']}"))
        if ok:
            np.savez(d / "actor.npz", **{k: actor[k] for k in ACTOR_KEYS})
            from app.sim.policy_numpy import Step1Actor
            a = Step1Actor(d / "actor.npz")
            y = a(np.zeros(obs_dim))
            check("run", "ok" if y.shape == (act_dim,) and np.all(np.isfinite(y)) else "bad", "시험 계산",
                  f"관측 0 → 행동 {np.round(y, 3).tolist()}")
    rep = pol.get("reported") or {}
    meta = {"id": pid, "name": pol.get("name") or src.stem, "zip": src.name if src.name != "_tmp.zip" else "(폴더)",
            "sha256": zh, "imported": time.strftime("%Y-%m-%d %H:%M"), "policy": pol, "interface": itf,
            "obs_dim": obs_dim, "act_dim": act_dim, "checks": checks,
            "passed": bool(checks) and not any(c["status"] == "bad" for c in checks),
            "source": pol.get("source") or {}, "reported": rep,
            "actor_sha256": _sha(d / "actor.npz") if (d / "actor.npz").exists() else None}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def list_packs() -> list[dict]:
    if not PDATA.exists():
        return []
    out = []
    for m in sorted(PDATA.glob("p*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        out.append(json.loads(m.read_text()))
    return out


def get_pack(pid: str) -> dict:
    f = PDATA / Path(pid).name / "meta.json"
    if not f.exists():
        raise FileNotFoundError(pid)
    return json.loads(f.read_text())


def actor_path(pid: str) -> Path:
    return PDATA / Path(pid).name / "actor.npz"
