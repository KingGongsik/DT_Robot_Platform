"""DT_Robot_Platform 웹 서버.

    bash run.sh            → http://localhost:8000

API
  GET  /api/workspaces                      워크스페이스 목록
  GET  /api/twin_exports                    twin_exports/ 폴더의 .zip 목록
  POST /api/workspaces/upload   (파일)       .zip 올리기 → 불러오기
  POST /api/workspaces/local    {name}       twin_exports/ 의 .zip 불러오기
  GET  /api/ws/{ws}                         워크스페이스 정보 (구역·검사)
  GET  /files/{ws}/{경로}                    풀어 놓은 파일 (GLB 등)
  GET  /api/robot                           로봇 미리보기 (GLB 주소, body 이름, 시작 자세 프레임)
  POST /api/ws/{ws}/slot        {point, normal, node}   클릭 → 로봇 자리 + 확인
  POST /api/ws/{ws}/spot        {point, normal, k, robot, yaw}  학습 [4]: 클릭 → 로봇·물체·목표 놓을 수 있나
  GET|PUT /api/ws/{ws}/learn_setup                      학습 [4] 트윈 배치 저장
  GET  /api/ws/{ws}/demos?key=robot/task                녹화한 시연 수
  WS   /api/ws/{ws}/teleop?key=robot/task               키보드 조종 녹화 (모방학습)
  POST /api/ws/{ws}/runs        {slot, n, scenarios}    검증 시작
  GET  /api/ws/{ws}/runs                    검증 기록 목록
  GET  /api/runs/{ws}/{run}                 진행 상황 · 리포트
  GET  /api/runs/{ws}/{run}/ep/{ep}         회차 기록 (3D 재생)
  GET  /api/runs/{ws}/{run}/robot.glb
  GET  /api/robots                          학습 설정 (작업 · 흔들기 · 학습 환경)
  GET  /api/ws/{ws}/robots                  로봇 목록 (종류별, 모델 있음/학습 가능) + 이 트윈(.zip)에 있는 로봇
  POST /api/ws/{ws}/train       {slot, minutes, randomize}   학습 시작 (SAC 이어서 학습, 하위 프로세스)
  GET  /api/ws/{ws}/train                   학습 기록 목록
  GET  /api/train/{ws}/{job}                진행 상황 (학습 곡선 · 평가)
  POST /api/train/{ws}/{job}/stop           멈추고 마무리 (그때까지 가장 좋은 정책 저장)
"""
from __future__ import annotations

import hashlib
import asyncio
import json

import numpy as np
import os

os.environ.setdefault("MUJOCO_GL", "egl")       # 시뮬 카메라 영상 (화면 밖 렌더링, GPU)
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .robots import robot_models as RM
from .robots.tools import TOOLS
from .sim import task_env as TE
from .twin import workspace as W
from .sim import twin_reach as TR
from .twin.twin_geom import floor_at, nodes_near
from .policies import pack as PP

ROOT = W.ROOT
WEB = ROOT / "web"
EXPORTS = ROOT / "twin_exports"
CACHE = ROOT / "data" / "cache"
POLICY = {"id": "step1_sac", "name": "Step 1 정렬 정책 (SAC)", "robot": "R100 + M1013",
          "task": "벽·패널의 점 정면 5 cm 앞으로 정렬", "obs": "21 (관절 6 · 속도 6 · 툴 끝 3 · 목표 3 · 오차 3)",
          "action": "툴 끝 이동 3 (+ 무시 1) × 2 cm", "hz": 10, "file": "app/models/step1_best_actor.npz"}

app = FastAPI(title="DT Robot Platform")


@app.middleware("http")
async def no_stale_web(request, call_next):
    """화면 파일(/, /web/…)은 매번 서버에 바뀌었는지 물어보게 → 고친 화면이 새로고침만으로 바로 보임"""
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/web/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp
RUNS: dict[str, dict] = {}       # 진행 중인 검증 (run id → 상태)
_lock = threading.Lock()


def _meta_public(meta: dict) -> dict:
    m = {k: v for k, v in meta.items() if k != "file_hashes"}
    for z in m.get("zones", []):
        z["url"] = f"/files/{meta['id']}/{z['file']}"
    return m


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@app.get("/api/workspaces")
def workspaces():
    return W.list_workspaces()


@app.get("/api/twin_exports")
def twin_exports():
    return [{"name": p.name, "size_mb": round(p.stat().st_size / 1e6, 1)} for p in sorted(EXPORTS.glob("*.zip"))]


@app.post("/api/workspaces/upload")
async def upload(file: UploadFile):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, ".zip 파일만 올릴 수 있습니다")
    up = ROOT / "data" / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    dst = up / Path(file.filename).name
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        return _meta_public(W.import_zip(dst, log=lambda s: None))
    except Exception as e:
        raise HTTPException(400, f"불러오기 실패: {e}")


class LocalReq(BaseModel):
    name: str


POLICY_EXPORTS = ROOT / "policy_exports"


def _pack_public(m: dict) -> dict:
    it = m.get("interface") or {}
    return {k: m.get(k) for k in ("id", "name", "zip", "imported", "obs_dim", "act_dim", "checks", "passed", "source", "reported")} | {
        "sha": m["sha256"][:12], "robot": it.get("robot"), "task": it.get("task_name"), "interface": (m.get("policy") or {}).get("interface"),
        "obs": (it.get("obs") or {}).get(str(m.get("obs_dim"))) or (it.get("obs") or {}).get(m.get("obs_dim")),
        "action": it.get("action"), "hz": it.get("hz"), "framework": (m.get("policy") or {}).get("framework")}


@app.get("/api/policies")
def policies():
    """불러온 외부 정책 꾸러미 + policy_exports 폴더의 .zip"""
    return {"packs": [_pack_public(m) for m in PP.list_packs()],
            "exports": [{"name": p.name, "size_kb": p.stat().st_size // 1024} for p in sorted(POLICY_EXPORTS.glob("*.zip"))]}


@app.post("/api/policies/local")
def policy_local(req: LocalReq):
    p = POLICY_EXPORTS / Path(req.name).name
    if not p.exists():
        raise HTTPException(404, "policy_exports 에 그 파일이 없어요")
    try:
        return _pack_public(PP.import_pack(p))
    except Exception as e:
        raise HTTPException(400, f"불러오기 실패: {e}")


@app.post("/api/policies/upload")
async def policy_upload(file: UploadFile):
    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(400, ".zip 파일만 올릴 수 있어요")
    up = ROOT / "data" / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    dst = up / Path(file.filename).name
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        return _pack_public(PP.import_pack(dst))
    except Exception as e:
        raise HTTPException(400, f"불러오기 실패: {e}")


@app.post("/api/workspaces/local")
def import_local(req: LocalReq):
    p = EXPORTS / Path(req.name).name
    if not p.exists():
        raise HTTPException(404, "twin_exports 에 그 파일이 없습니다")
    return _meta_public(W.import_zip(p, log=lambda s: None))


@app.get("/api/ws/{ws}")
def ws_info(ws: str):
    try:
        return _meta_public(W.load_meta(ws))
    except FileNotFoundError:
        raise HTTPException(404, "워크스페이스 없음")


@app.get("/files/{ws}/{path:path}")
def ws_file(ws: str, path: str):
    base = (W.DATA / ws / "raw").resolve()
    if path.startswith("_extras/"):              # 플랫폼이 더 넣은 설비 (app/twin/extras.py)
        base, path = (W.DATA / ws / "extras").resolve(), path[len("_extras/"):]
    elif path.startswith("_glb/"):               # Export 0.3: 플랫폼이 OBJ 로 만든 GLB (app/twin/sim_export.py)
        base, path = (W.DATA / ws / "glb").resolve(), path[len("_glb/"):]
    f = (base / path).resolve()
    if not str(f).startswith(str(base)) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


# ---------------------------------------------------------------- 로봇 미리보기
_robot_preview: dict | None = None


def robot_preview() -> dict:
    """트윈 없이 Step 1 장면(로봇 + 시험 패널)을 한 번 만들어 GLB 와 시작 자세 프레임을 캐시."""
    global _robot_preview
    if _robot_preview is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        xml = TR.build_scene({"base": [0, 0], "yaw": 0.0}, [], out_dir=CACHE)
        tr = TR.TwinReach(xml)
        glb = CACHE / "robot_preview.glb"
        if not glb.exists():
            tr.export_glb(glb)
        tr.env.reset(seed=0)
        _robot_preview = {"glb": "/api/robot.glb", "frame": tr.frame(),
                          "bodies": [TR.mujoco.mj_id2name(tr.env.model, TR.mujoco.mjtObj.mjOBJ_BODY, b) for b in tr.rec_bodies]}
    return _robot_preview


@app.get("/api/robot")
def robot():
    return robot_preview() | {"policy": POLICY, "scenarios": TR.SCENARIOS,
                              "panel": {"x": TR.PANEL_X, "target_z": TR.TARGET_Z}}


@app.get("/api/robot.glb")
def robot_glb():
    robot_preview()
    return FileResponse(CACHE / "robot_preview.glb")


# ---------------------------------------------------------------- 로봇 자리
class SlotReq(BaseModel):
    point: list[float]          # 시뮬 좌표 (Z-up)
    normal: list[float]
    node: str | None = None


@app.post("/api/ws/{ws}/slot")
def slot(ws: str, req: SlotReq):
    s = TR.slot_from_click(req.point, req.normal, floor_at(ws, req.point))
    if not s["ok"]:
        return s
    near = nodes_near(ws, [*s["base"], 0], TR.REACH_RADIUS + 0.4)
    chk = TR.check_slot(s, nodes_near(ws, [*s["base"], 0], 1.0))
    s.update(chk)
    s["node"] = req.node
    s["n_parts"] = len(near)
    s["n_hulls"] = sum(len(n["hulls"]) for n in near)
    s["height_ok"] = TR.TARGET_Z[0] - 0.15 <= s["click_height"] <= TR.TARGET_Z[1] + 0.15
    return s


# ---------------------------------------------------------------- 학습 [4] 트윈에 놓기
class SpotReq(BaseModel):
    point: list[float]
    normal: list[float]
    node: str | None = None
    k: str                      # robot (바닥 위 로봇) · object · goal (윗면) · target (아무 면) · points (바닥)
    robot: str | None = None
    yaw: float = 0.0


@app.post("/api/ws/{ws}/spot")
def spot(ws: str, req: SpotReq):
    """트윈 클릭 → 그 자리에 놓을 수 있나. 로봇이면 바닥 높이·받침 자리 비었나까지"""
    p, n = np.asarray(req.point, float), np.asarray(req.normal, float)
    up = n[2] > 0.7
    if req.k in ("robot", "points"):
        if not up:
            return {"ok": False, "reason": "바닥을 클릭하세요"}
        fz = floor_at(ws, p)
        if p[2] - fz > 0.25:
            return {"ok": False, "reason": f"바닥이 아니에요 (바닥보다 {p[2] - fz:.2f} m 높음). 바닥을 클릭하세요"}
        out = {"ok": True, "p": [round(float(p[0]), 4), round(float(p[1]), 4), round(fz, 4)], "node": req.node}
        if req.k == "robot":
            r = next((x for x in ROBOTS if x["id"] == req.robot), None)
            sl = {"base": out["p"][:2], "yaw": req.yaw, "floor_z": fz}
            out.update(TR.check_slot(sl, nodes_near(ws, [*out["p"][:2], 0], 1.2), (r or {}).get("foot")))
        return out
    if req.k in ("object", "goal") and not up:
        return {"ok": False, "reason": "물건을 올려 둘 윗면(바닥·탁자·선반)을 클릭하세요"}
    return {"ok": True, "p": [round(float(v), 4) for v in p], "normal": [round(float(v), 3) for v in n], "node": req.node}


def _setup_file(ws: str) -> Path:
    return W.DATA / ws / "learn_setup.json"


@app.get("/api/ws/{ws}/learn_setup")
def learn_setup_get(ws: str):
    f = _setup_file(ws)
    return json.loads(f.read_text()) if f.exists() else {}


@app.put("/api/ws/{ws}/learn_setup")
def learn_setup_put(ws: str, body: dict):
    """로봇·동작별 트윈 배치 (로봇 자리, 물체, 놓을 곳, A·B ...). 키 = '<robot>/<task>'"""
    f = _setup_file(ws)
    d = json.loads(f.read_text()) if f.exists() else {}
    d[body["key"]] = body["setup"]
    f.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return {"ok": True}


# ---------------------------------------------------------------- 학습: 모방학습 시연 녹화 (키보드 조종)
def _demo_dir(ws: str, key: str, setup: dict) -> Path:
    rid, task = key.split("/")
    return W.DATA / ws / "demos" / f"{rid}__{task}__{TE.setup_hash(rid, task, setup.get('tool'), setup)}"


@app.get("/api/ws/{ws}/demos")
def demos_info(ws: str, key: str):
    st = learn_setup_get(ws).get(key)
    if not st:
        return {"n": 0, "saved": False}
    d = _demo_dir(ws, key, st)
    return {"n": len(list(d.glob("ep_*.npz"))), "saved": True, "folder": d.name}


def _demo_folder(ws: str, folder: str) -> Path:
    d = W.DATA / ws / "demos" / Path(folder).name
    if not (d / "meta.json").exists():
        raise HTTPException(404, "녹화 폴더가 없어요")
    return d


def _demo_robot(d: Path) -> tuple[dict, dict]:
    meta = json.loads((d / "meta.json").read_text())
    return meta, next(x for x in ROBOTS if x["id"] == meta["robot"])


@app.get("/api/ws/{ws}/demos/{folder}/episodes")
def demo_episodes(ws: str, folder: str):
    """녹화한 회차 목록: 길이, 팔·손이 트윈 설비에 닿은 횟수 (관절값을 다시 놓아 보며 셈, 한 번 세면 저장)"""
    d = _demo_folder(ws, folder)
    files = sorted(d.glob("ep_*.npz"))
    cf = d / "episodes.json"
    c = json.loads(cf.read_text()) if cf.exists() else {}
    need = [f for f in files if f.name not in c]
    if need:
        meta, r = _demo_robot(d); st = meta["setup"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, info = TE.build(r, meta["task"], meta.get("tool"), st, nodes_near(ws, [*st["robot"]["p"][:2], 0], 2.2))
        sess = TE.TeleopSession(model, info, seed=0)
        for f in need:
            stt = np.load(f)["state"]
            c[f.name] = {"frames": int(len(stt)), "s": round(len(stt) * TE.CTRL_DT, 1), "hits": sess.replay_hits(stt)}
        cf.write_text(json.dumps(c))
    return {"folder": d.name, "episodes": [{"name": f.name, **c[f.name]} for f in files]}


@app.get("/api/ws/{ws}/demos/{folder}/{ep}/thumb.jpg")
def demo_thumb(ws: str, folder: str, ep: str):
    d = _demo_folder(ws, folder)
    f = d / Path(ep).name
    out = d / "thumbs" / (f.stem + ".jpg")
    if not out.exists():
        if not f.exists():
            raise HTTPException(404)
        from PIL import Image
        im = np.load(f)["img_top"]
        out.parent.mkdir(exist_ok=True)
        Image.fromarray(im[len(im) // 3]).save(out, "JPEG", quality=80)      # 1/3 지점 (보통 잡으러 내려가는 중)
    return FileResponse(out, media_type="image/jpeg")


# ---------------------------------------------------------------- 학습: 녹화한 시연으로 모방학습 (ACT)
ACT_PROCS: dict[str, subprocess.Popen] = {}


class ActReq(BaseModel):
    key: str                    # "robot/task"
    episodes: list[str]         # 쓸 회차 (ep_000.npz …)
    hours: float = 6
    eval_n: int = 50


def _act_root(ws: str) -> Path:
    return W.DATA / ws / "act"


def _alive(job: str, pid: int | None) -> bool:
    p = ACT_PROCS.get(job)
    if p is not None:
        return p.poll() is None
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:                                    # 서버를 다시 켠 뒤: 그 pid 가 정말 학습기인지
        return "methods.act.train" in Path(f"/proc/{pid}/cmdline").read_text()
    except OSError:
        return False


def _act_state(d: Path, full: bool = True) -> dict:
    job = json.loads((d / "job.json").read_text())
    pf = d / "progress.json"
    p = json.loads(pf.read_text()) if pf.exists() else {"status": "starting", "phase": "준비"}
    if p.get("status") in ("starting", "running") and not _alive(d.name, job.get("pid")) and time.time() - job["created"] > 20:
        p["status"] = "error"
        p["error"] = "학습 프로그램이 중간에 멈췄어요 (컴퓨터가 잠들었거나 꺼졌을 수 있어요). 그때까지 가장 잘한 정책은 남아 있어요" \
            if (d / "best.pt").exists() else "학습 프로그램이 중간에 멈췄어요 (컴퓨터가 잠들었거나 꺼졌을 수 있어요)"
    out = {"id": d.name, "key": job["key"], "created": job["created"], "hours": job["hours"], "eval_n": job["eval_n"],
           "n_eps": len(job["episodes"]), "episodes": job["episodes"], "demos_folder": job["demos_folder"],
           "task": job["task"], "tool": job.get("tool"), "robot_id": job["robot"]["id"], "robot_name": job["robot"]["name"],
           "setup": job["setup"], "has_policy": (d / "best.pt").exists(), **p}
    out.pop("trace", None); out.pop("pid", None)
    if not full:
        out.pop("loss", None)
    return out


def _act_running() -> str | None:
    for ws_dir in W.DATA.glob("*/act/*"):
        if (ws_dir / "job.json").exists() and _act_state(ws_dir, False)["status"] in ("starting", "running"):
            return ws_dir.name
    return None


@app.post("/api/ws/{ws}/act")
def act_start(ws: str, req: ActReq):
    if not Path(TRAIN_PY).exists():
        raise HTTPException(500, f"학습용 파이썬이 없어요: {TRAIN_PY}")
    run = _act_running()
    if run:
        raise HTTPException(409, f"이미 학습 중이에요 ({run}). 끝나거나 멈춘 뒤에 시작하세요")
    st = learn_setup_get(ws).get(req.key)
    if not st:
        raise HTTPException(400, "먼저 배치를 저장하세요")
    d = _demo_dir(ws, req.key, st)
    eps = sorted({Path(e).name for e in req.episodes if (d / Path(e).name).exists()})
    if len(eps) < 2:
        raise HTTPException(400, "시연을 2개 이상 고르세요")
    meta, r = _demo_robot(d)
    jid = time.strftime("a%m%d-%H%M%S")
    jd = _act_root(ws) / jid
    jd.mkdir(parents=True)
    nodes = nodes_near(ws, [*meta["setup"]["robot"]["p"][:2], 0], 2.2)
    (jd / "nodes.json").write_text(json.dumps([{"hulls": [np.asarray(h).tolist() for h in n["hulls"]], "vis": n.get("vis")} for n in nodes]))
    job = {"key": req.key, "robot": r, "task": meta["task"], "tool": meta.get("tool"), "setup": meta["setup"],
           "demos": str(d.resolve()), "demos_folder": d.name, "episodes": eps,
           "hours": max(0.02, min(float(req.hours), 12)), "eval_n": max(5, min(int(req.eval_n), 200)), "created": time.time()}
    log = open(jd / "log.txt", "w")
    env = {**os.environ, "PYTHONPATH": str(ROOT), "MUJOCO_GL": "egl"}
    p = subprocess.Popen([TRAIN_PY, "-m", "app.methods.act.train", "--job", str(jd)], cwd=str(ROOT), env=env,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)   # 서버 창을 닫아도 계속
    ACT_PROCS[jid] = p
    job["pid"] = p.pid
    (jd / "job.json").write_text(json.dumps(job, ensure_ascii=False, default=str))
    return _act_state(jd)


@app.get("/api/ws/{ws}/act")
def act_list(ws: str, key: str | None = None):
    out = []
    for jd in sorted(_act_root(ws).glob("*"), reverse=True):
        if (jd / "job.json").exists():
            s = _act_state(jd, False)
            if key is None or s["key"] == key:
                out.append(s)
    return {"jobs": out, "running": _act_running()}


@app.get("/api/ws/{ws}/act/{job}")
def act_get(ws: str, job: str):
    jd = _act_root(ws) / Path(job).name
    if not (jd / "job.json").exists():
        raise HTTPException(404)
    return _act_state(jd)


@app.post("/api/ws/{ws}/act/{job}/stop")
def act_stop(ws: str, job: str):
    jd = _act_root(ws) / Path(job).name
    if not (jd / "job.json").exists():
        raise HTTPException(404)
    (jd / "STOP").touch()
    return {"ok": True}


@app.get("/api/ws/{ws}/act/{job}/r/{rid}/{name}")
def act_rollout_file(ws: str, job: str, rid: str, name: str):
    f = _act_root(ws) / Path(job).name / "rollouts" / Path(rid).name / Path(name).name
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="application/json" if f.suffix == ".json" else "image/jpeg",
                        headers={"Cache-Control": "max-age=86400"})


@app.get("/api/ws/{ws}/demos/{folder}/scene.glb")
def demos_glb(ws: str, folder: str):
    f = W.DATA / ws / "demos" / Path(folder).name / "scene.glb"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="model/gltf-binary")


def _teleop_session(ws: str, key: str):
    st = learn_setup_get(ws).get(key)
    if not st:
        raise ValueError("먼저 배치를 저장하세요")
    rid, task = key.split("/")
    r = next(x for x in ROBOTS if x["id"] == rid)
    model, info = TE.build(r, task, st.get("tool"), st, nodes_near(ws, [*st["robot"]["p"][:2], 0], 2.2))
    sess = TE.TeleopSession(model, info, seed=int(time.time()))
    d = _demo_dir(ws, key, st)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "scene.glb").exists():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sess.export_glb(d / "scene.glb")
    meta = {"robot": rid, "task": task, "tool": st.get("tool"), "setup": st, "fps": round(1 / TE.CTRL_DT),
            "episode_s": TE.EPISODE_S, "joints": info["joints"], "slot": info["slot"],
            "state": "팔 관절 6 + 손 닫힘(0/1)", "env_state": "툴 끝 xyz 3 + 물체 위치·자세 7 + 목표 xyz 3 (로봇 좌표)",
            "action": "팔 관절 목표 6 + 손 닫기 명령(0/1)",
            "images": {c: f"img_{c} ({TE.CAM_H}×{TE.CAM_W}×3, uint8)" for c in sess.cams}}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return sess, d


KEYS_OK = {"w", "a", "s", "d", "q", "e", "shiftleft", "shiftright"}
ASK_EVERY = 5


@app.websocket("/api/ws/{ws}/teleop")
async def teleop(websocket: WebSocket, ws: str, key: str):
    """키보드 조종 녹화. 받는 것: {type: keys, down:[..]} · start · grip · reset · continue · stop
    보내는 것: init (glb·body 이름·로봇 자리) · frame (몸 자세들, 시간, 상태)"""
    await websocket.accept()
    try:
        sess, folder = await asyncio.to_thread(_teleop_session, ws, key)
    except Exception as e:
        await websocket.send_json({"type": "error", "msg": str(e)}); await websocket.close(); return
    n = len(list(folder.glob("ep_*.npz")))
    await websocket.send_json({"type": "init", "glb": f"/api/ws/{ws}/demos/{folder.name}/scene.glb?v={folder.stat().st_mtime_ns}",
                               "bodies": sess.body_names(), "slot": sess.info["slot"], "n": n, "episode_s": TE.EPISODE_S,
                               "frame": sess.frame(), "tool": sess.info["tool"]})
    keys: set[str] = set()
    st = {"state": "ready", "msg": "스페이스바를 누르면 녹화를 시작해요", "until": 0.0, "auto": False}

    async def reader():
        nonlocal n
        while True:
            m = await websocket.receive_json()
            t = m.get("type")
            if t == "keys":
                keys.clear(); keys.update(k for k in m.get("down", []) if k in KEYS_OK)
            elif t == "start" and st["state"] == "ready":
                st.update(state="rec", msg="녹화 중")
            elif t == "grip" and st["state"] == "rec":
                sess.toggle_grip()
            elif t == "reset" and st["state"] in ("rec", "ready", "failed"):
                sess.reset(); st.update(state="ready", msg="다시 해요. 스페이스바를 누르면 시작")
            elif t == "obj" and st["state"] == "ready":     # 녹화 전에 물체 자리 바꾸기 (시뮬을 같은 스레드에서 만짐)
                ok, why = sess.move_object(m.get("mode", "rand"), float(m.get("dx", 0)), float(m.get("dy", 0)))
                st.update(msg=why if ok else f"못 옮겼어요: {why}")
            elif t == "auto":
                st["auto"] = bool(m.get("on"))
            elif t == "continue" and st["state"] == "ask":
                st.update(state="ready", msg="스페이스바를 누르면 녹화를 시작해요")
            elif t == "stop":
                return

    rd = asyncio.create_task(reader())
    try:
        nxt = time.monotonic(); tick = 0
        while not rd.done():
            now = time.monotonic()
            if st["state"] == "rec":
                sess.step(keys)
                res, why = sess.outcome()
                if res == "success":
                    sess.save_episode(folder); n += 1
                    st.update(state="saved", msg=f"성공: {why} · {n}번째 저장", until=now + 1.5)
                elif res == "fail":
                    st.update(state="failed", msg=f"실패: {why} · 저장 안 함", until=now + 2.0)
            elif st["state"] in ("saved", "failed") and now >= st["until"]:
                if st["state"] == "saved" and st["auto"]:
                    sess.move_object("rand")          # 저장할 때마다 물체 자리를 바꿈
                else:
                    sess.reset()
                if st["state"] == "saved" and n % ASK_EVERY == 0:
                    st.update(state="ask", msg=f"{n}개 녹화했어요. 더 할까요?")
                else:
                    st.update(state="ready", msg="스페이스바를 누르면 다음 녹화를 시작해요")
            msg = {"type": "frame", "f": sess.frame(), "t": round(sess.t, 2), "state": st["state"],
                   "msg": st["msg"], "n": n, "grip": sess.grip_closed, "obj_off": sess.obj_offset(), "auto": st["auto"]}
            tick += 1
            if sess.cams and tick % 2 == 0:            # 카메라 화면 10 Hz
                msg["cams"] = sess.jpegs()
                msg["wkeys"] = sess.cam_keys("wrist"); msg["tkeys"] = sess.cam_keys("top")
            await websocket.send_json(msg)
            nxt += TE.CTRL_DT
            await asyncio.sleep(max(0.0, nxt - time.monotonic()))
            if time.monotonic() - nxt > 0.5:
                nxt = time.monotonic()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        rd.cancel()


# ---------------------------------------------------------------- 강화학습 HIL-SERL (app/methods/hil_serl)
from .methods.hil_serl import common as HC
from .methods.hil_serl.actor import HilActor

HIL_ACTORS: dict[str, HilActor] = {}
HIL_PROCS: dict[str, subprocess.Popen] = {}
HIL_KEYS = {"w", "a", "s", "d", "shiftleft", "shiftright"}


class HilReq(BaseModel):
    key: str                      # "robot/task"
    hours: float = 2
    use_demos: bool = True
    reward: dict | None = None    # 보상 무게 (HC.REWARD 키)
    eval_n: int = 20
    demos_folder: str | None = None   # 주면 그 녹화 때 배치로 학습 (시연과 같은 장면)


def _hil_root(ws: str) -> Path:
    return W.DATA / ws / "hil"


def _hil_alive(job: str, pid: int | None) -> bool:
    p = HIL_PROCS.get(job)
    if p is not None:
        return p.poll() is None
    if not pid:
        return False
    try:
        return "hil_serl.learner" in Path(f"/proc/{pid}/cmdline").read_text()
    except OSError:
        return False


def _hil_actor(ws: str, jd: Path) -> HilActor | None:
    """로봇 쪽 스레드 (없으면 만듦: 서버를 다시 켠 뒤에도 학습기가 살아 있으면 이어서)"""
    a = HIL_ACTORS.get(jd.name)
    if a is not None and a.is_alive():
        return a
    if (jd / "final.json").exists() and a is not None:
        return a
    job = json.loads((jd / "job.json").read_text())
    r = next(x for x in ROBOTS if x["id"] == job["robot"]["id"])
    nodes = [{"hulls": [np.array(h) for h in n["hulls"]], "vis": n.get("vis")} for n in json.loads((jd / "nodes.json").read_text())]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, info = TE.build(r, job["task"], job.get("tool"), job["setup"], nodes)
    a = HilActor(jd, model, info, job)
    if (jd / "final.json").exists():
        a.phase = "done"
    HIL_ACTORS[jd.name] = a
    a.start()
    return a


def _hil_state(ws: str, jd: Path, full: bool = True) -> dict:
    job = json.loads((jd / "job.json").read_text())
    pf = jd / "progress.json"
    p = json.loads(pf.read_text()) if pf.exists() else {"status": "starting"}
    fin = json.loads((jd / "final.json").read_text()) if (jd / "final.json").exists() else None
    a = HIL_ACTORS.get(jd.name)
    if fin:
        status = "done"
    elif p.get("status") == "error" or (a is not None and a.phase == "error"):
        status = "error"
    elif p.get("status") == "learner_done" or (jd / "learner_done").exists():
        status = "eval"
    elif not _hil_alive(jd.name, job.get("pid")) and time.time() - job["created"] > 20:
        status = "error"; p["error"] = "학습 프로그램이 중간에 멈췄어요 (컴퓨터가 잠들었거나 꺼졌을 수 있어요). 지금까지의 정책은 남아 있어요"
    else:
        status = "running" if p.get("status") == "running" else "starting"
    eps = []
    ef = jd / "episodes.jsonl"
    if ef.exists():
        eps = [json.loads(l) for l in ef.read_text().splitlines()[-2000:] if l.strip()]
    rec = eps[-20:]
    out = {"id": jd.name, "key": job["key"], "created": job["created"], "hours": job["hours"], "use_demos": job["use_demos"],
           "n_demo_eps": job.get("n_demo_eps", 0), "reward": job["reward"], "eval_n": job["eval_n"], "task": job["task"], "tool": job.get("tool"),
           "robot_id": job["robot"]["id"], "robot_name": job["robot"]["name"], "setup": job["setup"], "status": status,
           "error": p.get("error") or (a.error if a is not None else None),
           "progress": {k: p.get(k) for k in ("updates", "online", "demo", "human", "elapsed", "alpha", "q_mean", "loss_q", "device")},
           "episodes": len(eps) if len(eps) < 2000 else int(eps[-1]["i"]) + 1,
           "recent": {"n": len(rec), "self": sum(1 for x in rec if x["success"] and not x["human"]),
                      "helped": sum(1 for x in rec if x["success"] and x["human"]),
                      "fail": sum(1 for x in rec if not x["success"]), "hit": sum(1 for x in rec if x["hit"])},
           "final": {k: v for k, v in fin.items() if k != "episodes"} if fin else None,
           "has_policy": (jd / "actor.npz").exists(), "viewers": a.viewers if a is not None else 0,
           "actor": a.phase if a is not None and a.is_alive() else None}
    if full:   # 보상·성공 곡선용: 50 회차씩 묶음
        pts = []
        for i in range(0, len(eps), 50):
            g = eps[i:i + 50]
            pts.append({"i": g[-1]["i"], "ret": round(float(np.mean([x["ret"] for x in g])), 2),
                        "succ": round(sum(1 for x in g if x["success"]) / len(g), 3), "human": round(sum(1 for x in g if x["human"]) / len(g), 3)})
        out["curve"] = pts
        ep_ = jd / "eval_progress.json"
        out["eval_progress"] = json.loads(ep_.read_text()) if ep_.exists() and not fin else None
    return out


def _gpu_busy() -> str | None:
    run = _act_running()
    if run:
        return run
    for jd in W.DATA.glob("*/hil/*"):
        if (jd / "job.json").exists() and not (jd / "learner_done").exists() and not (jd / "final.json").exists():
            job = json.loads((jd / "job.json").read_text())
            if _hil_alive(jd.name, job.get("pid")):
                return jd.name
    return None


@app.get("/api/hil/info")
def hil_info():
    return {"reward": HC.REWARD, "labels": HC.REWARD_LABEL, "obs_dim": HC.OBS_DIM, "act_dim": HC.ACT_DIM, "hz": HC.HZ,
            "episode_s": HC.EPISODE_S}


@app.post("/api/ws/{ws}/hil")
def hil_start(ws: str, req: HilReq):
    if not Path(TRAIN_PY).exists():
        raise HTTPException(500, f"학습용 파이썬이 없어요: {TRAIN_PY}")
    busy = _gpu_busy()
    if busy:
        raise HTTPException(409, f"이미 학습 중이에요 ({busy}). 끝나거나 멈춘 뒤에 시작하세요")
    if req.demos_folder:
        meta, _ = _demo_robot(_demo_folder(ws, req.demos_folder))
        st, req.key = {**meta["setup"], "tool": meta.get("tool") or meta["setup"].get("tool")}, f"{meta['robot']}/{meta['task']}"
    else:
        st = learn_setup_get(ws).get(req.key)
    if not st:
        raise HTTPException(400, "먼저 배치를 저장하세요")
    rid, task = req.key.split("/")
    if rid != "m1013" or task != "pick_place" or st.get("tool") not in ("gripper2f", None):
        raise HTTPException(400, "강화학습(HIL-SERL)은 지금 M1013 + 2지 그리퍼 픽앤플레이스만 돼요")
    r = next(x for x in ROBOTS if x["id"] == rid)
    jid = time.strftime("h%m%d-%H%M%S")
    jd = _hil_root(ws) / jid
    jd.mkdir(parents=True)
    nodes = nodes_near(ws, [*st["robot"]["p"][:2], 0], 2.2)
    (jd / "nodes.json").write_text(json.dumps([{"hulls": [np.asarray(h).tolist() for h in n["hulls"]], "vis": n.get("vis")} for n in nodes]))
    w = {**HC.REWARD, **{k: float(v) for k, v in (req.reward or {}).items() if k in HC.REWARD}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model, info = TE.build(r, task, st.get("tool"), st, nodes)
        sess = TE.TeleopSession(model, info, seed=0)
        sess.export_glb(jd / "scene.glb")
    n_demo = 0
    dd = _demo_folder(ws, req.demos_folder) if req.demos_folder else _demo_dir(ws, req.key, st)
    if req.use_demos and dd.exists():
        files = sorted(dd.glob("ep_*.npz"))
        if files:
            tr = HC.demos_to_transitions(files, info, w)
            np.savez(jd / "demos.npz", **tr); n_demo = len(files)
    job = {"key": req.key, "robot": r, "task": task, "tool": st.get("tool"), "setup": st, "hours": max(0.02, min(float(req.hours), 12)),
           "use_demos": bool(n_demo), "n_demo_eps": n_demo, "reward": w, "eval_n": max(5, min(int(req.eval_n), 100)),
           "created": time.time(), "bodies": sess.body_names(), "slot": info["slot"], "demos_folder": dd.name if n_demo else None}
    (jd / "job.json").write_text(json.dumps(job, ensure_ascii=False, default=str))
    log = open(jd / "log.txt", "w")
    p = subprocess.Popen([TRAIN_PY, "-m", "app.methods.hil_serl.learner", "--job", str(jd)], cwd=str(ROOT),
                         env={**os.environ, "PYTHONPATH": str(ROOT)}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    HIL_PROCS[jid] = p
    job["pid"] = p.pid
    (jd / "job.json").write_text(json.dumps(job, ensure_ascii=False, default=str))
    _hil_actor(ws, jd)
    return _hil_state(ws, jd)


@app.get("/api/ws/{ws}/hil_demos")
def hil_demos(ws: str, key: str):
    """이 로봇·동작으로 녹화한 시연 폴더들 (배치마다 하나). now = 지금 저장한 배치"""
    rid, task = key.split("/")
    st = learn_setup_get(ws).get(key)
    now = _demo_dir(ws, key, st).name if st else None
    out = []
    for d in sorted((W.DATA / ws / "demos").glob(f"{rid}__{task}__*")):
        n = len(list(d.glob("ep_*.npz")))
        if n and (d / "meta.json").exists():
            m = json.loads((d / "meta.json").read_text())
            g = (m["setup"].get("goal") or {}).get("p") or [0, 0, 0]
            out.append({"folder": d.name, "n": n, "now": d.name == now, "time": d.stat().st_mtime,
                        "goal_up": round(float(g[2]) - float(m["setup"]["robot"]["p"][2]), 2)})
    out.sort(key=lambda x: (not x["now"], -x["n"]))
    return {"folders": out, "now": now}


@app.get("/api/ws/{ws}/hil")
def hil_list(ws: str, key: str | None = None):
    out = []
    for jd in sorted(_hil_root(ws).glob("*"), reverse=True):
        if (jd / "job.json").exists():
            s = _hil_state(ws, jd, False)
            if key is None or s["key"] == key:
                out.append(s)
    return {"jobs": out}


@app.get("/api/ws/{ws}/hil/{job}")
def hil_get(ws: str, job: str):
    jd = _hil_root(ws) / Path(job).name
    if not (jd / "job.json").exists():
        raise HTTPException(404)
    s = _hil_state(ws, jd)
    if s["status"] in ("starting", "running", "eval") and job not in HIL_ACTORS:
        _hil_actor(ws, jd)                    # 서버를 다시 켰으면 로봇 쪽을 다시 붙임
    return s


@app.post("/api/ws/{ws}/hil/{job}/stop")
def hil_stop(ws: str, job: str):
    jd = _hil_root(ws) / Path(job).name
    if not (jd / "job.json").exists():
        raise HTTPException(404)
    (jd / "STOP").touch()
    return {"ok": True}


@app.get("/api/ws/{ws}/hil/{job}/scene.glb")
def hil_glb(ws: str, job: str):
    f = _hil_root(ws) / Path(job).name / "scene.glb"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="model/gltf-binary")


@app.websocket("/api/ws/{ws}/hil/{job}/live")
async def hil_live(websocket: WebSocket, ws: str, job: str):
    """학습 중인 로봇을 실제 속도로 보기 + 끼어들기. 받는 것: keys · intervene(on) · grip · watch. 보내는 것: init · frame"""
    await websocket.accept()
    jd = _hil_root(ws) / Path(job).name
    try:
        a = await asyncio.to_thread(_hil_actor, ws, jd)
        jb = json.loads((jd / "job.json").read_text())
    except Exception as e:
        await websocket.send_json({"type": "error", "msg": str(e)}); await websocket.close(); return
    a.viewers += 1
    await websocket.send_json({"type": "init", "glb": f"/api/ws/{ws}/hil/{jd.name}/scene.glb", "bodies": jb["bodies"], "slot": jb["slot"],
                               "tool": jb.get("tool"), "episode_s": HC.EPISODE_S})

    async def reader():
        while True:
            m = await websocket.receive_json()
            t = m.get("type")
            if t == "keys":
                a.keys = {k for k in m.get("down", []) if k in HIL_KEYS}
            elif t == "intervene":
                on = bool(m.get("on"))
                if on and not a.human:
                    a.hgrip = bool(a.view.get("grip"))
                a.human = on
            elif t == "grip" and a.human:
                a.hgrip = not a.hgrip
            elif t == "watch":
                a.watch_req = True
            elif t == "stop":
                return

    rd = asyncio.create_task(reader())
    try:
        last = None
        while not rd.done():
            v = a.view
            if v and v.get("f") is not None and v is not last:
                msg = {"type": "frame", "f": v["f"], "t": v["t"], "grip": v["grip"], "human": v["human"], "mode": v["mode"], "ep": v["ep"],
                       "phase": a.phase, "result": v.get("result")}
                if v.get("cams") is not (last or {}).get("cams"):
                    msg["cams"] = v["cams"]; msg["wkeys"] = v.get("wkeys"); msg["tkeys"] = v.get("tkeys")
                await websocket.send_json(msg)
                last = v
            else:
                await websocket.send_json({"type": "idle", "phase": a.phase})
            await asyncio.sleep(0.05)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        rd.cancel()
        a.viewers = max(0, a.viewers - 1)
        if a.viewers == 0:
            a.human = False; a.keys = set()


# ---------------------------------------------------------------- 검증
class RunReq(BaseModel):
    slot: dict
    n: int = 50
    scenarios: list[str] = ["base", "noise", "servo"]
    label: str | None = None
    policy: str = "base"        # "base" = 기본 Step 1 정책, "train:<job>" = 이어서 학습한 SAC, "act:<job>" = 모방학습 ACT
    setup: dict | None = None   # ACT: 배치 (없으면 학습 때 그대로). object·goal 만 바꿀 수 있음


def _policy_file(ws: str, policy: str) -> tuple[Path, dict]:
    """정책 이름 → (actor .npz, 리포트에 적을 정책 정보)"""
    if policy == "base":
        return ROOT / POLICY["file"], dict(POLICY)
    if policy.startswith("train:"):
        job = Path(policy[6:]).name
        d = _train_dir(ws, job)
        f = d / "best_actor.npz"
        if not f.exists():
            raise HTTPException(400, f"학습 결과 없음: {job}")
        tm = json.loads((d / "meta.json").read_text())
        return f, dict(POLICY, id=f"train_{job}", name=f"{POLICY['name']} · 이 트윈에서 이어서 학습 ({job})",
                       file=str(f.relative_to(ROOT)), trained=tm.get("summary"))
    if policy.startswith("pack:"):              # 외부 정책 꾸러미 (app/policies/pack.py)
        try:
            pm = PP.get_pack(policy[5:])
        except FileNotFoundError:
            raise HTTPException(400, "불러온 정책을 찾을 수 없어요")
        if not pm["passed"]:
            raise HTTPException(400, "검사를 통과하지 못한 정책이에요")
        it, src = pm["interface"], pm.get("source") or {}
        return PP.actor_path(pm["id"]), {"id": pm["id"], "name": pm["name"] + " · 외부 정책", "robot": it["robot"], "task": it["task_name"],
                                         "obs": it["obs"][str(pm["obs_dim"])] if str(pm["obs_dim"]) in it["obs"] else it["obs"][pm["obs_dim"]],
                                         "action": it["action"], "hz": it["hz"], "file": f"data/policies/{pm['id']}/actor.npz",
                                         "external": True, "source": src, "reported": pm.get("reported"), "pack_sha256": pm["sha256"][:12]}
    raise HTTPException(400, f"정책 확인: {policy}")


def _run_dir(ws: str, run: str) -> Path:
    return W.DATA / ws / "runs" / run


def _worker(ws: str, run: str, req: RunReq):
    st = RUNS[run]
    d = _run_dir(ws, run)
    try:
        st["stage"] = "트윈 충돌 형상 만들기"
        nodes = nodes_near(ws, [*req.slot["base"], 0], TR.REACH_RADIUS + 0.4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xml = TR.build_scene(req.slot, nodes, out_dir=d)
            st["stage"] = "MuJoCo 검증"

            def prog(done, total):
                st["done"], st["total"] = done, total
            rep = TR.run_validation(xml, scenarios=req.scenarios, n=req.n, out_dir=d, progress=prog,
                                    policy_path=_policy_file(ws, req.policy)[0])
        st.update(status="done", stage="끝", seconds=rep["seconds"])
    except Exception as e:
        st.update(status="error", error=f"{e}", trace=traceback.format_exc()[-1500:])
    meta = json.loads((d / "meta.json").read_text())
    meta.update({k: st[k] for k in ("status", "stage") if k in st}, error=st.get("error"))
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


ACT_SCEN = {"base": "기본 (학습 때와 같은 흔들기)", "pos5": "물체 위치 ±5 cm", "cam": "카메라 장착 오차 (1 cm · 2°)",
             "light": "조명 밝기 50~150 %", "mass": "물체 무게 2~3 배"}      # app/methods/act/eval.py 와 같게


def _act_worker(ws: str, run: str, d: Path):
    """ACT 검증: torch 가 있는 파이썬으로 따로 돌리고 progress.json 을 읽어 진행 상황을 옮긴다"""
    st = RUNS[run]
    log = open(d / "log.txt", "w")
    p = subprocess.Popen([TRAIN_PY, "-m", "app.methods.act.eval", "--run", str(d)], cwd=str(ROOT),
                         env={**os.environ, "PYTHONPATH": str(ROOT), "MUJOCO_GL": "egl"}, stdout=log, stderr=subprocess.STDOUT)
    st["stage"] = "MuJoCo 검증 (학습한 정책)"
    while p.poll() is None:
        time.sleep(0.5)
        try:
            pr = json.loads((d / "progress.json").read_text()); st["done"], st["total"] = pr.get("done", 0), pr.get("total", st["total"])
        except (OSError, ValueError):
            pass
    try:
        pr = json.loads((d / "progress.json").read_text())
    except (OSError, ValueError):
        pr = {"status": "error", "error": "검증 프로그램이 결과 없이 끝났어요 (log.txt)"}
    if pr.get("status") == "done":
        st.update(status="done", stage="끝")
    else:
        st.update(status="error", error=pr.get("error") or "검증 실패 (log.txt)")
    meta = json.loads((d / "meta.json").read_text())
    meta.update({k: st[k] for k in ("status", "stage") if k in st}, error=st.get("error"))
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def _act_prepare(ws: str, policy: str, req_setup: dict | None, d: Path, scenarios: list[str], n: int, seed0: int = 1000) -> dict:
    """ACT 검증·한 번 돌려 보기 공통: 폴더 d 에 run.json · nodes.json · robot.glb 를 만든다"""
    jd = _act_root(ws) / Path(policy[4:]).name
    if not (jd / "best.pt").exists():
        raise HTTPException(400, "그 학습에는 아직 정책(best.pt)이 없어요")
    job = json.loads((jd / "job.json").read_text())
    setup = dict(job["setup"])
    moved = []
    for k in ("object", "goal"):
        v = (req_setup or {}).get(k)
        if v and v.get("p") and v["p"] != setup.get(k, {}).get("p"):
            setup[k] = v; moved.append(k)
    rb = setup["robot"]
    slot = {"base": rb["p"][:2], "yaw": float(rb.get("yaw") or 0), "floor_z": float(rb["p"][2]),
            "yaw_deg": round(float(np.degrees(rb.get("yaw") or 0)), 1),
            "panel_center": (setup.get("object") or setup.get("goal") or rb)["p"]}
    d.mkdir(parents=True, exist_ok=True)
    nodes = nodes_near(ws, [*rb["p"][:2], 0], 2.2)
    (d / "nodes.json").write_text(json.dumps([{"hulls": [np.asarray(h).tolist() for h in nd["hulls"]], "vis": nd.get("vis")} for nd in nodes]))
    with warnings.catch_warnings():                      # 3D 재생용 몸 GLB (몸 이름은 검증 장면과 같음)
        warnings.simplefilter("ignore")
        model, info = TE.build(job["robot"], job["task"], job.get("tool"), setup, nodes)
        sess = TE.TeleopSession(model, info, seed=0)
        sess.export_glb(d / "robot.glb")
    bodies = sess.body_names()
    (d / "run.json").write_text(json.dumps({"job_dir": str(jd), "setup": setup, "scenarios": scenarios, "n": n, "seed0": seed0,
                                            "bodies": bodies}, ensure_ascii=False, default=str))
    return {"jd": jd, "job": job, "setup": setup, "moved": moved, "slot": slot, "bodies": bodies}


TRIES: dict[str, dict] = {}


class TryReq(BaseModel):
    policy: str                 # "act:<job>"
    setup: dict | None = None
    scenario: str = "base"


@app.post("/api/ws/{ws}/act_try")
def act_try(ws: str, req: TryReq):
    """검증 화면 3D 에서 '한 번 돌려 보기': 리포트 없이 한 회만 돌리고 재생 자료를 준다"""
    if req.scenario not in ACT_SCEN:
        raise HTTPException(400, "시나리오 확인")
    for t in TRIES.values():
        if t["status"] == "running":
            raise HTTPException(409, "이미 돌리는 중이에요")
    tid = time.strftime("t%H%M%S") + f"{int(time.time() * 1000) % 1000:03d}"
    d = W.DATA / ws / "tries" / tid
    shutil.rmtree(W.DATA / ws / "tries", ignore_errors=True)        # 지난 것은 남기지 않음
    seed = int(time.time()) % 100000
    pp = _act_prepare(ws, req.policy, req.setup, d, [req.scenario], 1, seed0=seed)
    TRIES[tid] = st = {"status": "running", "stage": "정책 불러오는 중", "slot": pp["slot"], "bodies": pp["bodies"], "moved": pp["moved"]}

    def run():
        p = subprocess.run([TRAIN_PY, "-m", "app.methods.act.eval", "--run", str(d)], cwd=str(ROOT),
                           env={**os.environ, "PYTHONPATH": str(ROOT), "MUJOCO_GL": "egl"}, capture_output=True, text=True)
        f = d / f"ep_{req.scenario}_000.json"
        if p.returncode == 0 and f.exists():
            st.update(status="done", stage="끝", ep=json.loads(f.read_text()))
        else:
            st.update(status="error", error=(p.stdout + p.stderr)[-600:])
    threading.Thread(target=run, daemon=True).start()
    return {"try": tid, "glb": f"/api/ws/{ws}/act_try/{tid}/robot.glb"}


@app.get("/api/ws/{ws}/act_try/{tid}")
def act_try_get(ws: str, tid: str):
    t = TRIES.get(tid)
    if not t:
        raise HTTPException(404)
    return t


@app.get("/api/ws/{ws}/act_try/{tid}/robot.glb")
def act_try_glb(ws: str, tid: str):
    f = W.DATA / ws / "tries" / Path(tid).name / "robot.glb"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="model/gltf-binary")


def _start_act_run(ws: str, req: RunReq) -> dict:
    bad = [x for x in req.scenarios if x not in ACT_SCEN]
    if bad or not req.scenarios:
        raise HTTPException(400, f"시나리오 확인: {bad}")
    jd = _act_root(ws) / Path(req.policy[4:]).name
    if not (jd / "best.pt").exists():
        raise HTTPException(400, "그 학습에는 아직 정책(best.pt)이 없어요")
    pr = _act_state(jd, False)
    wm = W.load_meta(ws)
    n = max(1, min(int(req.n), 200))
    with _lock:
        run = time.strftime("r%m%d-%H%M%S")
        while _run_dir(ws, run).exists():
            run += "x"
        d = _run_dir(ws, run)
        d.mkdir(parents=True)
    pp = _act_prepare(ws, req.policy, req.setup, d, req.scenarios, n)
    job, setup, moved, slot, r = pp["job"], pp["setup"], pp["moved"], pp["slot"], pp["job"]["robot"]
    fin = pr.get("final") or {}
    pinfo = {"id": f"act_{jd.name}", "key": req.policy,
             "name": f"모방학습 ACT · 시연 {pr['n_eps']}개 · {pr['hours']:g}시간 ({jd.name})" + (" · 배치 옮김: " + ", ".join({"object": "물체", "goal": "놓을 곳"}[k] for k in moved) if moved else ""),
             "robot": f"{r['name']} + {TOOLS[job['tool']]['name']}" if job.get("tool") in TOOLS else r["name"],
             "obs": "관절 6 + 손 + 상단·손목 카메라", "action": "관절 목표 6 + 손", "hz": round(1 / TE.CTRL_DT),
             "file": str((jd / "best.pt").relative_to(ROOT)), "sha256": _sha(jd / "best.pt")[:12],
             "trained": {"step": pr.get("step"), "final": fin}}
    meta = {"id": run, "ws": ws, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "slot": slot, "setup": setup, "moved": moved,
            "n": n, "scenarios": req.scenarios, "label": req.label, "kind": "act",
            "env": {"name": wm["name"], "version": wm["version"], "hash": wm["hash"]},
            "policy": pinfo, "engine": f"MuJoCo {TR.mujoco.__version__} · LeRobot ACT",
            "seeds": "회차 i → seed 1000 + i (시나리오마다 같은 물체 흔들기)", "status": "running"}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    RUNS[run] = {"status": "running", "stage": "준비", "done": 0, "total": n * len(req.scenarios)}
    threading.Thread(target=_act_worker, args=(ws, run, d), daemon=True).start()
    return {"run": run}


@app.post("/api/ws/{ws}/runs")
def start_run(ws: str, req: RunReq):
    if req.policy.startswith("act:"):
        return _start_act_run(ws, req)
    wm = W.load_meta(ws)
    bad = [s for s in req.scenarios if s not in TR.SCENARIOS]
    if bad or not req.scenarios:
        raise HTTPException(400, f"시나리오 확인: {bad}")
    n = max(1, min(int(req.n), 300))
    req.n = n
    with _lock:
        run = time.strftime("r%m%d-%H%M%S")
        while _run_dir(ws, run).exists():
            run += "x"
        d = _run_dir(ws, run)
        d.mkdir(parents=True)
    pol, pinfo = _policy_file(ws, req.policy)
    meta = {"id": run, "ws": ws, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "slot": req.slot,
            "n": n, "scenarios": req.scenarios, "label": req.label,
            "env": {"name": wm["name"], "version": wm["version"], "hash": wm["hash"]},
            "policy": pinfo | {"sha256": _sha(pol)[:12], "key": req.policy}, "engine": f"MuJoCo {TR.mujoco.__version__}",
            "seeds": "회차 i → seed 1000 + i (시나리오마다 같은 목표)", "status": "running"}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    RUNS[run] = {"status": "running", "stage": "준비", "done": 0, "total": n * len(req.scenarios)}
    threading.Thread(target=_worker, args=(ws, run, req), daemon=True).start()
    return {"run": run}


@app.get("/api/ws/{ws}/runs")
def list_runs(ws: str):
    d = W.DATA / ws / "runs"
    out = []
    if d.exists():
        for r in sorted(d.iterdir(), reverse=True):
            mf = r / "meta.json"
            if not mf.exists():
                continue
            m = json.loads(mf.read_text())
            rp = r / "report.json"
            if rp.exists():
                m["summary"] = json.loads(rp.read_text())["summary"]
            out.append(m)
    return out


@app.get("/api/runs/{ws}/{run}")
def run_status(ws: str, run: str):
    d = _run_dir(ws, run)
    if not d.exists():
        raise HTTPException(404)
    meta = json.loads((d / "meta.json").read_text())
    live = RUNS.get(run)
    if live:
        meta.update(live)
    rp = d / "report.json"
    if rp.exists() and meta.get("status") != "error":
        meta["status"] = "done"
        meta["report"] = json.loads(rp.read_text())
    elif not live and meta.get("status") == "running":
        meta["status"] = "error"
        meta["error"] = "서버가 다시 시작되어 중단됨"
    return meta


@app.get("/api/runs/{ws}/{run}/ep/{ep}")
def run_episode(ws: str, run: str, ep: str):
    f = _run_dir(ws, run) / f"ep_{Path(ep).name}.json"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f, media_type="application/json")


@app.get("/api/runs/{ws}/{run}/robot.glb")
def run_robot(ws: str, run: str):
    f = _run_dir(ws, run) / "robot.glb"
    if not f.exists():
        raise HTTPException(404)
    return FileResponse(f)


# ---------------------------------------------------------------- 학습
# 로봇 목록. 모델 파일이 이 PC 에 있으면 고를 수 있음 (available), 학습 환경까지 있으면 trainable
MM = Path(os.environ.get("DTP_MM", Path.home() / "Robot/Modu/project/mobile_manipulation"))
DSR = MM / "assets/doosan_r100_m1013/dsr_description2"
TB3 = Path("/opt/ros/humble/share/turtlebot3_description/urdf")
ROBOTS = [
    # 로봇팔
    {"id": "m1013", "kind": "arm", "foot": [-0.12, 0.12, -0.12, 0.12], "reach": 1.3, "name": "M1013", "desc": "두산 · 6축 · 가반 10 kg", "dof": 6, "format": "MJCF", "model": DSR / "mujoco_models/m1013/m1013.xml"},
    {"id": "so101", "kind": "arm", "name": "SO-101", "desc": "LeRobot · 5축 + 그리퍼", "dof": 6, "format": "URDF", "model": Path.home() / "lerobot_tools/so101/so101_new_calib.urdf"},
    {"id": "m1509", "kind": "arm", "name": "M1509", "desc": "두산 · 6축 · 가반 15 kg", "dof": 6, "format": "URDF", "model": DSR / "meshes/m1509_white"},
    {"id": "a0509", "kind": "arm", "name": "A0509", "desc": "두산 · 소형 6축", "dof": 6, "format": "URDF", "model": DSR / "meshes/a0509_white"},
    {"id": "ur5e", "kind": "arm", "name": "UR5e", "desc": "Universal Robots · 6축", "dof": 6, "format": "MJCF", "model": None},
    {"id": "panda", "kind": "arm", "name": "Franka Panda", "desc": "Franka · 7축", "dof": 7, "format": "MJCF", "model": None},
    # 모바일 로봇
    {"id": "r100", "kind": "mobile", "foot": [-0.45, 0.47, -0.32, 0.32], "name": "R100", "desc": "두산 · 메카넘 · 전방향", "dof": 3, "format": "MJCF", "model": MM / "assets/mjcf/r100_m1013.xml"},
    {"id": "tb3_burger", "kind": "mobile", "foot": [-0.1, 0.05, -0.09, 0.09], "name": "TurtleBot3 Burger", "desc": "차동 구동 · 라이다", "dof": 2, "format": "URDF", "model": TB3 / "turtlebot3_burger.urdf"},
    {"id": "tb3_waffle", "kind": "mobile", "foot": [-0.2, 0.08, -0.15, 0.15], "name": "TurtleBot3 Waffle", "desc": "차동 구동 · 라이다 · 카메라", "dof": 2, "format": "URDF", "model": TB3 / "turtlebot3_waffle.urdf"},
    # 모바일 매니퓰레이터
    {"id": "r100_m1013", "kind": "mm", "foot": [-0.45, 0.47, -0.32, 0.32], "reach": 1.3, "name": "R100 + M1013", "desc": "메카넘 주행 + 6축 팔", "dof": 9, "format": "MJCF", "model": ROOT / "app/sim/assets/mjcf/r100_m1013.xml",
     "trainable": True, "policy": "Step 1 정렬 정책 (SAC)"},
]
ROBOT_KINDS = {"arm": "로봇팔", "mobile": "모바일 로봇", "mm": "모바일 매니퓰레이터"}
# 로봇 종류별 동작 (학습 화면 [2]). place = [4] 트윈에서 놓을 것, trained = 이미 학습된 정책이 있는 로봇
TASKS = {
    "arm": [
        {"id": "reach", "tool": "pointer", "name": "리칭", "desc": "툴 끝을 목표 점으로", "place": [{"k": "robot", "n": "로봇 자리"}, {"k": "target", "n": "목표 점"}]},
        {"id": "pick_place", "tool": "gripper2f", "tools_ok": ["gripper2f", "suction"], "name": "픽앤플레이스", "desc": "물체를 집어 다른 곳에 놓기", "place": [{"k": "robot", "n": "로봇 자리"}, {"k": "object", "n": "집을 물체"}, {"k": "goal", "n": "놓을 곳"}]},
        {"id": "push", "tool": "pointer", "name": "밀기", "desc": "물체를 목표 위치까지 밀기", "place": [{"k": "robot", "n": "로봇 자리"}, {"k": "object", "n": "물체"}, {"k": "goal", "n": "목표 위치"}]},
        {"id": "screw", "tool": "screw", "tools_ok": ["screw"], "name": "나사 체결", "desc": "다가가기 → 끼우기 → 돌리기", "place": [{"k": "robot", "n": "로봇 자리"}, {"k": "target", "n": "나사 구멍"}]},
    ],
    "mobile": [
        {"id": "nav_ab", "name": "A → B 이동", "desc": "라이다로 장애물을 피하며 목표까지", "place": [{"k": "robot", "n": "출발 A"}, {"k": "goal", "n": "도착 B"}]},
        {"id": "patrol", "name": "순찰", "desc": "여러 지점을 차례로 돌기", "place": [{"k": "robot", "n": "출발"}, {"k": "points", "n": "돌 지점들"}]},
    ],
    "mm": [
        {"id": "align", "tool": "pointer", "tools_ok": ["pointer"], "name": "패널 점 정렬", "desc": "벽·패널의 점 정면 5 cm 앞으로", "place": [{"k": "face", "n": "로봇 자리 (설비 면)"}], "trained": ["r100_m1013"]},
        {"id": "nav_align", "tool": "pointer", "name": "이동 후 정렬", "desc": "A 에서 설비 앞까지 주행한 뒤 정렬", "place": [{"k": "robot", "n": "출발 A"}, {"k": "face", "n": "설비 면"}]},
        {"id": "pick_place", "tool": "gripper2f", "tools_ok": ["gripper2f", "suction"], "name": "픽앤플레이스", "desc": "주행해서 물체를 집어 옮기기", "place": [{"k": "robot", "n": "출발 A"}, {"k": "object", "n": "집을 물체"}, {"k": "goal", "n": "놓을 곳"}]},
    ],
}


def _robot_public(r: dict) -> dict:
    m = r.get("model")
    return {k: v for k, v in r.items() if k != "model"} | {
        "available": RM.model_ok(r), "trainable": bool(r.get("trainable")),
        "source": str(m).replace(str(Path.home()), "~") if m else None}


def _twin_robots(ws: str) -> list[dict]:
    """워크스페이스(.zip)에 들어 있는 로봇: manifest 의 class=robot 형상 + robot_slots 의 hint_robot"""
    wm = W.load_meta(ws)
    mfs = sorted((W.DATA / ws / "raw").glob("**/manifest.json"), key=lambda p: len(p.parts))
    mf = json.loads(mfs[0].read_text()) if mfs else {}
    out = []
    by_asset = {}
    for z in wm.get("zones", []):
        by_asset.setdefault(z.get("asset"), []).append(z)
    for a in mf.get("assets") or []:
        if a.get("class") != "robot":
            continue
        pl = by_asset.get(a["id"], [])
        known = next((r for r in ROBOTS if r["id"] in a["id"].lower().replace("-", "_")), None)
        out.append({"id": "twin:" + a["id"], "kind": "twin", "name": a.get("label") or a["id"], "asset": a["id"],
                    "desc": f"트윈 형상 · 배치 {len(pl)}곳 · 관절 없음", "placements": [z["name"] for z in pl],
                    "size": a.get("size"), "maps_to": known["id"] if known else None, "available": True, "trainable": False})
    for s in wm.get("robot_slots") or []:
        h = s.get("hint_robot")
        if h and not any(o.get("maps_to") == h for o in out):
            known = next((r for r in ROBOTS if r["id"] == h), None)
            out.append({"id": "slot:" + s.get("id", h), "kind": "twin", "name": known["name"] if known else h,
                        "desc": f"로봇 자리 {s.get('id', '')} 의 원래 로봇", "maps_to": h if known else None,
                        "available": True, "trainable": False})
    return out


@app.get("/api/ws/{ws}/robots")
def ws_robots(ws: str):
    return {"kinds": ROBOT_KINDS, "robots": [_robot_public(r) for r in ROBOTS], "twin": _twin_robots(ws), "tasks": TASKS,
            "tools": TOOLS, "tool_robots": list(RM.FLANGE)}


@app.get("/api/robots/{rid}/preview.glb")
def robot_model_preview(rid: str, tool: str | None = None):
    """로봇 모델 미리보기 (시작 자세, Z-up). 처음 한 번 만들고 data/cache 에 둠"""
    r = next((x for x in ROBOTS if x["id"] == rid), None)
    if not r or not RM.model_ok(r):
        raise HTTPException(404, "모델 없음")
    tool = tool if tool in TOOLS and rid in RM.FLANGE else None
    f = CACHE / f"robot_{rid}{'_' + tool if tool else ''}.glb"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = RM.export_glb(r, f, tool)
        f.with_suffix(".json").write_text(json.dumps(info))
    return FileResponse(f, media_type="model/gltf-binary")


SAC_INIT = ROOT / "app/models/step1_sac"
TRAIN_PY = os.environ.get("DTP_TRAIN_PYTHON") or str(Path.home() / "Robot/Modu/project/mobile_manipulation/.venv/bin/python")
TRAIN_RAND = {"servo": "서보(관절 감쇠) 흔들기", "noise": "목표 추정 잡음 σ 3 mm"}
TRAINS: dict[str, subprocess.Popen] = {}


@app.get("/api/robots")
def robots():
    return {"robots": [_robot_public(r) for r in ROBOTS], "task": {"id": "step1_align", "name": "패널 점 정렬", "desc": POLICY["task"]},
            "policy": POLICY, "randomize": TRAIN_RAND,
            "trainer": {"python": TRAIN_PY, "ok": Path(TRAIN_PY).exists() and (SAC_INIT / "model.safetensors").exists()}}


def _train_dir(ws: str, job: str) -> Path:
    return W.DATA / ws / "train" / job


class TrainReq(BaseModel):
    slot: dict
    minutes: float = 10
    randomize: list[str] = ["servo", "noise"]
    robot: str = "r100_m1013"


def _train_running() -> str | None:
    for k, p in list(TRAINS.items()):
        if p.poll() is None:
            return k
    return None


@app.post("/api/ws/{ws}/train")
def start_train(ws: str, req: TrainReq):
    wm = W.load_meta(ws)
    if not any(r["id"] == req.robot and r.get("trainable") for r in ROBOTS):
        raise HTTPException(400, "이 로봇은 아직 학습 환경이 없음")
    if not Path(TRAIN_PY).exists() or not (SAC_INIT / "model.safetensors").exists():
        raise HTTPException(500, f"학습 환경 없음: {TRAIN_PY} · {SAC_INIT}")
    if _train_running():
        raise HTTPException(409, "다른 학습이 진행 중 (한 번에 하나)")
    rand = [r for r in req.randomize if r in TRAIN_RAND]
    minutes = max(1.0, min(float(req.minutes), 60.0))
    job = time.strftime("t%m%d-%H%M%S")
    d = _train_dir(ws, job)
    d.mkdir(parents=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xml = TR.build_scene(req.slot, nodes_near(ws, [*req.slot["base"], 0], TR.REACH_RADIUS + 0.4), out_dir=d)
    meta = {"id": job, "ws": ws, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "slot": req.slot, "robot": req.robot,
            "minutes": minutes, "randomize": rand, "method": "강화학습 SAC · Step 1 정책에서 이어서",
            "init": {"name": POLICY["name"], "sha256": _sha(SAC_INIT / "model.safetensors")[:12]},
            "env": {"name": wm["name"], "version": wm["version"], "hash": wm["hash"]}}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log = open(d / "log.txt", "w")
    TRAINS[job] = subprocess.Popen(
        [TRAIN_PY, "-m", "app.methods.sac.finetune", "--scene", str(xml), "--init", str(SAC_INIT), "--out", str(d),
         "--minutes", str(minutes), "--randomize", ",".join(rand)],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    return {"job": job}


def _train_state(ws: str, job: str) -> dict:
    d = _train_dir(ws, job)
    m = json.loads((d / "meta.json").read_text())
    pf = d / "progress.json"
    m["progress"] = json.loads(pf.read_text()) if pf.exists() else None
    p = TRAINS.get(job)
    st = (m["progress"] or {}).get("status")
    if p is not None and p.poll() is None:
        m["status"] = "running" if m["progress"] else "starting"
    elif st == "done":
        m["status"] = "done"
    else:
        m["status"] = "error"
        tail = (d / "log.txt").read_text()[-1200:] if (d / "log.txt").exists() else ""
        m["error"] = "학습 프로그램이 멈춤" + ("" if p is not None else " (서버가 다시 시작됨)")
        m["log"] = tail
    m["has_policy"] = (d / "best_actor.npz").exists() and st == "done"
    return m


@app.get("/api/ws/{ws}/train")
def list_train(ws: str):
    d = W.DATA / ws / "train"
    if not d.exists():
        return []
    return [_train_state(ws, j.name) for j in sorted(d.iterdir(), reverse=True) if (j / "meta.json").exists()]


@app.get("/api/train/{ws}/{job}")
def train_status(ws: str, job: str):
    if not (_train_dir(ws, Path(job).name) / "meta.json").exists():
        raise HTTPException(404)
    return _train_state(ws, Path(job).name)


@app.post("/api/train/{ws}/{job}/stop")
def train_stop(ws: str, job: str):
    d = _train_dir(ws, Path(job).name)
    if not d.exists():
        raise HTTPException(404)
    (d / "STOP").write_text("1")
    return {"ok": True}


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")
app.mount("/demo", StaticFiles(directory=ROOT / "docs/mockup", html=True), name="demo")
