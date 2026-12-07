"""학습한 ACT 정책을 트윈에서 검증 (검증 화면 → 서버가 따로 띄움, torch 가 있는 파이썬).

  python -m app.methods.act.eval --run <검증 폴더>

검증 폴더 (서버가 만듦):
  run.json    정책(학습 폴더)·배치(학습 때 그대로 또는 옮김)·시나리오·횟수·body 이름
  nodes.json  로봇 주변 트윈 부품
결과 (기존 검증 리포트와 같은 모양 → 리포트 화면·3D 재생 그대로):
  ep_<시나리오>_<번호>.json  회차 기록 (10 Hz 몸 자세 frames, 손끝 tip)
  report.json                시나리오별 요약
  progress.json              진행 (done / total)

시나리오 (회차 i → 시드 1000 + i, 시나리오마다 같은 물체 흔들기):
  base   학습 때와 같음 (물체 ±2 cm · ±15°)
  pos5   물체 위치 ±5 cm 더
  cam    카메라 장착 오차 (위치 σ 1 cm, 각도 σ 2°) — 실물 카메라를 똑같이 달 수 없음
  light  조명 밝기 50~150 %
  mass   물체 무게 2~3 배
팔·손이 트윈 설비에 닿으면 그 자리에서 실패 (설비 충돌).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch

from app.sim import task_env as TE
from app.methods.act import train as A

SCENARIOS = {"base": "기본 (학습 때와 같은 흔들기)", "pos5": "물체 위치 ±5 cm", "cam": "카메라 장착 오차 (1 cm · 2°)",
             "light": "조명 밝기 50~150 %", "mass": "물체 무게 2~3 배"}


def load_policy(job_dir: Path, device):
    ck = torch.load(job_dir / "best.pt", map_location=device, weights_only=False)
    pol = A.make_policy(device)
    pol.load_state_dict(ck["state_dict"]); pol.eval()
    return pol, {k: np.array(v) for k, v in ck["stats"].items()}


def _small_rot(rng, deg):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    q = np.zeros(4); mujoco.mju_axisAngle2Quat(q, ax, np.radians(rng.normal(0, deg)))
    return q


def perturb(m: mujoco.MjModel, sess, sc: str, rng):
    """시나리오대로 모델·장면을 바꾸고, 되돌리는 함수를 준다"""
    undo = []
    if sc == "cam":
        for name in A.CAMS:
            c = m.camera(name).id
            p0, q0 = m.cam_pos[c].copy(), m.cam_quat[c].copy()
            m.cam_pos[c] = p0 + np.clip(rng.normal(0, 0.01, 3), -0.025, 0.025)
            q = np.zeros(4); mujoco.mju_mulQuat(q, q0, _small_rot(rng, 2.0)); m.cam_quat[c] = q
            undo.append(lambda c=c, p0=p0, q0=q0: (m.cam_pos.__setitem__(c, p0), m.cam_quat.__setitem__(c, q0)))
    elif sc == "light":
        f = rng.uniform(0.5, 1.5)
        hd, ha, ld = m.vis.headlight.diffuse.copy(), m.vis.headlight.ambient.copy(), m.light_diffuse.copy()
        m.vis.headlight.diffuse = hd * f; m.vis.headlight.ambient = ha * f; m.light_diffuse[:] = ld * f

        def u():
            m.vis.headlight.diffuse = hd; m.vis.headlight.ambient = ha; m.light_diffuse[:] = ld
        undo.append(u)
    elif sc == "mass" and sess.obj is not None:
        b = sess.obj; f = rng.uniform(2, 3)
        m0, i0 = m.body_mass[b], m.body_inertia[b].copy()
        m.body_mass[b] = m0 * f; m.body_inertia[b] = i0 * f
        undo.append(lambda: (m.body_mass.__setitem__(b, m0), m.body_inertia.__setitem__(b, i0)))
    if sc == "pos5" and sess.objq is not None:
        sess.d.qpos[sess.objq:sess.objq + 2] += rng.uniform(-0.05, 0.05, 2)
        sess.d.qvel[:] = 0
        mujoco.mj_forward(m, sess.d)
        for _ in range(50):
            mujoco.mj_step(m, sess.d)
    return lambda: [f() for f in undo]


@torch.no_grad()
def episode(pol, stats, model, info, sc, seed, device):
    rng = np.random.default_rng(seed + 7919)
    sess = TE.TeleopSession(model, info, seed=seed); sess.record_images = False
    undo = perturb(model, sess, sc, rng)
    pol.reset()
    frames, tip, k = [sess.frame()], [sess.tcp_pos().round(4).tolist()], 0
    reason, hit, out = None, None, None
    try:
        while True:
            ims = sess.images()
            b = {"observation.state": torch.tensor((sess.state() - stats["state_mean"]) / stats["state_std"], dtype=torch.float32, device=device)[None]}
            for c in A.CAMS:
                b[f"observation.images.{c}"] = A.img_tensor(ims[c][None], device)
            a = pol.select_action(b)[0].cpu().numpy() * stats["action_std"] + stats["action_mean"]
            h = sess.step_action(a); k += 1
            if k % 2 == 0:                                   # 10 Hz (리포트 재생과 같음)
                frames.append(sess.frame()); tip.append(sess.tcp_pos().round(4).tolist())
            if h:
                reason, hit, out = "twin_collision", "트윈 설비", "fail"
                break
            out, msg = sess.outcome()
            if out:
                if out != "success":
                    reason = "drop" if "떨어" in msg else "timeout40"
                break
    finally:
        undo()
    err = None
    if sess.objq is not None and info.get("goal") is not None:
        err = round(float(np.hypot(*(sess.d.qpos[sess.objq:sess.objq + 2] - np.array(info["goal"][:2])))) * 1000, 1)
    return {"seed": seed, "scenario": sc, "success": out == "success", "reason": reason, "hit": hit,
            "time": round(sess.t, 2), "lateral_mm": err, "frames": frames, "tip": tip}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    d = Path(ap.parse_args().run)
    spec = json.loads((d / "run.json").read_text())
    prog = lambda **kw: (d / "progress.json").write_text(json.dumps(kw))
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        job = json.loads((Path(spec["job_dir"]) / "job.json").read_text())
        nodes = [{"hulls": [np.array(h) for h in n["hulls"]], "vis": n.get("vis")} for n in json.loads((d / "nodes.json").read_text())]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, info = TE.build(job["robot"], job["task"], job.get("tool"), spec["setup"], nodes)
        pol, stats = load_policy(Path(spec["job_dir"]), device)
        scen, n, seed0 = spec["scenarios"], int(spec["n"]), int(spec.get("seed0", 1000))
        total, done, t0, rows = n * len(scen), 0, time.time(), []
        prog(status="running", done=0, total=total)
        for sc in scen:
            for i in range(n):
                ep = episode(pol, stats, model, info, sc, seed0 + i, device)
                eid = f"{sc}_{i:03d}"
                (d / f"ep_{eid}.json").write_text(json.dumps({"id": eid, **ep}))
                rows.append({k: v for k, v in ep.items() if k not in ("frames", "tip")} | {"id": eid})
                done += 1
                prog(status="running", done=done, total=total)
        summary = {}
        for sc in scen:
            r = [x for x in rows if x["scenario"] == sc]; s = [x for x in r if x["success"]]
            reasons = {}
            for x in r:
                if not x["success"]:
                    reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
            summary[sc] = {"label": SCENARIOS[sc], "n": len(r), "success": len(s), "rate": round(len(s) / len(r), 3),
                           "time_mean": round(float(np.mean([x["time"] for x in s])), 2) if s else None,
                           "lateral_mean_mm": round(float(np.mean([x["lateral_mm"] for x in s if x["lateral_mm"] is not None])), 1) if s else None,
                           "fail_reasons": reasons}
        report = {"summary": summary, "episodes": rows, "seconds": round(time.time() - t0, 1), "bodies": spec["bodies"],
                  "control_dt": TE.CTRL_DT * 2, "err_label": "놓은 곳 오차", "kind": "act"}
        (d / "report.json").write_text(json.dumps(report, ensure_ascii=False))
        prog(status="done", done=done, total=total)
    except Exception as e:
        prog(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        raise


if __name__ == "__main__":
    main()
