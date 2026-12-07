"""HIL-SERL 로봇 쪽 (actor) — 서버 안 스레드. 학습기(app/methods/hil_serl/learner.py)와 파일로 주고받는다.

- 정책(actor.npz, 학습기가 계속 새로 씀)으로 한 판씩 돌리고 전이를 transitions/c_NNNNNN.npz 로 보낸다
- 웹 화면이 붙어 있으면 실제 속도(20 Hz)로 돌리고 카메라 영상을 만든다 → 사람이 Space 로 끼어들어 키보드로 조종 (그 행동이 기록됨)
  화면이 없으면 빠르게 (영상 없이)
- 학습기가 끝나면(learner_done) 정해진 횟수만큼 정책 평균 행동으로 평가 → final.json
- 회차 기록 episodes.jsonl (성공 · 사람 개입 · 설비 닿음 · 보상 합)
"""
from __future__ import annotations

import json
import os
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from app.methods.hil_serl import common as H
from app.sim import task_env as TE


class HilActor(threading.Thread):
    def __init__(self, job_dir: Path, model, info, cfg: dict):
        super().__init__(daemon=True)
        self.dir, self.model, self.info, self.cfg = Path(job_dir), model, info, cfg
        self.w = {**H.REWARD, **(cfg.get("reward") or {})}
        self.tdir = self.dir / "transitions"; self.tdir.mkdir(exist_ok=True)
        self.viewers = 0
        self.keys: set[str] = set()
        self.human = False            # 사람이 조종 중
        self.hgrip = False            # 사람 조종 때 손 상태 (G 로 바꿈)
        self.watch_req = False        # 학습이 끝난 뒤 "한 번 보기"
        self.view: dict = {}
        self.phase = "train"          # train → eval → done | error
        self.error = None
        self.stop_flag = False
        self.pol, self.pol_mtime = None, 0.0
        self.buf = {k: [] for k in ("obs", "act", "rew", "next_obs", "done", "human")}
        self.chunk = len(list(self.tdir.glob("c_*.npz")))
        self.ep_i = sum(1 for _ in open(self.dir / "episodes.jsonl")) if (self.dir / "episodes.jsonl").exists() else 0
        self.steps = 0
        self.recent: list[int] = []   # 최근 회차 정책 혼자 성공 (1/0) → 가장 잘한 때 정책을 best_actor.npz 로
        self.best_rate = -1.0

    # ---------- 정책
    def _reload(self):
        """학습 중엔 학습기가 새로 쓴 actor.npz, 끝난 뒤엔 고른 정책 policy.npz. 평가 중엔 그대로"""
        if self.phase == "eval":
            return
        f = self.dir / ("policy.npz" if self.phase == "done" and (self.dir / "policy.npz").exists() else "actor.npz")
        try:
            mt = (str(f), f.stat().st_mtime)
        except OSError:
            return
        if mt != self.pol_mtime:
            try:
                self.pol = H.NumpyActor(f); self.pol_mtime = mt
            except Exception:          # 쓰는 중이면 다음에
                pass

    # ---------- 전이 보내기
    def _flush(self):
        if not self.buf["rew"]:
            return
        arr = {k: np.asarray(v, np.float32) for k, v in self.buf.items()}
        tmp = self.tdir / f"_c_{self.chunk:06d}.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, self.tdir / f"c_{self.chunk:06d}.npz")
        self.chunk += 1
        self.buf = {k: [] for k in self.buf}

    # ---------- 한 판
    def _obs(self, sess, obj0z, noise):
        obj = sess.obj_pos() + noise
        return H.obs_vec(sess.d.qpos[sess.qadr], sess.grip_closed, sess.tcp_pos(), sess.v / TE.SPEED, obj,
                         self.info["goal"], obj0z)

    def episode(self, sess, rng, mode="train") -> dict:
        """mode: train (정책 샘플 + 사람 개입, 전이 보냄) · eval (평균 행동, 빠르게) · watch (평균 행동, 실제 속도로 보여 주기)"""
        sess.reset()
        size, goal = float(self.info["obj_size"]), self.info["goal"]
        obj0z = float(sess.obj_pos()[2])
        noise = rng.normal(0, H.OBJ_NOISE, 3)          # 카메라로 추정한 물체 위치 (한 판 동안 같은 어긋남)
        obs = self._obs(sess, obj0z, noise)
        ret, n_h, n, reason, ok, hit_any = 0.0, 0, 0, "timeout20", False, False
        nxt = time.monotonic()
        while True:
            self._reload()
            live = self.viewers > 0 and mode != "eval"
            human = mode == "train" and self.human and live
            if human:
                a = H.keys_to_action(self.keys, self.hgrip)
            elif self.pol is not None:
                a = self.pol(obs, rng, deterministic=mode != "train")
            else:
                a = np.zeros(4)
            grip = a[3] > 0
            p0 = H.phi(sess.tcp_pos(), sess.obj_pos(), goal, sess.grip_closed, obj0z, size)
            hit = False
            for k in range(H.TICKS):
                hit = sess.step_vel(a, grip) or hit
                if live:
                    self.view = {"f": sess.frame(), "t": round(sess.t, 2), "grip": bool(sess.grip_closed), "human": human, "mode": mode,
                                 "ep": self.ep_i, "cams": self.view.get("cams")}
                    if k == H.TICKS - 1:
                        self.view["cams"] = sess.jpegs(); self.view["wkeys"] = sess.cam_keys("wrist"); self.view["tkeys"] = sess.cam_keys("top")
                    nxt += TE.CTRL_DT
                    time.sleep(max(0.0, nxt - time.monotonic()))
                    if time.monotonic() - nxt > 0.5:
                        nxt = time.monotonic()
                if hit:
                    break
            if not live:
                time.sleep(0.0005)                            # 서버가 다른 요청도 받게
                nxt = time.monotonic()
            res, why = sess.outcome()
            event = "hit" if hit else "success" if res == "success" else "drop" if res == "fail" and "떨어" in why else None
            p1 = H.phi(sess.tcp_pos(), sess.obj_pos(), goal, sess.grip_closed, obj0z, size)
            r, done = H.reward(p0, p1, event, self.w)
            nobs = self._obs(sess, obj0z, noise)
            if mode == "train":
                for k_, v_ in (("obs", obs), ("act", a), ("rew", r), ("next_obs", nobs), ("done", float(done)), ("human", float(human))):
                    self.buf[k_].append(v_)
                self.steps += 1
            ret += r; n += 1; n_h += int(human); obs = nobs
            if hit:
                hit_any = True
            if done:
                ok = event == "success"; reason = None if ok else {"hit": "twin_collision", "drop": "drop"}[event]
                break
            if sess.t >= H.EPISODE_S:
                break
            if self.stop_flag:
                break
        if mode == "train" and (len(self.buf["rew"]) >= 400 or n_h):
            self._flush()
        return {"success": ok, "reason": reason, "hit": hit_any, "human": n_h, "steps": n, "ret": round(ret, 2),
                "time": round(sess.t, 2)}

    def run(self):
        try:
            sess = TE.TeleopSession(self.model, self.info, seed=int(self.cfg.get("seed", 0)))
            sess.record_images = False
            rng = np.random.default_rng(int(time.time()))
            while not self.stop_flag:
                st = self._learner_state()
                if st == "error":
                    self.phase = "error"; self.error = "학습기 오류 (progress.json)"
                    return
                if self.phase == "train" and st == "learner_done":
                    self._flush()
                    self.phase = "eval"; self._eval(sess)
                    self.phase = "done"
                if self.phase == "done":
                    if self.watch_req and self.viewers > 0:
                        self.watch_req = False
                        r = self.episode(sess, np.random.default_rng(int(time.time())), mode="watch")
                        self.view["result"] = r
                    else:
                        time.sleep(0.1)
                    continue
                r = self.episode(sess, rng, mode="train")
                r |= {"i": self.ep_i, "at": round(time.time(), 1)}
                with open(self.dir / "episodes.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
                self.ep_i += 1
                self._track_best(r)
                if self.viewers > 0:
                    self.view["result"] = r
        except Exception as e:
            self.phase = "error"; self.error = f"{type(e).__name__}: {e}"
            (self.dir / "actor_error.txt").write_text(traceback.format_exc())

    def _track_best(self, r):
        """강화학습은 성공률이 오르내림 → 최근 30회 정책 혼자 성공률이 가장 높을 때 정책을 따로 둔다"""
        self.recent.append(int(r["success"] and not r["human"]))
        self.recent = self.recent[-30:]
        if len(self.recent) == 30:
            rate = sum(self.recent) / 30
            if rate > self.best_rate and rate > 0 and self.pol is not None:
                self.best_rate = rate
                np.savez(self.dir / "best_actor.tmp.npz", **self.pol.p)
                os.replace(self.dir / "best_actor.tmp.npz", self.dir / "best_actor.npz")
                (self.dir / "best.json").write_text(json.dumps({"rate": rate, "episode": self.ep_i}))

    def _learner_state(self) -> str:
        if (self.dir / "learner_done").exists():
            return "learner_done"
        try:
            return json.loads((self.dir / "progress.json").read_text()).get("status", "running")
        except (OSError, ValueError):
            return "running"

    def _eval(self, sess):
        """마지막 정책과 가장 잘한 때 정책을 같은 시드로 n 회씩 → 나은 것을 policy.npz 로 (같으면 설비 닿음 적은 것, 그다음 마지막)"""
        n = int(self.cfg.get("eval_n", 20))
        self._reload()
        cands = [("last", self.dir / "actor.npz")] + ([("best", self.dir / "best_actor.npz")] if (self.dir / "best_actor.npz").exists() else [])
        res, total, done = {}, n * len(cands), 0
        for name, f in cands:
            self.pol = H.NumpyActor(f)
            rows = []
            for i in range(n):
                sess.rng = np.random.default_rng(8000 + i)          # 물체 시작 위치도 후보끼리 같게
                rows.append(self.episode(sess, np.random.default_rng(8000 + i), mode="eval")); done += 1
                (self.dir / "eval_progress.json").write_text(json.dumps({"done": done, "total": total}))
            res[name] = rows
        key = lambda k: (sum(x["success"] for x in res[k]), -sum(x["hit"] for x in res[k]), k == "last")
        pick = max(res, key=key)
        import shutil
        shutil.copy(dict(cands)[pick], self.dir / "policy.npz")
        self.pol = H.NumpyActor(self.dir / "policy.npz")
        rows = res[pick]
        s = [x for x in rows if x["success"]]
        fin = {"n": n, "success": len(s), "hits": sum(1 for x in rows if x["hit"]),
               "mean_time": round(float(np.mean([x["time"] for x in s])), 2) if s else None,
               "reasons": {k: sum(1 for x in rows if x["reason"] == k) for k in {x["reason"] for x in rows if not x["success"]}},
               "episodes": rows, "picked": pick,
               "compare": {k: sum(x["success"] for x in v) for k, v in res.items()}}
        (self.dir / "final.json").write_text(json.dumps(fin, ensure_ascii=False))
