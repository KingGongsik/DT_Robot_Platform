"""HIL-SERL 학습기 (GPU, torch). 서버가 따로 띄움 (학습용 파이썬 = mobile_manipulation/.venv).

    python -m app.methods.hil_serl.learner --job <학습 폴더>

학습 폴더 (서버가 만듦):
  job.json        설정 (시간·보상 무게·시연 섞기 등)
  demos.npz       녹화한 시연 → 전이 (app/methods/hil_serl/common.demos_to_transitions), 없을 수 있음
  transitions/    서버의 로봇(actor)이 보내는 전이 묶음 c_NNNNNN.npz (obs·act·rew·next_obs·done·human)
결과:
  actor.npz       지금 정책 (서버가 읽어 로봇을 움직임, numpy) — 몇 백 번 업데이트마다 새로
  progress.json   진행 (업데이트 수·버퍼·손실·온도·시간)
  learner_done    학습 시간이 끝남 → 서버가 마지막 평가
  STOP            서버가 만들면 멈추고 마무리

방식 (HIL-SERL = SAC + RLPD):
- 매 배치 절반은 온라인 버퍼, 절반은 시연 버퍼에서 (시연이 없으면 전부 온라인)
- 사람이 끼어든 전이는 시연 버퍼에도 넣는다 (사람이 고친 행동 = 좋은 예)
- 크리틱 2개 + LayerNorm, 목표 네트워크 0.005, 온도 자동 (목표 엔트로피 −행동 수)
- 업데이트 수 ≤ UTD × 모은 전이 수 (로봇이 느리면 기다림)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.methods.hil_serl.common import ACT_DIM, GAMMA, OBS_DIM

BATCH, UTD, LR, TAU, WARMUP, SAVE_EVERY = 256, 2, 3e-4, 0.005, 1000, 250


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2 = nn.Linear(OBS_DIM, 256), nn.Linear(256, 256)
        self.mu, self.ls = nn.Linear(256, ACT_DIM), nn.Linear(256, ACT_DIM)
        self.register_buffer("obs_mean", torch.zeros(OBS_DIM)); self.register_buffer("obs_std", torch.ones(OBS_DIM))

    def forward(self, o):
        x = (o - self.obs_mean) / self.obs_std
        x = F.relu(self.l2(F.relu(self.l1(x))))
        mu, ls = self.mu(x), self.ls(x).clamp(-5, 2)
        std = ls.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / std) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp

    def export(self, path: Path):
        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.state_dict().items()}
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **sd)
        os.replace(tmp, path)          # 서버가 반쯤 쓴 파일을 읽지 않게


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.ModuleList([nn.Sequential(nn.Linear(OBS_DIM + ACT_DIM, 256), nn.LayerNorm(256), nn.ReLU(),
                                              nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 1)) for _ in range(2)])
        self.register_buffer("obs_mean", torch.zeros(OBS_DIM)); self.register_buffer("obs_std", torch.ones(OBS_DIM))

    def forward(self, o, a):
        x = torch.cat([(o - self.obs_mean) / self.obs_std, a], -1)
        return torch.cat([q(x) for q in self.q], -1)     # (B, 2)


class Buffer:
    def __init__(self, cap=1_000_000):
        self.cap, self.n, self.i = cap, 0, 0
        self.d = {"obs": np.zeros((cap, OBS_DIM), np.float32), "act": np.zeros((cap, ACT_DIM), np.float32), "rew": np.zeros(cap, np.float32),
                  "next_obs": np.zeros((cap, OBS_DIM), np.float32), "done": np.zeros(cap, np.float32)}

    def add(self, t: dict):
        k = len(t["rew"])
        idx = (self.i + np.arange(k)) % self.cap
        for key in self.d:
            self.d[key][idx] = t[key]
        self.i = (self.i + k) % self.cap; self.n = min(self.n + k, self.cap)

    def sample(self, k, dev):
        idx = np.random.randint(0, self.n, k)
        return {key: torch.as_tensor(v[idx], device=dev) for key, v in self.d.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--job", required=True)
    d = Path(ap.parse_args().job)
    cfg = json.loads((d / "job.json").read_text())
    prog_f, tdir = d / "progress.json", d / "transitions"
    t0 = time.time(); budget = float(cfg["hours"]) * 3600
    state = {"status": "running", "updates": 0, "online": 0, "demo": 0, "human": 0, "elapsed": 0.0}

    def prog(**kw):
        state.update(kw, elapsed=round(time.time() - t0, 1))
        tmp = prog_f.with_suffix(".tmp"); tmp.write_text(json.dumps(state)); os.replace(tmp, prog_f)

    try:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0); np.random.seed(0)
        actor, critic = Actor().to(dev), Critic().to(dev)
        target = Critic().to(dev); target.load_state_dict(critic.state_dict())
        log_alpha = torch.tensor(np.log(0.1), device=dev, requires_grad=True)
        oa, oc, oal = (torch.optim.Adam(x, lr=LR) for x in (actor.parameters(), critic.parameters(), [log_alpha]))
        online, demo = Buffer(), Buffer(200_000)
        if cfg.get("use_demos") and (d / "demos.npz").exists():
            dm = dict(np.load(d / "demos.npz"))
            demo.add(dm)
            # 관측 정규화: 시연 관측으로 정함 (위치·각도 크기가 서로 달라서). 없으면 그대로
            m, s = dm["obs"].mean(0), dm["obs"].std(0) + 0.05
            for net in (actor, critic, target):
                net.obs_mean.copy_(torch.as_tensor(m, device=dev)); net.obs_std.copy_(torch.as_tensor(s, device=dev))
        normed = demo.n > 0
        actor.export(d / "actor.npz")
        seen, human, upd, last_save, losses = set(), 0, 0, 0, {}
        prog(device=str(dev), demo=demo.n)
        while True:
            if (d / "STOP").exists() or time.time() - t0 > budget:
                break
            for f in sorted(tdir.glob("c_*.npz")):                 # 새 전이 묶음
                if f.name in seen:
                    continue
                try:
                    t = dict(np.load(f))
                except Exception:                                    # 아직 쓰는 중
                    continue
                seen.add(f.name)
                online.add(t)
                h = t["human"] > 0.5
                if h.any():                                          # 사람이 고친 행동 → 시연 버퍼에도
                    demo.add({k: t[k][h] for k in ("obs", "act", "rew", "next_obs", "done")}); human += int(h.sum())
            if not normed and online.n >= WARMUP:                  # 시연이 없으면 처음 모은 전이로 관측 정규화
                m, sd = online.d["obs"][:online.n].mean(0), online.d["obs"][:online.n].std(0) + 0.05
                for net in (actor, critic, target):
                    net.obs_mean.copy_(torch.as_tensor(m, device=dev)); net.obs_std.copy_(torch.as_tensor(sd, device=dev))
                normed = True
            if online.n < WARMUP or upd >= UTD * online.n:
                prog(updates=upd, online=online.n, demo=demo.n, human=human, **losses)
                time.sleep(0.2)
                continue
            for _ in range(50):
                if demo.n > 0:
                    a, b = online.sample(BATCH // 2, dev), demo.sample(BATCH // 2, dev)
                    bt = {k: torch.cat([a[k], b[k]]) for k in a}
                else:
                    bt = online.sample(BATCH, dev)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    na, nlp = actor(bt["next_obs"])
                    tq = target(bt["next_obs"], na).min(-1).values - alpha * nlp
                    y = bt["rew"] + GAMMA * (1 - bt["done"]) * tq
                q = critic(bt["obs"], bt["act"])
                lc = F.mse_loss(q, y[:, None].expand_as(q))
                oc.zero_grad(); lc.backward(); oc.step()
                pa, lp = actor(bt["obs"])
                la = (alpha * lp - critic(bt["obs"], pa).min(-1).values).mean()
                oa.zero_grad(); la.backward(); oa.step()
                lal = -(log_alpha * (lp.detach() - ACT_DIM)).mean()   # 목표 엔트로피 = −행동 수
                oal.zero_grad(); lal.backward(); oal.step()
                with torch.no_grad():
                    for p, tp in zip(critic.parameters(), target.parameters()):
                        tp.mul_(1 - TAU).add_(TAU * p)
                upd += 1
            losses = {"loss_q": round(float(lc.detach()), 4), "loss_pi": round(float(la.detach()), 4), "alpha": round(float(log_alpha.detach().exp()), 4),
                      "q_mean": round(float(q.mean()), 3)}
            if upd - last_save >= SAVE_EVERY:
                actor.export(d / "actor.npz"); last_save = upd
                torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "log_alpha": log_alpha.detach().cpu()}, d / "ckpt.pt")
                prog(updates=upd, online=online.n, demo=demo.n, human=human, **losses)
        actor.export(d / "actor.npz")
        torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "log_alpha": log_alpha.detach().cpu()}, d / "ckpt.pt")
        prog(status="learner_done", updates=upd, online=online.n, demo=demo.n, human=human, **losses)
        (d / "learner_done").write_text("1")
    except Exception as e:
        prog(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        raise


if __name__ == "__main__":
    main()
