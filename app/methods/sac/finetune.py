"""트윈 자리에서 Step 1 SAC 정책 이어서 학습하기.

실행 (torch + lerobot 이 있는 파이썬으로, 서버가 하위 프로세스로 부른다):
  python -m app.methods.sac.finetune --scene <scene_twin.xml> --init <SAC 모델 폴더> --out <job 폴더> --minutes 5 \
      --randomize servo,noise

- 출발점: LeRobot SAC 체크포인트 (정책 + 크리틱 2개 + 온도). 같은 손실·같은 설정으로 이어서 학습한다.
- 환경: 검증과 같은 장면 (트윈 자리 + 트윈 부품 충돌체). 트윈에 닿으면 실패로 끝 (감점 −5).
- 흔들기 (--randomize): servo = 회차마다 관절 감쇠를 원래 값 ~ 2000 사이에서 뽑음, noise = 정책이 보는 목표에 σ 3 mm 잡음.
- 처음 --warmup 스텝은 크리틱만 배움 (새 조건에서 크리틱이 먼저 맞춰지기 전에 정책이 망가지지 않게, 근거 프로젝트 방법 A).
- 주기적으로 평가 (기본 · 잡음 · 서보 40회씩, 고정 시드 — 검증 시드 1000+ 와 겹치지 않는 5000+) → 가장 좋은 정책을
  best_actor.npz (numpy 런타임 형식) 로 저장. "좋음" = 가장 약한 시나리오 성공률 (같으면 평균). 평가가 학습 전보다 나빠지면 저장 안 함 → 결과는 출발점보다 나쁘지 않다.
- 진행 상황: <out>/progress.json (화면이 읽음). <out>/STOP 파일이 생기면 멈추고 마무리.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from app.sim.twin_reach import TwinReach

EVAL_SEEDS = range(5000, 5040)        # 평가 시나리오마다 40 회
TWIN_HIT_PENALTY = 5.0


def load_policy(init: Path, device):
    from lerobot.policies.sac.modeling_sac import SACPolicy
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pol = SACPolicy.from_pretrained(str(init))
    pol.to(device).train()
    return pol


def actor_npz(pol, path: Path):
    sd = {k[len("actor."):]: v.detach().cpu().numpy() for k, v in pol.state_dict().items() if k.startswith("actor.")}
    np.savez(path, **sd)


class Replay:
    def __init__(self, cap, obs_dim=21, act_dim=4):
        self.o = np.zeros((cap, obs_dim), np.float32); self.a = np.zeros((cap, act_dim), np.float32)
        self.r = np.zeros(cap, np.float32); self.o2 = np.zeros((cap, obs_dim), np.float32); self.d = np.zeros(cap, np.float32)
        self.cap, self.n, self.i = cap, 0, 0

    def add(self, o, a, r, o2, d):
        j = self.i
        self.o[j], self.a[j], self.r[j], self.o2[j], self.d[j] = o, a, r, o2, d
        self.i = (j + 1) % self.cap; self.n = min(self.n + 1, self.cap)

    def sample(self, bs, device):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x: torch.as_tensor(x[idx], device=device)
        return {"state": {"observation.state": t(self.o)}, "action": t(self.a), "reward": t(self.r),
                "next_state": {"observation.state": t(self.o2)}, "done": t(self.d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--randomize", default="servo,noise")
    ap.add_argument("--warmup", type=int, default=2000); ap.add_argument("--eval-every", type=float, default=60, help="초")
    ap.add_argument("--batch", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--actor-lr", type=float, default=3e-5, help="이어서 학습이라 원래(3e-4)보다 10배 작게 (2026-12-02 시험: 1e-4 보다 빠르고 안정)")
    ap.add_argument("--learn-alpha", action="store_true", help="온도도 학습 (기본: 출발점 값으로 고정 → 탐색이 커져 정책이 흔들리는 것 방지)")
    ap.add_argument("--servo-p", type=float, default=0.9, help="학습 회차 중 감쇠를 흔드는 비율")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rand = {x for x in a.randomize.split(",") if x}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)

    pol = load_policy(Path(a.init), dev)
    cfg = pol.config
    opt = {
        "actor": torch.optim.Adam([p for n, p in pol.actor.named_parameters() if not n.startswith("encoder")], lr=a.actor_lr),
        "critic": torch.optim.Adam(pol.critic_ensemble.parameters(), lr=cfg.critic_lr),
        "temperature": torch.optim.Adam([pol.log_alpha], lr=cfg.critic_lr),
    }
    tr = TwinReach(Path(a.scene)); env, m = tr.env, tr.env.model
    kv0 = tr.kv0.copy()
    buf = Replay(200_000)

    def act(o, deterministic):
        with torch.no_grad():
            x = {"observation.state": torch.as_tensor(o, dtype=torch.float32, device=dev)[None]}
            if deterministic:
                enc = pol.actor.encoder(x)
                h = pol.actor.network(enc)
                return torch.tanh(pol.actor.mean_layer(h))[0].cpu().numpy()
            return pol.select_action(x)[0].cpu().numpy()

    def set_cond(scenario_or_random):
        """→ 관측 목표 잡음 (3,)"""
        if scenario_or_random == "random":
            s = rng.uniform() if "servo" in rand and rng.uniform() < a.servo_p else 0.0
            m.actuator_biasprm[:, 2] = -(kv0_abs + s * (2000.0 - kv0_abs))
            return rng.normal(0, 0.003, 3) if "noise" in rand and rng.uniform() < 0.5 else np.zeros(3)
        m.actuator_biasprm[:, 2] = -2000.0 if scenario_or_random == "servo" else kv0
        return np.random.default_rng(seed_now + 7919).normal(0, 0.003, 3) if scenario_or_random == "noise" else np.zeros(3)

    kv0_abs = np.abs(kv0)

    def observe(obs, noise):
        o = obs["agent_pos"][:21].astype(np.float32).copy()   # 환경 관측 25 중 정책은 앞 21 만 씀
        o[15:18] += noise; o[18:21] += noise
        return o

    def run_episode(cond, seed, deterministic, learn):
        nonlocal seed_now, updates
        seed_now = seed
        noise = set_cond(cond)
        obs, info = env.reset(seed=seed)
        o = observe(obs, noise)
        for k in range(10_000):
            a_ = act(o, deterministic)
            obs, r, term, trunc, info = env.step(a_)
            hit = tr.twin_contact()
            if hit:
                r -= TWIN_HIT_PENALTY; term = True
            o2 = observe(obs, noise)
            if learn:
                buf.add(o, a_, r, o2, float(term))
                learn_step()
            o = o2
            if term or trunc:
                break
        return bool(info["is_success"]) and not hit, hit is not None

    def learn_step():
        nonlocal updates
        if buf.n < 1000:
            return
        for _ in range(cfg.utd_ratio):
            b = buf.sample(a.batch, dev)
            lc = pol.forward(b, model="critic")["loss_critic"]
            opt["critic"].zero_grad(); lc.backward()
            torch.nn.utils.clip_grad_norm_(pol.critic_ensemble.parameters(), cfg.grad_clip_norm); opt["critic"].step()
            pol.update_target_networks()
        updates += 1
        if updates > a.warmup:
            la = pol.forward(b, model="actor")["loss_actor"]
            opt["actor"].zero_grad(); la.backward()
            torch.nn.utils.clip_grad_norm_(pol.actor.parameters(), cfg.grad_clip_norm); opt["actor"].step()
            if a.learn_alpha:
                lt = pol.forward(b, model="temperature")["loss_temperature"]
                opt["temperature"].zero_grad(); lt.backward(); opt["temperature"].step()

    def evaluate():
        res = {}
        for sc in ("base", "noise", "servo"):
            ok = sum(run_episode(sc, s, True, False)[0] for s in EVAL_SEEDS)
            res[sc] = round(ok / len(EVAL_SEEDS), 3)
        v = [res[k] for k in ("base", "noise", "servo")]
        res["mean"] = round(float(np.mean(v)), 3)
        res["min"] = round(float(min(v)), 3)
        return res

    def better(e, b):
        """가장 약한 시나리오가 나아야 더 좋은 정책 (같으면 평균). 평균만 보면 한 시나리오를 버리고 다른 걸 올린 정책이 뽑힘"""
        return (e["min"], e["mean"]) > (b["min"], b["mean"])

    seed_now, updates = 0, 0
    prog = {"status": "running", "minutes": a.minutes, "randomize": sorted(rand), "device": str(dev),
            "elapsed": 0, "episodes": 0, "env_steps": 0, "updates": 0, "curve": [], "evals": [], "best": None}

    def save():
        prog["updates"] = updates
        (out / "progress.json").write_text(json.dumps(prog, ensure_ascii=False))

    t0 = time.time()
    e0 = evaluate()
    prog["evals"].append({"t": 0, "episodes": 0, **e0}); prog["best"] = {"t": 0, **e0}
    actor_npz(pol, out / "best_actor.npz"); save()
    recent, ep, last_eval = [], 0, time.time()
    while time.time() - t0 < a.minutes * 60 and not (out / "STOP").exists():
        ok, _ = run_episode("random", 100_000 + ep, False, True)
        ep += 1; recent = (recent + [ok])[-50:]
        prog.update(elapsed=round(time.time() - t0, 1), episodes=ep)
        if ep % 5 == 0:
            prog["curve"].append({"t": prog["elapsed"], "episodes": ep, "train_rate": round(float(np.mean(recent)), 3),
                                  "alpha": round(pol.temperature, 5)})
            save()
        if time.time() - last_eval > a.eval_every:
            pol.eval(); e = evaluate(); pol.train(); last_eval = time.time()
            prog["evals"].append({"t": round(time.time() - t0, 1), "episodes": ep, **e})
            if better(e, prog["best"]):
                prog["best"] = {"t": prog["evals"][-1]["t"], **e}
                actor_npz(pol, out / "best_actor.npz")
            save()
    pol.eval(); e = evaluate()
    prog["evals"].append({"t": round(time.time() - t0, 1), "episodes": ep, **e})
    if better(e, prog["best"]):
        prog["best"] = {"t": prog["evals"][-1]["t"], **e}; actor_npz(pol, out / "best_actor.npz")
    prog.update(status="done", elapsed=round(time.time() - t0, 1)); save()


if __name__ == "__main__":
    main()
