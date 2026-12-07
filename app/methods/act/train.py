"""녹화한 시연으로 모방학습 (ACT, LeRobot 0.4.4) → 트윈에서 시켜 보기 → 가장 잘한 정책 남기기.

실행 (torch + lerobot 이 있는 파이썬, 서버가 따로 띄운다 — 서버 창을 닫아도 계속 돈다):
  python -m app.methods.act.train --job <job 폴더>

job 폴더:
  job.json      서버가 씀: 로봇·동작·손·배치, 시연 폴더·쓸 회차, 학습 시간, 마지막 검증 횟수
  nodes.json    로봇 주변 트윈 부품 (볼록 조각) — 녹화 장면과 똑같이 만들려고
  progress.json 이 스크립트가 씀 (화면이 읽음)
  best.pt       가장 잘한 정책 (가중치 + 정규화 값 + 설정)
  rollouts/rK/  마지막 검증 중 몇 회의 재생 자료 (frames.json + 카메라 JPEG)
  STOP          이 파일이 생기면 학습을 멈추고 그때까지 가장 좋은 정책으로 마지막 검증

정책 입력 = 관절 6 + 손(0/1) + 상단·손목 카메라 (120×160), 출력 = 관절 목표 6 + 손 명령, 20 Hz.
중간 평가: 학습 시간의 10% 마다 트윈에서 10 회 (시드 7000+) → 성공률이 가장 높은 (같으면 설비 충돌 적은) 정책 저장.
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
import numpy as np
import torch

from app.sim import task_env as TE

CHUNK, N_ACT = 40, 10          # 2 초 앞까지 예측, 0.5 초마다 새로 예측
BATCH = 16
MID_EVAL_N = 10
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CAMS = ("top", "wrist")
VIEW = (192, 256)              # 재생용 카메라 크기 (H, W)


class Job:
    def __init__(self, d: Path):
        self.d = d
        self.cfg = json.loads((d / "job.json").read_text())
        self.p = {"status": "starting", "phase": "준비", "step": 0, "steps": 0, "loss": [], "evals": [],
                  "started": time.time(), "pid": os.getpid()}

    def save(self, **kw):
        self.p.update(kw, updated=time.time())
        tmp = self.d / "progress.json.tmp"
        tmp.write_text(json.dumps(self.p, ensure_ascii=False))
        tmp.replace(self.d / "progress.json")

    def stop_asked(self):
        return (self.d / "STOP").exists()


def load_demos(cfg):
    folder = Path(cfg["demos"])
    eps = []
    for name in cfg["episodes"]:
        z = np.load(folder / name)
        eps.append({k: z[k] for k in ("state", "action", "img_top", "img_wrist")})
    st = np.concatenate([e["state"] for e in eps]); ac = np.concatenate([e["action"] for e in eps])
    stats = {"state_mean": st.mean(0), "state_std": np.maximum(st.std(0), 1e-2),
             "action_mean": ac.mean(0), "action_std": np.maximum(ac.std(0), 1e-2)}
    return eps, stats


def make_policy(device):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    cfg = ACTConfig(
        input_features={"observation.state": PolicyFeature(FeatureType.STATE, (7,)),
                        **{f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, TE.CAM_H, TE.CAM_W)) for c in CAMS}},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=CHUNK, n_action_steps=N_ACT, device=str(device))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pol = ACTPolicy(cfg)
    return pol.to(device)


def img_tensor(a: np.ndarray, device) -> torch.Tensor:
    """(B, H, W, 3) uint8 → 정규화한 (B, 3, H, W)"""
    x = torch.from_numpy(a).to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - IMNET_MEAN.to(device)) / IMNET_STD.to(device)


class Sampler:
    def __init__(self, eps, stats, rng):
        self.eps, self.s, self.rng = eps, stats, rng
        self.idx = np.array([(i, t) for i, e in enumerate(eps) for t in range(len(e["state"]))])

    def batch(self, device):
        pick = self.idx[self.rng.integers(0, len(self.idx), BATCH)]
        st, acts, pad, imgs = [], [], [], {c: [] for c in CAMS}
        for i, t in pick:
            e = self.eps[i]; T = len(e["action"])
            a = e["action"][t:t + CHUNK]; n = len(a)
            if n < CHUNK:
                a = np.concatenate([a, np.repeat(a[-1:], CHUNK - n, 0)])
            st.append(e["state"][t]); acts.append(a); pad.append(np.arange(CHUNK) >= n)
            for c in CAMS:
                imgs[c].append(e[f"img_{c}"][t])
        s = self.s
        b = {"observation.state": torch.tensor((np.array(st) - s["state_mean"]) / s["state_std"], dtype=torch.float32, device=device),
             "action": torch.tensor((np.array(acts) - s["action_mean"]) / s["action_std"], dtype=torch.float32, device=device),
             "action_is_pad": torch.tensor(np.array(pad), device=device)}
        dy, dx = self.rng.integers(-4, 5, 2)                 # 카메라 조금 흔들기 (시연이 적어서)
        for c in CAMS:
            x = img_tensor(np.array(imgs[c]), device)
            b[f"observation.images.{c}"] = torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))
        return b


def build_env(cfg):
    nodes = [{"hulls": [np.array(h) for h in n["hulls"]], "vis": n.get("vis")} for n in json.loads((Path(cfg["job_dir"]) / "nodes.json").read_text())]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TE.build(cfg["robot"], cfg["task"], cfg["tool"], cfg["setup"], nodes)


@torch.no_grad()
def run_episode(pol, stats, model, info, seed, device, record: Path | None = None):
    sess = TE.TeleopSession(model, info, seed=seed); sess.record_images = False
    pol.eval(); pol.reset()
    s = stats
    hits, prev_hit, frames, k = 0, False, [], 0
    vr = None
    if record is not None:
        import mujoco
        from PIL import Image
        record.mkdir(parents=True, exist_ok=True)
        vr = mujoco.Renderer(model, *VIEW)
    while True:
        if record is not None:
            frames.append(sess.frame())
            if k % 2 == 0:
                for c in sess.view_cams:
                    vr.update_scene(sess.d, camera=c)
                    Image.fromarray(vr.render()).save(record / f"{c}_{k // 2:04d}.jpg", "JPEG", quality=70)
        ims = sess.images()
        b = {"observation.state": torch.tensor((sess.state() - s["state_mean"]) / s["state_std"], dtype=torch.float32, device=device)[None]}
        for c in CAMS:
            b[f"observation.images.{c}"] = img_tensor(ims[c][None], device)
        a = pol.select_action(b)[0].cpu().numpy() * s["action_std"] + s["action_mean"]
        h = sess.step_action(a)
        hits += h and not prev_hit; prev_hit = h
        k += 1
        out, msg = sess.outcome()
        if out:
            break
    res = {"ok": out == "success", "msg": msg, "t": round(sess.t, 1), "hits": int(hits)}
    if record is not None:
        (record / "frames.json").write_text(json.dumps({"bodies": sess.body_names(), "slot": info["slot"], "frames": frames,
                                                        "cams": sess.view_cams, "img_every": 2, "fps": round(1 / TE.CTRL_DT), **res}))
    if vr is not None:
        vr.close()
    pol.train()
    return res


def evaluate(pol, stats, env, seeds, device, job: Job, label: str, record_dir: Path | None = None, n_record=0):
    model, info = env
    rs = []
    for i, sd in enumerate(seeds):
        if job.stop_asked() and label == "중간 평가":
            break
        rec = record_dir / f"r{i}" if record_dir is not None and i < n_record else None
        rs.append(run_episode(pol, stats, model, info, sd, device, rec))
        job.save(phase=f"{label} {i + 1}/{len(seeds)}")
    n = len(rs)
    return {"n": n, "success": sum(r["ok"] for r in rs), "hit_eps": sum(r["hits"] > 0 for r in rs),
            "mean_t": round(float(np.mean([r["t"] for r in rs if r["ok"]])), 1) if any(r["ok"] for r in rs) else None,
            "runs": rs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = Job(Path(ap.parse_args().job))
    cfg = job.cfg; cfg["job_dir"] = str(job.d)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        job.save(status="running", phase="시연 불러오는 중")
        rng = np.random.default_rng(0); torch.manual_seed(0)
        eps, stats = load_demos(cfg)
        sampler = Sampler(eps, stats, rng)
        env = build_env(cfg)
        pol = make_policy(device)
        bb = [p for n, p in pol.named_parameters() if n.startswith("model.backbone") and p.requires_grad]
        rest = [p for n, p in pol.named_parameters() if not n.startswith("model.backbone") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": rest}, {"params": bb, "lr": pol.config.optimizer_lr_backbone}],
                                lr=pol.config.optimizer_lr, weight_decay=pol.config.optimizer_weight_decay)
        budget = float(cfg["hours"]) * 3600
        eval_every = budget / 10
        t0 = time.time(); next_eval = t0 + eval_every
        best = None; step = 0; run_loss = []; train_s = 0.0; tl = time.time()
        save_stats = {k: v.tolist() for k, v in stats.items()}

        def save_best(ev):
            nonlocal best
            score = (ev["success"], -ev["hit_eps"])
            if best is None or score >= best["score"]:
                best = {"score": score, "step": step}
                torch.save({"state_dict": pol.state_dict(), "stats": save_stats, "chunk": CHUNK, "n_act": N_ACT, "step": step}, job.d / "best.pt")
                job.save(best_step=step)

        job.save(phase="학습", frames=int(len(sampler.idx)), n_eps=len(eps))
        pol.train()
        while True:
            b = sampler.batch(device)
            loss, _ = pol.forward(b)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 10.0)
            opt.step(); step += 1
            run_loss.append(loss.item())
            now = time.time(); train_s += now - tl; tl = now
            if step % 200 == 0:
                job.p["loss"].append([step, round(float(np.mean(run_loss)), 4)]); run_loss = []
                el = now - t0
                job.save(step=step, elapsed=round(el), it_s=round(step / max(train_s, 1e-6), 1), eta_s=round(max(0, budget - el)))
            done = now - t0 >= budget or job.stop_asked()
            if now >= next_eval or done:
                ev = evaluate(pol, stats, env, range(7000, 7000 + MID_EVAL_N), device, job, "중간 평가")
                if ev["n"]:
                    job.p["evals"].append({"step": step, "t": round(now - t0), **{k: ev[k] for k in ("n", "success", "hit_eps")}})
                    save_best(ev)
                next_eval = time.time() + eval_every; tl = time.time()
                job.save(phase="학습")
            if done:
                break
        stopped = job.stop_asked()
        # 마지막 검증: 가장 잘한 정책으로
        ck = torch.load(job.d / "best.pt", map_location=device, weights_only=False)
        pol.load_state_dict(ck["state_dict"])
        n = int(cfg.get("eval_n", 50))
        ev = evaluate(pol, stats, env, range(8000, 8000 + n), device, job, "마지막 검증", job.d / "rollouts", n_record=3)
        job.save(status="stopped" if stopped else "done", phase="끝", step=step,
                 final={k: ev[k] for k in ("n", "success", "hit_eps", "mean_t")},
                 rollouts=[{"id": f"r{i}", **r} for i, r in enumerate(ev["runs"][:3])], finished=time.time())
    except Exception as e:
        job.save(status="error", phase="오류", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    main()
