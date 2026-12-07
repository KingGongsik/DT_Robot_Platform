"""HIL-SERL (강화학습 + 사람 개입 + 시연 섞기) — 서버(로봇 움직이기)와 학습기(GPU)가 같이 쓰는 것. numpy 만 쓴다.

동작: M1013 픽앤플레이스 (모방학습과 같은 배치·장면, app/sim/task_env.py)
행동 4 = [앞뒤, 좌우, 위아래, 손] ∈ [−1, 1]  → 손끝 속도 × SPEED (사람 키보드와 같은 공간), 손 > 0 = 쥐기
         사람이 Space 로 끼어들면 키 입력이 같은 행동으로 기록된다 (W/S·A/D·Shift·G)
제어 10 Hz (행동 하나 = 20 Hz 두 번), 한 판 최대 20 초
관측 26 (로봇 받침 좌표, m·rad):
  관절 6 · 손 1 · 손끝 3 · 손끝 속도/SPEED 3 · 물체 3 · 놓을 곳 3 · 물체−손끝 3 · 놓을 곳−물체 3 · 물체 높이(시작 대비) 1
  물체 위치는 카메라로 추정한다고 보고 학습 중 σ 3 mm 잡음
보상 (조각, 무게는 job.json reward 로 바꿀 수 있음):
  모양 잡기 shape × (φ' − φ)   φ = −거리(손끝→물체)  → 들어 올린 뒤엔 1 − 거리(물체→놓을 곳 위)   (쌓이는 마이너스가 아님)
  성공 +success (끝) · 설비 닿음 hit (끝) · 떨어뜨림 drop (끝)
"""
from __future__ import annotations

import numpy as np

OBS_DIM, ACT_DIM = 26, 4
HZ, TICKS = 10, 2                 # 행동 하나 = 20 Hz 틱 2번
EPISODE_S = 20.0
GAMMA = 0.97
OBJ_NOISE = 0.003
REWARD = {"shape": 5.0, "success": 10.0, "hit": -5.0, "drop": -2.0}
REWARD_LABEL = {"shape": "다가가기 · 들어 올려 옮기기 (가까워진 만큼)", "success": "놓을 곳에 놓기 성공 (끝)",
                "hit": "팔·손이 트윈 설비에 닿음 (끝)", "drop": "물체 떨어뜨림 (끝)"}
LIFT = 0.02


def obs_vec(q, grip, tcp, v_norm, obj, goal, obj0z) -> np.ndarray:
    q, tcp, obj, goal = (np.asarray(x, float) for x in (q, tcp, obj, goal))
    return np.concatenate([q, [1.0 if grip else -1.0], tcp, v_norm, obj, goal, obj - tcp, goal - obj, [obj[2] - obj0z]]).astype(np.float32)


def phi(tcp, obj, goal, grip, obj0z, size) -> float:
    """모양 잡기 위치 값: 잡기 전엔 손끝이 물체에 가까울수록, 들어 올린 뒤엔 물체가 놓을 곳(위 2 cm)에 가까울수록 크다"""
    lifted = grip and obj[2] - obj0z > LIFT
    if not lifted:
        return -float(np.linalg.norm(np.asarray(tcp) - obj))
    tgt = np.asarray(goal, float) + [0, 0, size / 2 + 0.02]
    return 1.0 - float(np.linalg.norm(np.asarray(obj) - tgt))


def reward(phi0, phi1, event: str | None, w: dict) -> tuple[float, bool]:
    """→ (보상, 끝났나). event: None | 'success' | 'hit' | 'drop'"""
    r = w["shape"] * (phi1 - phi0)
    if event == "success":
        return r + w["success"], True
    if event == "hit":
        return r + w["hit"], True
    if event == "drop":
        return r + w["drop"], True
    return r, False


def keys_to_action(keys: set[str], grip: bool) -> np.ndarray:
    """사람 키보드 → 정책과 같은 행동 (손은 지금 쥔 상태를 그대로)"""
    return np.array([("w" in keys) - ("s" in keys), ("a" in keys) - ("d" in keys),
                     ("shiftright" in keys) - ("shiftleft" in keys), 1.0 if grip else -1.0], np.float32)


def demos_to_transitions(files: list, info: dict, w: dict) -> dict:
    """녹화한 시연(.npz, 20 Hz: state q6+손, env 손끝3·물체7·놓을 곳3) → 10 Hz 전이 (RLPD 시연 버퍼).
    행동 = 손끝 이동량을 속도로 되돌린 값, 손 = 다음 상태의 쥠. 마지막 전이 = 성공 (녹화는 성공한 것만 저장됨)"""
    from app.sim.task_env import CTRL_DT, SPEED
    size, goal = float(info["obj_size"]), np.asarray(info["goal"], float)
    out = {k: [] for k in ("obs", "act", "rew", "next_obs", "done")}
    for f in files:
        d = np.load(f)
        st, env = d["state"], d["env"]
        T = len(st)
        idx = list(range(0, T, TICKS))
        if idx[-1] != T - 1:
            idx.append(T - 1)
        obj0z = float(env[0, 5])

        def ob(i):
            vel = (env[i, 0:3] - env[max(i - 1, 0), 0:3]) / CTRL_DT / SPEED
            return obs_vec(st[i, :6], st[i, 6] > 0.5, env[i, 0:3], np.clip(vel, -1, 1), env[i, 3:6], goal, obj0z)
        for a, b in zip(idx[:-1], idx[1:]):
            mv = (env[b, 0:3] - env[a, 0:3]) / ((b - a) * CTRL_DT) / SPEED
            act = np.concatenate([np.clip(mv, -1, 1), [1.0 if st[b, 6] > 0.5 else -1.0]]).astype(np.float32)
            p0 = phi(env[a, 0:3], env[a, 3:6], goal, st[a, 6] > 0.5, obj0z, size)
            p1 = phi(env[b, 0:3], env[b, 3:6], goal, st[b, 6] > 0.5, obj0z, size)
            last = b == idx[-1]
            r, done = reward(p0, p1, "success" if last else None, w)
            out["obs"].append(ob(a)); out["act"].append(act); out["rew"].append(r); out["next_obs"].append(ob(b)); out["done"].append(float(done))
    return {k: np.asarray(v, np.float32) for k, v in out.items()}


class NumpyActor:
    """학습기가 내보낸 actor.npz 를 numpy 로 (서버엔 torch 가 없음). 구조는 app/methods/hil_serl/learner.py Actor 와 같음:
    관측 → (정규화) → Linear 256 → ReLU → Linear 256 → ReLU → 평균·log σ → tanh"""

    def __init__(self, path):
        p = dict(np.load(path))
        self.p = p

    def __call__(self, obs, rng=None, deterministic=False):
        p = self.p
        x = (np.asarray(obs, np.float64) - p["obs_mean"]) / p["obs_std"]
        x = np.maximum(x @ p["l1.weight"].T + p["l1.bias"], 0)
        x = np.maximum(x @ p["l2.weight"].T + p["l2.bias"], 0)
        mu = x @ p["mu.weight"].T + p["mu.bias"]
        if deterministic or rng is None:
            return np.tanh(mu)
        ls = np.clip(x @ p["ls.weight"].T + p["ls.bias"], -5, 2)
        return np.tanh(mu + np.exp(ls) * rng.normal(size=mu.shape))
