"""Step 1 정책(LeRobot SAC actor)을 numpy만으로 계산한다.
복사본: mobile_manipulation/step4_factory/scripts/step1_actor_numpy.py (2026-12-02, torch 확인 부분은 뺌).

구조: 관측 21 → Linear 256 → LayerNorm → tanh → [Linear 256 → LayerNorm → SiLU] × 2 → 평균 4 → tanh
행동 4 = [dx, dy, dz, 그리퍼(무시)] × 한 스텝 2 cm
"""
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "models/step1_best_actor.npz"


def _ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = x.var(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


class Step1Actor:
    obs_dim = 21

    def __init__(self, path=DEFAULT):
        self.p = dict(np.load(path))
        self.obs_dim = int(self.p["encoder.state_encoder.0.weight"].shape[1])   # 21 (평평한 벽) 또는 25 (+ 면 법선·벽 거리)

    def __call__(self, obs):
        p = self.p
        x = np.asarray(obs, np.float64)[: self.obs_dim]
        x = np.tanh(_ln(x @ p["encoder.state_encoder.0.weight"].T + p["encoder.state_encoder.0.bias"],
                        p["encoder.state_encoder.1.weight"], p["encoder.state_encoder.1.bias"]))
        for i in (0, 3):
            x = _ln(x @ p[f"network.net.{i}.weight"].T + p[f"network.net.{i}.bias"],
                    p[f"network.net.{i + 1}.weight"], p[f"network.net.{i + 1}.bias"])
            x = x / (1 + np.exp(-x))  # SiLU
        return np.tanh(x @ p["mean_layer.weight"].T + p["mean_layer.bias"])
