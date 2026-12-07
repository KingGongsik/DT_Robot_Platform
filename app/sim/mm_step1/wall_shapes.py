# 복사본: mobile_manipulation/src/mm/envs/wall_shapes.py (2026-12-02). 원본은 그 저장소에서 고친다. 여기서는 import 경로만 바꿈.
"""Step 1 확장: 벽 모양 (2026-11-27 사용자 요청) — 평평한 벽(A)을 앞뒤로 접거나(B) 굴곡지게(C) 만든다.

벽 표면은 높이 z에 따라 앞뒤(x)로만 바뀐다: x = wall_x + f(z). 좌우(y)로는 똑같다.
→ 점의 법선은 항상 x-z 평면 안 (툴은 위아래로만 기울고, 좌우로는 안 꺾임. 사용자 요청: 일단 앞뒤로 접기·굴곡만)

| 모양 | f(z) | |
|---|---|---|
| flat  (A) | 0 | 지금까지의 벽 |
| fold  (B) | 꺾이는 높이 z_c 위·아래로 기울기가 다른 두 면 | 위·아래 면 각각 −30° ~ 30° (둘 차이 10° 이상) |
| curve (C) | A·sin(k(z − 0.6) + φ) | 파장 30 ~ 60 cm, 가장 가파른 곳 15 ~ 30° |

- f > 0 = 로봇에서 멀어짐(벽 안쪽), f < 0 = 로봇 쪽으로 튀어나옴. 목표 영역(z 0.35 ~ 0.85) 안에서
  튀어나옴은 최대 5 cm, 들어감은 최대 15 cm (팔이 닿는 범위, 2026-11-27 IK로 확인)
- 영역 밖(위·아래)은 영역 끝의 f 값 그대로 수직
- MuJoCo에서는 1 cm 높이 판(box) 50장 + 위·아래 큰 판으로 만든다. 회차마다 판의 위치·각도만 바꾼다 (모델 다시 안 만듦)
  곡면을 메쉬 하나로 만들면 MuJoCo 충돌이 볼록 껍질로 처리돼서 오목한 곳이 메워진다 → 판을 쓴다
"""

from __future__ import annotations

import numpy as np

AREA_Z = (0.35, 0.85)  # 목표 영역 높이 (m)
WALL_Z = (0.0, 1.5)  # 벽 전체 높이
N_SLATS = 50  # 영역 안 판 수 (1 cm씩)
SLAT_HALF_THICK = 0.01  # 판 두께 절반 (벽 안쪽으로)
SLAT_OVERLAP = 0.001  # 이웃 판과 겹치는 길이 (틈 방지)
MAX_TILT_DEG = 30.0
MIN_FOLD_DIFF_DEG = 10.0
MAX_PROTRUDE = 0.05
MAX_RECESS = 0.15
SHAPES = ("flat", "fold", "curve")
PROFILE_DZ = 0.002  # 거리 계산용 표면 점 간격


def rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def quat_y(theta: float) -> np.ndarray:
    """rot_y(theta)의 쿼터니언 (w, x, y, z)."""
    return np.array([np.cos(theta / 2), 0.0, np.sin(theta / 2), 0.0])


class WallProfile:
    """x = wall_x + f(z). f와 기울기 f'(z)를 계산하고, 표면까지 거리를 잰다."""

    def __init__(self, kind: str, wall_x: float, params: dict | None = None) -> None:
        if kind not in SHAPES:
            raise ValueError(f"벽 모양은 {SHAPES} 중 하나: {kind}")
        self.kind = kind
        self.wall_x = wall_x
        self.params = dict(params or {})
        self.params.setdefault("shift", 0.0)
        zs = np.arange(WALL_Z[0], WALL_Z[1] + 1e-9, PROFILE_DZ)
        self._pts = np.stack([self.x(zs), zs], axis=1)  # 표면 점 (x, z)

    # ------------------------------------------------------------ 모양
    def _f_raw(self, z: np.ndarray) -> np.ndarray:
        p = self.params
        if self.kind == "flat":
            return np.zeros_like(z)
        if self.kind == "fold":
            return np.where(z >= p["z_c"], np.tan(p["a_up"]) * (z - p["z_c"]), np.tan(p["a_low"]) * (z - p["z_c"]))
        return p["amp"] * np.sin(p["k"] * (z - 0.6) + p["phi"])

    def _df_raw(self, z: np.ndarray) -> np.ndarray:
        p = self.params
        if self.kind == "flat":
            return np.zeros_like(z)
        if self.kind == "fold":
            return np.where(z >= p["z_c"], np.tan(p["a_up"]), np.tan(p["a_low"]))
        return p["amp"] * p["k"] * np.cos(p["k"] * (z - 0.6) + p["phi"])

    def f(self, z) -> np.ndarray:
        z = np.clip(np.asarray(z, dtype=float), *AREA_Z)  # 영역 밖은 끝 값 그대로
        return self._f_raw(z) + self.params["shift"]

    def df(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        inside = (z >= AREA_Z[0]) & (z <= AREA_Z[1])
        return np.where(inside, self._df_raw(np.clip(z, *AREA_Z)), 0.0)

    def x(self, z) -> np.ndarray:
        return self.wall_x + self.f(z)

    def tilt(self, z: float) -> float:
        """그 높이 표면의 기울기 각 θ (rad). 툴 자세 = rot_y(θ) @ 정면 자세."""
        return float(np.arctan(self.df(z)))

    def normal(self, z: float) -> np.ndarray:
        """표면 법선 (로봇 쪽을 향함, 크기 1)."""
        n = np.array([-1.0, 0.0, float(self.df(z))])
        return n / np.linalg.norm(n)

    @property
    def crease(self) -> float | None:
        return self.params["z_c"] if self.kind == "fold" else None

    # ------------------------------------------------------------ 거리
    def distance(self, p: np.ndarray) -> float:
        """점 p(월드)에서 표면까지 거리 (x-z 평면, m). 벽 뒤로 들어가 있으면 음수."""
        d = np.hypot(self._pts[:, 0] - p[0], self._pts[:, 1] - p[2]).min()
        return float(-d if p[0] > self.x(p[2]) else d)

    def front_limit(self, z: float, gap: float) -> float:
        """높이 z에서 표면까지 거리 gap 이상을 지키는 최대 x (작업 공간 앞 경계)."""
        near = np.abs(self._pts[:, 1] - z) < gap
        pts = self._pts[near]
        return float(np.min(pts[:, 0] - np.sqrt(np.maximum(gap**2 - (pts[:, 1] - z) ** 2, 0.0))))

    # ------------------------------------------------------------ 판 배치
    def segments(self) -> list[tuple[np.ndarray, float, float]]:
        """영역 안 표면 조각 N_SLATS개의 (가운데 점 [벽 body 기준 x, 0, z], 기울기 θ, 길이 절반)."""
        zs = np.linspace(*AREA_Z, N_SLATS + 1)
        out = []
        for z0, z1 in zip(zs[:-1], zs[1:]):
            p0 = np.array([float(self.f(z0)), z0])
            p1 = np.array([float(self.f(z1)), z1])
            theta = float(np.arctan2(p1[0] - p0[0], p1[1] - p0[1]))
            mid = (p0 + p1) / 2
            out.append((np.array([mid[0], 0.0, mid[1]]), theta, float(np.linalg.norm(p1 - p0)) / 2))
        return out


def into_wall(theta: float) -> np.ndarray:
    """기울기 θ인 면에서 벽 안쪽 방향 (월드, 크기 1) = rot_y(θ)의 x축 = −법선."""
    return np.array([np.cos(theta), 0.0, -np.sin(theta)])


# 고정 벽 (2026-11-28 사용자 요청): 회차마다 무작위로 뽑으니 학습이 무너져서, 모양마다 벽 하나씩만 쓴다
# 평평 1개 + 접힌 벽 1개 + 휘어진 벽 1개. 점 위치만 회차마다 바뀐다
FIXED_PARAMS: dict[str, dict] = {
    "flat": {},
    # 높이 60 cm에서 꺾임: 위 면 20° (위로 갈수록 멀어짐), 아래 면 −15° → 꺾인 곳이 로봇 쪽으로 튀어나온 능선
    "fold": {"z_c": 0.60, "a_up": float(np.radians(20.0)), "a_low": float(np.radians(-15.0))},
    # 파장 45 cm, 가장 가파른 곳 25° (진폭 약 3.3 cm)
    "curve": {"k": float(2 * np.pi / 0.45), "amp": float(np.tan(np.radians(25.0)) / (2 * np.pi / 0.45)), "phi": 0.0},
}


def fixed_profile(kind: str, wall_x: float) -> WallProfile:
    """모양 kind의 고정 벽 (FIXED_PARAMS)."""
    return WallProfile(kind, wall_x, FIXED_PARAMS[kind])


def sample_profile(kind: str, wall_x: float, rng: np.random.Generator) -> WallProfile:
    """모양 kind의 무작위 벽. 영역 안 튀어나옴 ≤ 5 cm, 들어감 ≤ 15 cm가 되게 다시 뽑는다."""
    max_tilt = np.radians(MAX_TILT_DEG)
    zs = np.linspace(*AREA_Z, 101)
    for _ in range(1000):
        if kind == "flat":
            params: dict = {}
        elif kind == "fold":
            a_up, a_low = rng.uniform(-max_tilt, max_tilt, size=2)
            if abs(a_up - a_low) < np.radians(MIN_FOLD_DIFF_DEG):
                continue
            params = {"z_c": float(rng.uniform(0.45, 0.75)), "a_up": float(a_up), "a_low": float(a_low)}
        else:
            k = 2 * np.pi / rng.uniform(0.30, 0.60)
            steep = np.tan(rng.uniform(np.radians(15.0), max_tilt))
            params = {"k": float(k), "amp": float(steep / k), "phi": float(rng.uniform(0, 2 * np.pi))}
        prof = WallProfile(kind, wall_x, params)
        f = prof.f(zs)
        shift = max(0.0, -MAX_PROTRUDE - f.min())  # 너무 튀어나오면 뒤로 민다
        if f.max() + shift > MAX_RECESS:
            continue
        params["shift"] = float(shift)
        return WallProfile(kind, wall_x, params)
    raise RuntimeError(f"벽 모양을 못 뽑음: {kind}")
