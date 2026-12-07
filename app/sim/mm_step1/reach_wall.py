# 복사본: mobile_manipulation/src/mm/envs/reach_wall.py (2026-12-02). 원본은 그 저장소에서 고친다. 여기서는 import 경로만 바꿈.
"""Step 1 환경: 벽의 초록 점 정면 5 cm 앞으로 정렬 (RL) → 직선으로 눌러서 접촉 (movel).

RL 에피소드 = `ready` 자세에서 출발해 "점 정면 5 cm 앞"(p_pre)에 도착하기. 20초(200스텝) 제한.
누르기는 RL이 아니라 press()가 movel로 한다 (기획 문서 Step 1, 공통 원칙: RL은 짧은 구간에만).

LeRobot HIL-SERL 연동 (docs/01_LeRobot_HIL-SERL_연동.md)
- `gym_hil/R100ReachWall*-v0`로 등록된다 (mm/envs/__init__.py)
- 관측 Dict: agent_pos (목표 위치 포함) + 이미지 시 pixels{front, wrist}
- 행동: [Δx, Δy, Δz, 그리퍼] — Δxyz는 [-1, 1] × 한 스텝 거리 → ArmController.step()
  벽 8 cm 안에서는 한 스텝 축당 최대 5 mm(SLOW_STEP)로 자른다: 벽 가까이에선 천천히
  4번째 그리퍼 값은 무시한다 (그리퍼 없음). LeRobot 시뮬레이션 녹화가 행동을 [dx, dy, dz, gripper] 4개로
  고정해 두어서 형식만 맞춘 자리다. gym-hil 관례대로 0~2, 1 = 그대로. 3개만 줘도 동작한다

좌표: 월드 원점 = R100 base_link (바닥), +x = 로봇 앞(벽 쪽). 평평한 벽 표면 x = 0.766.

벽 모양 (2026-11-27, wall_shapes.py): flat(A) / fold(B, 앞뒤로 접힘) / curve(C, 앞뒤로 굴곡). wall_shapes 인자로 고른다.
- 점마다 표면 법선 n이 다르다 (x-z 평면 안, 위아래로 최대 30°). 정렬 지점 = 점 + 5 cm × n
- 툴 자세는 RL이 아니라 제어기가 맞춘다: 회차 처음 ORIENT_STEPS(1초) 동안 정면 → 점의 법선 방향으로 서서히 기울임
- "벽까지 거리"는 표면까지 최단 거리, 정렬의 앞뒤·좌우 오차는 법선 기준, 누르기는 −n 방향 직진
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .arm_controller import ArmController
from .arm_controller import TOOL_FACING_WALL
from .wall_shapes import (
    AREA_Z,
    N_SLATS,
    SHAPES,
    SLAT_HALF_THICK,
    SLAT_OVERLAP,
    WALL_Z,
    WallProfile,
    into_wall,
    quat_y,
    rot_y,
    fixed_profile,
    sample_profile,
)

SCENE_PATH = Path(__file__).resolve().parents[1] / "assets/mjcf/scenes/step1_wall.xml"

CONTROL_DT = 0.1  # 10 Hz
EPISODE_STEPS = 200  # 20초
MAX_STEP = 0.02  # 행동 1.0 = 한 스텝에 2 cm (축당 최대 0.2 m/s)
# 벽 가까이에선 천천히 (2026-11-26): 정렬 구간(벽 5 cm ± 5 mm)은 1 cm인데 한 스텝 2 cm면 건너뛰거나 지나친다.
# 벽 SLOW_GAP 안에서는 한 스텝 이동을 축당 SLOW_STEP까지로 자른다 (사람 키보드 5 mm는 그대로라 시연과 맞는다)
SLOW_GAP = 0.08
SLOW_STEP = 0.005
STANDOFF = 0.05  # 정렬 지점: 점 정면 5 cm 앞
# 툴 기울이기 (벽 모양 확장): 회차 처음 1초 동안 점의 법선 방향으로 서서히. 다 기울고(오차 3° 이하) 나서야 정렬 성공
ORIENT_STEPS = 10
ORIENT_TOL_DEG = 3.0

# 정렬 성공 조건 (잠정, 기획 문서)
ALIGN_TOL_YZ = 0.01  # 벽 평면 방향 오차 ≤ 1 cm
ALIGN_TOL_X = 0.005  # 벽까지 거리 5 cm ± 5 mm

# 점수 (10점 만점, 2026-11-26 사용자 요청) = 중앙 점수 + 시간 점수 − 벽 근처 감점
# - 중앙 점수: 누를 곳(정렬한 좌우·위아래)과 점 중심 거리 → 중앙 5점, 테두리(1 cm) 1점, 그 사이 직선, 점 밖 0점
# - 시간 점수: 정렬까지 걸린 시간 → 0초 5점, 20초 0점, 그 사이 직선
# - 벽 근처 감점: RL 중 툴 끝이 벽 5 cm 안에 있으면 1초마다 1점 (스텝마다 0.1점). 처음 0.1점에서 사용자 요청으로 올림
# 보상: 성공 스텝에 중앙 + 시간 점수를 보너스로, 벽 근처 감점은 그 스텝마다 바로 뺀다 → 회차 보상 합 ≈ 점수 + 거리 항
SCORE_CENTER, SCORE_EDGE = 5.0, 1.0
SCORE_TIME_MAX = 5.0
NEAR_WALL_GAP = 0.05
NEAR_WALL_PENALTY_PER_S = 1.0
# 벽 근처 감점이 이만큼 쌓이면(= 벽 5 cm 안에서 5초) 바로 실패로 끝내고 다음 회차로 (2026-11-26 사용자 요청)
PENALTY_LIMIT = 5.0
# −5에 닿아 끝나면 5점을 더 깎아 벽 근처 감점을 −10으로 (2026-11-27 사용자 요청): 벽에 붙어 있다 끝나는 게
# 멀리서 20초 헤매다 끝나는 것보다 확실히 손해가 되게 (벽 모양 학습에서 벽에 붙는 버릇이 다시 나옴)
PENALTY_LIMIT_EXTRA = 5.0
# 실패(20초 초과 또는 벽 근처 감점 −5)로 끝나면 끝난 위치와 정렬 목표 거리로 감점 (2026-11-26 사용자 요청):
# 거리 FAIL_DIST_FULL 이상이면 −FAIL_DIST_PENALTY_MAX, 그 사이 직선 (30 cm → −10, 1 cm당 −0.33)
# → 실패 점수는 −(벽 근처: 20초 초과면 5 미만, −5 도달이면 10) − (거리 최대 10) = 최소 −20, 성공은 0 ~ 10
FAIL_DIST_FULL = 0.30
FAIL_DIST_PENALTY_MAX = 10.0
CONTACT_PENALTY = 1.0  # 정렬 중 벽 접촉 (스텝당)
ACTION_PENALTY = 0.01  # × ‖a‖² (a는 [-1, 1] 정규화 행동)
# 방향 힌트 (2026-11-26 변경): 처음엔 매 스텝 −(정렬 지점까지 거리)였는데, 이게 매 스텝 쌓이는 마이너스라
# "벽에 붙어서 빨리 끝내기"가 이득처럼 보였다. → 매 스텝 SHAPING_SCALE × (이전 거리 − 지금 거리)로 바꿈.
# 다가가면 +, 멀어지면 −, 회차 합은 처음 거리 − 마지막 거리로 정해져서 빨리 끝내도 이득이 없다 (potential-based shaping)
SHAPING_SCALE = 10.0  # 1 cm 다가가면 +0.1

# "벽을 더듬다가 우연히 닿기"는 성공이 아니다 (2026-11-26 사용자 조건): 벽에는 점 정면 5 cm 앞에서 수직으로만 와야 한다
# - RL 작업 공간은 벽 WORKSPACE_FRONT_GAP 앞에서 잘라 RL로는 벽에 아예 못 닿게 함 (닿는 건 movel 누르기뿐)
# - 벽 가까이 가는 것 자체는 판정하지 않는다 (처음엔 4 cm 안이면 바로 실패였는데, 사용자 요청으로 뺌)
# - 누르기는 정렬 지점(벽 5 cm ± 5 mm)에서 출발해 옆으로 PRESS_MAX_LATERAL 넘게 안 밀리고 직진해야 성공
# - 정렬은 "5 cm 밖에서 들어왔을 때"만 성공: 벽 5.5 cm 밖으로 나가면 준비(armed), 4.5 cm 안으로 들어가면 해제.
#   해제된 채로는 정렬 구간에 있어도 성공이 아니다 (벽 가까이 갔다가 뒤로 빼면서 지나가는 경우 막기, 사용자 발견)
WORKSPACE_BACK = 0.20
WORKSPACE_FRONT_GAP = 0.03
PRESS_MAX_LATERAL = 0.002
PRESS_SETTLE_TIMEOUT = 1.0  # 누르기 전 멈추기 최대 시간 (s)
# 누르기 직진 속도. 5 cm/s면 관절 응답 차이로 옆으로 최대 4 mm 휘고, 2 cm/s면 1 mm 안 (2026-11-26 측정)
PRESS_SPEED = 0.02

# 누르기: 접촉하면 목표를 벽 안쪽 PRESS_DEPTH에 두고 유지한다.
# 측정 (2026-11-26): 목표 깊이 1 mm당 약 55 N (0 mm → 0 N, 0.5 mm → 25 N, 1 mm → 55 N, 3 mm → 200 N)
PRESS_DEPTH = 0.0005  # ≈ 25 N
PRESS_APPROACH_LIMIT = 0.005  # 접근 movel 목표: 벽 안쪽 5 mm (닿는 순간 멈추므로 실제로 가진 않음)

# 2차 (2026-11-27): 누른 채 HOLD_TIME 유지 → 벽에서 수직으로 빼고(movel) → ready로 복귀(movej). RL은 안 쓴다
# 측정: 닿는 순간 약 60~70 N 충격, 0.1초 뒤 24~29 N으로 안정 → 충격 구간(PRESS_SETTLE)은 유지 판정에서 뺀다
PRESS_SETTLE = 0.5  # 닿은 뒤 힘이 안정되는 시간 (s). press(hold_time=PRESS_SETTLE)
HOLD_TIME = 2.0  # 유지 시간 (s)
HOLD_FORCE_MIN = 10.0  # 유지 중 접촉력 하한 (N): 이보다 작으면 "누르고 있다"고 보기 어려움
HOLD_FORCE_MAX = 50.0  # 상한 (N): 보통 25~29 N, 두 배 가까이 되면 이상
RETREAT_SPEED = 0.05  # 벽에서 빼는 movel 속도 (m/s)
RETURN_TIME = 2.0  # ready로 돌아가는 movej 시간 (s)
RETURN_TOL = 0.005  # ready 툴 끝과의 거리 허용 (m)

TOOL_GEOMS = ("tool_rod", "tool_tip_sphere")
DOT_RADIUS = 0.01  # 지름 2 cm


def score(offset: float) -> float:
    """중앙 점수: 점 중심과의 거리 offset(m) → 중앙 5점, 테두리(반지름 1 cm) 1점, 그 사이 직선, 점 밖 0점."""
    if offset > DOT_RADIUS:
        return 0.0
    return SCORE_CENTER - (SCORE_CENTER - SCORE_EDGE) * offset / DOT_RADIUS


def fail_distance_penalty(distance: float) -> float:
    """실패로 끝났을 때 거리 감점 (양수): 정렬 목표까지 거리 → 0 cm 0점, 30 cm 이상 10점."""
    return FAIL_DIST_PENALTY_MAX * min(1.0, distance / FAIL_DIST_FULL)


def time_score(seconds: float) -> float:
    """시간 점수: 정렬까지 걸린 시간 → 0초 5점, 20초 0점, 그 사이 직선."""
    limit = EPISODE_STEPS * CONTROL_DT
    return SCORE_TIME_MAX * max(0.0, 1.0 - seconds / limit)


class R100ReachWallEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": int(round(1 / CONTROL_DT))}

    def __init__(
        self,
        image_obs: bool = False,
        render_mode: str | None = None,
        image_size: int = 128,
        reward_type: str = "dense",
        press_on_success: bool = False,
        press_depth: float = PRESS_DEPTH,
        # LeRobot make_robot_env가 넘기는 그리퍼 인자. 그리퍼가 없어서 받기만 하고 안 쓴다
        use_gripper: bool = False,
        gripper_penalty: float = 0.0,
        scene_path: str | Path = SCENE_PATH,
        wall_shapes: tuple[str, ...] | list[str] = ("flat",),
        random_walls: bool = False,
    ) -> None:
        """
        image_obs        : True면 관측에 카메라 이미지(front, wrist)를 넣는다 (LeRobot이 항상 True로 부름)
        reward_type      : "dense" (거리 기반) 또는 "sparse" (성공 1, 나머지 0)
        press_on_success : True면 정렬 성공 스텝 안에서 press()까지 실행하고 결과를 info["press"]에 넣는다
        press_depth      : 닿은 뒤 목표를 벽 안쪽으로 넣는 깊이 (m). 1 mm ≈ 55 N
        wall_shapes      : 회차마다 고를 벽 모양 ("flat", "fold", "curve"). 기본 평평한 벽만
        random_walls     : False(기본)면 모양마다 고정 벽 하나 (wall_shapes.FIXED_PARAMS, 2026-11-28),
                           True면 회차마다 기울기·꺾이는 높이·파장을 무작위로 뽑는다 (2026-11-27 방식)
        """
        if reward_type not in ("dense", "sparse"):
            raise ValueError(f"reward_type은 dense 또는 sparse: {reward_type}")
        self.image_obs = image_obs
        self.render_mode = render_mode
        self.image_size = image_size
        self.reward_type = reward_type
        self.press_on_success = press_on_success
        self.press_depth = press_depth

        self.wall_shapes = tuple(wall_shapes)
        self.random_walls = bool(random_walls)
        bad = set(self.wall_shapes) - set(SHAPES)
        if bad or not self.wall_shapes:
            raise ValueError(f"wall_shapes는 {SHAPES} 중에서: {wall_shapes}")
        spec = mujoco.MjSpec.from_file(str(scene_path))
        self._build_wall(spec)
        with warnings.catch_warnings():  # attach 빈 prefix 경고 (무해)
            warnings.simplefilter("ignore")
            self._model = spec.compile()
        self._data = mujoco.MjData(self._model)
        self._ready_key = self._model.key("ready").id
        self._mocap_id = self._model.body("target").mocapid[0]
        self._hint_mocap_id = self._model.body("pre_target").mocapid[0]
        self._hint_geom_id = self._model.geom("pre_target_hint").id
        self._tool_geom_ids = {self._model.geom(n).id for n in TOOL_GEOMS}
        m = self._model
        self._slat_ids = [m.geom(f"wall_slat{i}").id for i in range(N_SLATS)]
        self._area_ids = [m.geom(f"target_area_slat{i}").id for i in range(N_SLATS)]
        self._wall_low_id, self._wall_high_id = m.geom("wall_low").id, m.geom("wall_high").id
        self._wall_geom_ids = {*self._slat_ids, self._wall_low_id, self._wall_high_id}
        # 만들 때 body 원점에 둔 판은 MuJoCo가 "body와 같은 위치"로 표시해 두고 geom_pos를 무시한다 → 꺼서 회차마다 옮길 수 있게
        for gid in (*self._wall_geom_ids, *self._area_ids):
            m.geom_sameframe[gid] = 0

        mujoco.mj_resetDataKeyframe(self._model, self._data, self._ready_key)
        mujoco.mj_forward(self._model, self._data)
        self.wall_x = float(self._data.site("target_area_center").xpos[0])
        self.profile = WallProfile("flat", self.wall_x)
        self._apply_wall(self.profile)
        self._area_center = self._data.site("target_area_center").xpos.copy()
        # 점 전체가 영역 안에 들어오도록 반지름만큼 안쪽에서 뽑는다
        self._dot_half = np.array([0.25, (AREA_Z[1] - AREA_Z[0]) / 2]) - DOT_RADIUS  # 영역 50 × 50 cm

        self.controller = ArmController(
            self._model,
            self._data,
            # 앞쪽(벽 쪽) 경계는 벽 모양에 따라 step()에서 자른다 (표면에서 WORKSPACE_FRONT_GAP)
            # 위아래는 영역 ±5 cm: 기울어진 벽이면 정렬 지점(점 + 5 cm × 법선)이 영역 위·아래로 최대 2.5 cm 나간다
            workspace=(
                np.array([self.wall_x - WORKSPACE_BACK, -0.25, 0.30]),
                np.array([self.wall_x + 0.20, 0.25, 0.90]),
            ),
            max_step=MAX_STEP,
            control_dt=CONTROL_DT,
        )
        self._n_substeps = self.controller._n_substeps
        # 2차 복귀 목표: ready 관절각과 그때 툴 끝 (아직 ready 자세)
        self.ready_q = self._data.qpos[self.controller.qpos_adr].copy()
        self._check_data = mujoco.MjData(self._model)  # 점 뽑을 때 자세 충돌 확인용
        self._ready_tip = self.tip

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 2.0], dtype=np.float32),
            dtype=np.float32,
        )
        state_box = spaces.Box(-np.inf, np.inf, shape=(len(self.STATE_NAMES),), dtype=np.float32)
        if image_obs:
            img = spaces.Box(0, 255, shape=(image_size, image_size, 3), dtype=np.uint8)
            self.observation_space = spaces.Dict(
                {"agent_pos": state_box, "pixels": spaces.Dict({"front": img, "wrist": img})}
            )
        else:
            self.observation_space = spaces.Dict({"agent_pos": state_box})

        self._renderer: mujoco.Renderer | None = None
        # 뷰어 래퍼가 붙으면 여기에 sync 함수를 넣어 준다 (press 중 화면 갱신용). mm.envs.make_keyboard_env 참고
        self.viewer_sync: Callable[[], None] | None = None

        self.goal = self._area_center.copy()  # 점 중심 (벽 표면 위)
        self.normal = np.array([-1.0, 0.0, 0.0])  # 점의 표면 법선 (로봇 쪽)
        self.tilt = 0.0  # 툴을 기울일 각 (rad, y축 회전)
        self.pre_goal = self.goal + STANDOFF * self.normal

    # 관측 agent_pos 구성 (LeRobot observation.state). 순서를 바꾸면 정규화 범위(config)도 바꿔야 한다
    STATE_NAMES = (
        *(f"q{i}" for i in range(1, 7)),  # 관절각 (rad)
        *(f"dq{i}" for i in range(1, 7)),  # 관절 속도 (rad/s)
        "tip_x", "tip_y", "tip_z",  # 툴 끝 위치 (m)
        "pre_x", "pre_y", "pre_z",  # 정렬 목표 = 점 정면 5 cm 앞 (m)
        "err_x", "err_y", "err_z",  # pre - tip (m)
        # 벽 모양 확장 (2026-11-27). 뒤에 붙여서 앞 21개는 예전과 같다 (예전 모델은 앞 21개만 쓰면 됨)
        "n_x", "n_y", "n_z",  # 점의 표면 법선 (로봇 쪽)
        "wall_gap",  # 툴 끝에서 벽 표면까지 최단 거리 (m)
    )

    # ----------------------------------------------------------------- 속성
    # gym-hil PassiveViewerWrapper가 env.unwrapped.model / data를 쓴다

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    # ---------------------------------------------------------------- Gym API

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._ready_key)
        options = options or {}

        kind = options.get("wall") or self.wall_shapes[int(self.np_random.integers(len(self.wall_shapes)))]
        if isinstance(options.get("wall_profile"), WallProfile):
            self.profile = options["wall_profile"]
        else:
            self.profile = (sample_profile(kind, self.wall_x, self.np_random) if self.random_walls
                            else fixed_profile(kind, self.wall_x))
        self._apply_wall(self.profile)

        if "goal_yz" in options:
            yz = np.asarray(options["goal_yz"], dtype=float)
        else:
            yz = self._sample_dot()
        self.goal = np.array([float(self.profile.x(yz[1])), yz[0], yz[1]])
        self.normal = self.profile.normal(yz[1])
        self.tilt = self.profile.tilt(yz[1])
        self.pre_goal = self.goal + STANDOFF * self.normal
        self._goal_rot = rot_y(self.tilt) @ TOOL_FACING_WALL
        self._data.mocap_pos[self._mocap_id] = self.goal
        self._data.mocap_quat[self._mocap_id] = quat_y(self.tilt)
        self._data.mocap_pos[self._hint_mocap_id] = self.pre_goal
        self._update_hint()

        mujoco.mj_forward(self._model, self._data)
        self.controller.target_rot = TOOL_FACING_WALL.copy()  # ready는 정면. step()에서 서서히 기울임
        self.controller.sync()
        self._steps = 0
        self._prev_dist = float(np.linalg.norm(self.align_error()))  # 방향 힌트(거리 변화) 기준
        self.near_wall_penalty = 0.0  # 이번 회차 벽 근처 감점 누적 (점)
        self.armed = True  # 시작 자세는 벽 15 cm 앞 = 5 cm 밖
        self.fail_distance = 0.0  # 실패로 끝났을 때 거리 감점 (점)
        return self._observation(), self._info(success=False, contact=False)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=float)[:3], -1.0, 1.0)
        delta = a * MAX_STEP
        if self.wall_gap() < SLOW_GAP:  # 벽 가까이: 한 스텝 축당 5 mm까지로 자름 (키보드 5 mm는 그대로)
            # 축마다 따로 자르면 비스듬한 이동의 방향이 바뀐다 (기울어진 벽에서 법선을 따라 들어갈 때 축을 벗어남)
            # → 방향은 그대로 두고 가장 큰 축이 5 mm가 되게 줄인다 (2026-11-27. 한 축만 움직이는 키보드는 예전과 같음)
            delta = delta * min(1.0, SLOW_STEP / max(float(np.abs(delta).max()), 1e-9))
        # 툴 자세: 처음 ORIENT_STEPS 동안 정면 → 점의 법선 방향으로 서서히 (제어기 몫, RL 행동 아님)
        k = min(1.0, (self._steps + 1) / ORIENT_STEPS)
        self.controller.target_rot = rot_y(self.tilt * k) @ TOOL_FACING_WALL
        target = self.controller.target_pos + delta
        target[0] = min(target[0], self.profile.front_limit(target[2], WORKSPACE_FRONT_GAP))  # 벽 3 cm 앞까지만
        self.controller.set_target(target)
        for _ in range(self._n_substeps):
            mujoco.mj_step(self._model, self._data)
        self._steps += 1

        contact, _ = self.wall_contact()
        gap = self.wall_gap()
        # "5 cm 밖에서 들어왔나"는 실제 벽 표면까지 최단 거리로 본다. 점의 면을 무한히 늘린 평면까지 거리로 보면
        # 기울어진 벽에서 점과 멀리 떨어져 지나갈 때도 "벽 가까이 갔음"이 돼 버린다 (평평한 벽이면 둘이 같다)
        if gap > STANDOFF + ALIGN_TOL_X:
            self.armed = True
        elif gap < STANDOFF - ALIGN_TOL_X:
            self.armed = False
        success = self.is_aligned() and not contact and self.armed
        near_wall = gap < NEAR_WALL_GAP
        if near_wall:
            self.near_wall_penalty += NEAR_WALL_PENALTY_PER_S * CONTROL_DT
        self._update_hint()
        reward = self._reward(a, success, contact, near_wall)
        info = self._info(success=success, contact=contact)
        info["near_wall_penalty"] = self.near_wall_penalty
        info["armed"] = self.armed
        hit_limit = not success and self.near_wall_penalty >= PENALTY_LIMIT - 1e-9
        timeout = not success and self._steps >= EPISODE_STEPS
        if hit_limit or timeout:  # 실패로 끝: 끝난 위치와 목표 거리로 감점 (최대 −10)
            if hit_limit:  # 벽 근처 −5 도달: 5점 더 (벽 근처 −10)
                self.near_wall_penalty += PENALTY_LIMIT_EXTRA
                info["near_wall_penalty"] = self.near_wall_penalty
                if self.reward_type == "dense":
                    reward -= PENALTY_LIMIT_EXTRA
            self.fail_distance = fail_distance_penalty(float(np.linalg.norm(self.align_error())))
            info["fail_reason"] = "penalty_limit" if hit_limit else "timeout"
            info["fail_distance_penalty"] = self.fail_distance
            info["score"] = -self.near_wall_penalty - self.fail_distance
            if self.reward_type == "dense":
                reward -= self.fail_distance
            return self._observation(), reward, hit_limit, timeout, info
        if success:
            info["score_center"] = score(self.lateral_error())
            info["score_time"] = time_score(self._steps * CONTROL_DT)
            info["score"] = info["score_center"] + info["score_time"] - self.near_wall_penalty
        # 관측은 누르기 전에 찍는다: RL 에피소드는 정렬에서 끝나고, 누르기(movel)는 RL 밖이다
        # (누른 뒤에 찍으면 마지막 관측의 툴 끝이 벽에 붙어 있게 된다)
        obs = self._observation()
        if success and self.press_on_success:
            info["press"] = self.press(on_step=self._realtime_viewer_step)
        return obs, reward, bool(success), False, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, self.image_size, self.image_size)
        frames = []
        for cam in ("front", "wrist"):
            self._renderer.update_scene(self._data, camera=cam)
            frames.append(self._renderer.render())
        return frames

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------ 판정·보상

    @property
    def tip(self) -> np.ndarray:
        return self.controller.tip_pos

    def align_error(self) -> np.ndarray:
        """정렬 목표 - 툴 끝 (m, 월드)."""
        return self.pre_goal - self.tip

    def lateral_error(self, p: np.ndarray | None = None) -> float:
        """점의 법선에 수직인 방향 오차 (m): 툴 끝(또는 p)을 점 정면 축에서 얼마나 벗어났나. 평평한 벽이면 좌우·위아래."""
        e = self.goal - (self.tip if p is None else p)
        return float(np.linalg.norm(e - (e @ self.normal) * self.normal))

    def normal_error(self) -> float:
        """법선 방향 오차 (m) = 정렬 지점까지 벽 쪽으로 더 가야 하는 거리. 평평한 벽이면 예전 err_x."""
        return float(-(self.align_error() @ self.normal))

    def standoff_distance(self, p: np.ndarray | None = None) -> float:
        """점에서 법선 방향으로 툴 끝(또는 p)까지 거리 (m). 정렬 지점이면 5 cm."""
        return float(((self.tip if p is None else p) - self.goal) @ self.normal)

    def wall_gap(self) -> float:
        """툴 끝에서 벽 표면까지 최단 거리 (m)."""
        return self.profile.distance(self.tip)

    def tool_tilt_error_deg(self) -> float:
        """지금 툴 자세와 점의 법선에 맞춘 자세의 각도 차 (도)."""
        cur = self._data.site_xmat[self.controller.site_id].reshape(3, 3)
        cos = np.clip((np.trace(self._goal_rot.T @ cur) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos)))

    def is_aligned(self) -> bool:
        return bool(
            self.lateral_error() <= ALIGN_TOL_YZ
            and abs(self.normal_error()) <= ALIGN_TOL_X
            and self.tool_tilt_error_deg() <= ORIENT_TOL_DEG
        )

    def wall_contact(self) -> tuple[bool, float]:
        """(툴이 벽에 닿았나, 툴-벽 법선 접촉력 합 N)."""
        force = np.zeros(6)
        touching, total = False, 0.0
        d = self._data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self._wall_geom_ids and pair & self._tool_geom_ids:
                touching = True
                mujoco.mj_contactForce(self._model, d, i, force)
                total += abs(force[0])
        return touching, total

    def _reward(self, a: np.ndarray, success: bool, contact: bool, near_wall: bool) -> float:
        if self.reward_type == "sparse":
            return 1.0 if success else 0.0
        dist = float(np.linalg.norm(self.align_error()))
        r = SHAPING_SCALE * (self._prev_dist - dist)
        self._prev_dist = dist
        r -= ACTION_PENALTY * float(a @ a)
        if contact:
            r -= CONTACT_PENALTY
        if near_wall:
            r -= NEAR_WALL_PENALTY_PER_S * CONTROL_DT
        if success:
            r += score(self.lateral_error()) + time_score(self._steps * CONTROL_DT)
        return r

    def final_score(self, press: dict | None) -> dict[str, float]:
        """회차 최종 점수: 성공 0~10 (중앙 + 시간 − 벽 근처), 실패 −20~0 (−벽 근처 − 거리. 벽 근처 −5 도달이면 −10).
        중앙 점수는 실제로 누른 곳 기준, 누르기 실패면 중앙·시간 0점."""
        ok = bool(press and press["inside"])
        center = score(press["offset"]) if ok else 0.0
        t = time_score(self._steps * CONTROL_DT) if ok else 0.0
        dist = 0.0 if ok else self.fail_distance
        return {
            "center": center,
            "time": t,
            "penalty": self.near_wall_penalty,
            "distance": dist,
            "total": center + t - self.near_wall_penalty - dist,
        }

    # ------------------------------------------------------------ 누르기 (movel)

    def press(
        self,
        depth: float | None = None,
        speed: float = PRESS_SPEED,
        hold_time: float = 0.5,
        on_step: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """지금 툴 끝 위치에서 벽 쪽(점의 −법선 방향)으로만 직진해 누른다 (movel).

        1. 벽 쪽으로 직진하다가 닿는 순간 멈춘다 (서보 지연 때문에 이때 목표는 벽 몇 mm 안쪽 → 힘이 큼)
        2. 바로 목표를 벽 안쪽 depth(m)로 옮겨 힘을 맞추고 hold_time 동안 유지하며 접촉력을 잰다
        돌려주는 값: touched, inside(성공: 아래 조건 모두), offset(점 중심과 거리, m), force_max/force_mean (N, 유지 구간),
                    start_gap(출발할 때 벽까지 거리, m), max_lateral(직진 중 옆으로 밀린 최대 거리, m)
        성공(inside) = 벽 5 cm ± 5 mm에서 출발 + 옆으로 2 mm 넘게 안 밀림 + 처음 닿은 곳이 점 안
        """
        depth = self.press_depth if depth is None else depth
        # 0. 먼저 그 자리에 멈춘다: 정렬 성공은 팔이 움직이는 중에 판정되므로, 목표를 지금 툴 끝으로 두고
        #    속도가 거의 0이 될 때까지 기다린다 (실제 로봇도 movel 전에 정지). 안 멈추면 직진이 옆으로 끌려간다
        self.controller.set_target(self.tip, clip=False)
        for _ in range(int(round(PRESS_SETTLE_TIMEOUT / CONTROL_DT))):
            self.controller._run_control_step(on_step)
            if np.max(np.abs(self._data.qvel[self.controller.dof_adr])) < 1e-3:
                break
        start = self.tip
        start_gap = self.standoff_distance(start)
        n = self.normal
        # 출발점에서 −n 방향 직선, 표면 너머 5 mm까지 (닿는 순간 멈추므로 실제로 가진 않음)
        approach_goal = start - n * (start_gap + PRESS_APPROACH_LIMIT)
        lateral = [0.0]

        def track() -> None:
            d = self.tip - start
            lateral[0] = max(lateral[0], float(np.linalg.norm(d - (d @ n) * n)))
            if on_step is not None:
                on_step()

        result = self.controller.movel(
            approach_goal, speed=speed, until=lambda: self.wall_contact()[0], on_step=track, timeout=5.0
        )
        touched = self.wall_contact()[0]
        contact_tip = self.tip.copy()
        forces = []
        if touched:
            surface = contact_tip - self.standoff_distance(contact_tip) * n  # 닿은 곳을 점의 면 위로
            self.controller.set_target(surface - n * depth, clip=False)
            for _ in range(int(round(hold_time / CONTROL_DT))):
                self.controller._run_control_step(on_step)
                forces.append(self.wall_contact()[1])
        offset = self.lateral_error(contact_tip)
        from_standoff = start_gap >= STANDOFF - ALIGN_TOL_X
        straight = lateral[0] <= PRESS_MAX_LATERAL
        return {
            "touched": bool(touched),
            "inside": bool(touched and offset <= DOT_RADIUS and from_standoff and straight),
            "offset": offset,
            "score_center": score(offset) if (touched and from_standoff and straight) else 0.0,
            "start_gap": start_gap,
            "max_lateral": lateral[0],
            "from_standoff": bool(from_standoff),
            "straight": bool(straight),
            "force_max": float(max(forces)) if forces else 0.0,
            "force_mean": float(np.mean(forces)) if forces else 0.0,
            "steps": result.steps,
        }

    def hold_and_return(
        self,
        press: dict[str, Any],
        hold_time: float = HOLD_TIME,
        on_step: Callable[[], None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """2차: press(hold_time=PRESS_SETTLE) 다음에 부른다.

        1. 누른 채 hold_time 동안 유지하며 매 스텝 접촉력을 잰다 (점 안 + 계속 닿음 + 힘이 하한~상한)
        2. movel: 벽에서 수직으로(−x) 정렬 지점(벽 5 cm 앞)까지 뺀다 (옆으로 끌리며 벽을 긁지 않게)
        3. movej: ready 관절각으로 돌아간다
        on_phase("hold" | "retreat" | "return"): 단계가 바뀔 때 (영상 글자용)
        돌려주는 값: held(유지 성공), hold_force_min/max/mean, returned(ready 툴 끝 5 mm 안), return_error, success(전체)
        """
        forces: list[float] = []
        touching = True
        if press["touched"]:
            if on_phase:
                on_phase("hold")
            for _ in range(int(round(hold_time / CONTROL_DT))):
                self.controller._run_control_step(on_step)
                t, f = self.wall_contact()
                touching &= t
                forces.append(f)
        held = bool(
            press["inside"] and forces and touching and min(forces) >= HOLD_FORCE_MIN and max(forces) <= HOLD_FORCE_MAX
        )
        if on_phase:
            on_phase("retreat")
        back = self.tip + (STANDOFF - self.standoff_distance()) * self.normal  # 법선 방향으로 5 cm 앞까지
        self.controller.movel(back, speed=RETREAT_SPEED, on_step=on_step, timeout=3.0)
        if on_phase:
            on_phase("return")
        self.controller.movej(self.ready_q, duration=RETURN_TIME, on_step=on_step, timeout=3.0)
        self.controller.target_rot = TOOL_FACING_WALL.copy()  # ready = 정면 자세
        err = float(np.linalg.norm(self.tip - self._ready_tip))
        returned = err <= RETURN_TOL
        return {
            "held": held,
            "hold_force_min": float(min(forces)) if forces else 0.0,
            "hold_force_max": float(max(forces)) if forces else 0.0,
            "hold_force_mean": float(np.mean(forces)) if forces else 0.0,
            "returned": bool(returned),
            "return_error": err,
            "success": bool(held and returned),
        }

    def _realtime_viewer_step(self) -> None:
        if self.viewer_sync is not None:
            self.viewer_sync()
            import time

            time.sleep(CONTROL_DT)

    # ---------------------------------------------------------------- 내부

    def _build_wall(self, spec: mujoco.MjSpec) -> None:
        """장면의 평평한 벽 판 1장을 판 여러 장으로 바꾼다 (모양은 _apply_wall에서 회차마다)."""
        spec.delete(spec.geom("wall"))
        spec.delete(spec.geom("target_area"))
        body = spec.body("wall")
        box = mujoco.mjtGeom.mjGEOM_BOX
        # MuJoCo는 만들 때(compile) 판 위치·크기로 충돌 검사 범위(BVH)를 정해 두고 회차마다 다시 안 정한다.
        # → 만들 때는 판이 움직일 수 있는 범위(앞뒤 −7 ~ +17 cm, 높이 ±3 cm)를 다 덮는 큰 상자로 만들고,
        #   _apply_wall에서 실제 크기·위치로 바꾼다 (그래야 옮긴 판과 툴의 충돌을 놓치지 않는다)
        cover = [0.12, 0.75, 0.03]
        x_mid = 0.05
        zs = np.linspace(*AREA_Z, N_SLATS + 1)
        for i in range(N_SLATS):
            z = (zs[i] + zs[i + 1]) / 2
            body.add_geom(name=f"wall_slat{i}", type=box, size=cover, pos=[x_mid, 0, z], material="wall")
        for i in range(N_SLATS):  # 주황 목표 영역: 표면 바로 앞 얇은 판 (충돌 X)
            z = (zs[i] + zs[i + 1]) / 2
            body.add_geom(
                name=f"target_area_slat{i}", type=box, size=[0.0005, 0.25, 0.006], pos=[0, 0, z],
                material="target_area", contype=0, conaffinity=0,
            )
        low_h = (AREA_Z[0] - WALL_Z[0]) / 2
        high_h = (WALL_Z[1] - AREA_Z[1]) / 2
        body.add_geom(name="wall_low", type=box, size=[0.12, 0.75, low_h], pos=[x_mid, 0, WALL_Z[0] + low_h], material="wall")
        body.add_geom(name="wall_high", type=box, size=[0.12, 0.75, high_h], pos=[x_mid, 0, AREA_Z[1] + high_h], material="wall")

    def _apply_wall(self, profile: WallProfile) -> None:
        """판들을 profile 모양으로 옮긴다 (벽 body 기준 좌표)."""
        m = self._model
        for i, (mid, theta, half) in enumerate(profile.segments()):
            u = into_wall(theta)
            q = quat_y(theta)
            m.geom_pos[self._slat_ids[i]] = mid + u * SLAT_HALF_THICK
            m.geom_quat[self._slat_ids[i]] = q
            m.geom_size[self._slat_ids[i]] = [SLAT_HALF_THICK, 0.75, half + SLAT_OVERLAP]
            m.geom_pos[self._area_ids[i]] = mid - u * 0.0005
            m.geom_quat[self._area_ids[i]] = q
            m.geom_size[self._area_ids[i]][2] = half
        lo, hi = float(profile.f(AREA_Z[0])), float(profile.f(AREA_Z[1]))
        m.geom_pos[self._wall_low_id] = [lo + SLAT_HALF_THICK, 0.0, (WALL_Z[0] + AREA_Z[0]) / 2]
        m.geom_pos[self._wall_high_id] = [hi + SLAT_HALF_THICK, 0.0, (AREA_Z[1] + WALL_Z[1]) / 2]
        m.geom_size[self._wall_low_id][0] = SLAT_HALF_THICK
        m.geom_size[self._wall_high_id][0] = SLAT_HALF_THICK

    def _sample_dot(self) -> np.ndarray:
        """점 위치 (y, z). 꺾인 선에 걸치는 곳, 정렬 지점에서 다른 면까지 5 cm가 안 되는 곳(오목한 데)은 빼고 다시 뽑는다."""
        for _ in range(1000):
            yz = self._area_center[1:] + self.np_random.uniform(-self._dot_half, self._dot_half)
            crease = self.profile.crease
            if crease is not None and abs(yz[1] - crease) < DOT_RADIUS + 0.01:
                continue
            goal = np.array([float(self.profile.x(yz[1])), yz[0], yz[1]])
            n = self.profile.normal(yz[1])
            pre = goal + STANDOFF * n
            if self.profile.distance(pre) < STANDOFF - 1e-3:
                continue
            if not self._pose_feasible(goal, n, self.profile.tilt(yz[1])):
                continue
            return yz
        raise RuntimeError("점 위치를 못 뽑음")

    def _pose_feasible(self, goal: np.ndarray, n: np.ndarray, tilt: float) -> bool:
        """정렬 지점과 누르기 직전 자세를 팔이 낼 수 있나 (IK + 몸체 충돌 없음).
        예: 아래쪽 점이 아래를 보는 면이면 툴이 위를 향해서 손목이 R100 몸체에 닿는다 (2026-11-27 확인) → 그런 점은 안 뽑는다."""
        if tilt == 0.0:
            return True  # 평평한 벽 영역 전체는 확인됨
        c = self.controller
        saved = c.target_rot
        q, ok = self.ready_q.copy(), False
        try:
            for pos in (goal + STANDOFF * n, goal + 0.003 * n):
                for frac in (0.25, 0.5, 0.75, 1.0):  # 자세를 서서히 바꿔 가며 (한 번에 풀면 IK가 엉뚱한 데로 감)
                    c.target_rot = rot_y(tilt * frac) @ TOOL_FACING_WALL
                    q, ok = c.solve_ik(pos, q)
                if not ok:
                    return False
                d = self._check_data
                d.qpos[:] = self._data.qpos
                d.qpos[c.qpos_adr] = q
                mujoco.mj_fwdPosition(self._model, d)
                if d.ncon > 0:
                    return False
        finally:
            c.target_rot = saved
        return True

    def _update_hint(self) -> None:
        """정렬 지점 표시 공 색: 좌우·위아래가 맞으면 초록, 아니면 노랑 (뷰어 전용, 이미지에 안 나옴)."""
        aligned_yz = self.lateral_error() <= ALIGN_TOL_YZ
        self._model.geom_rgba[self._hint_geom_id] = (0.1, 0.9, 0.2, 0.45) if aligned_yz else (1.0, 0.9, 0.1, 0.35)

    def _observation(self) -> dict[str, Any]:
        q = self._data.qpos[self.controller.qpos_adr]
        dq = self._data.qvel[self.controller.dof_adr]
        tip = self.tip
        state = np.concatenate(
            [q, dq, tip, self.pre_goal, self.pre_goal - tip, self.normal, [self.wall_gap()]]
        ).astype(np.float32)
        obs: dict[str, Any] = {"agent_pos": state}
        if self.image_obs:
            front, wrist = self.render()
            obs["pixels"] = {"front": front, "wrist": wrist}
        return obs

    def _info(self, success: bool, contact: bool) -> dict[str, Any]:
        err = self.align_error()
        return {
            "succeed": bool(success),
            "is_success": bool(success),
            "distance": float(np.linalg.norm(err)),
            "error_yz": self.lateral_error(),  # 법선에 수직인 오차 (평평한 벽이면 좌우·위아래)
            "error_x": self.normal_error(),  # 법선 방향 오차 (평평한 벽이면 앞뒤)
            "wall_contact": bool(contact),
            "goal": self.goal.copy(),
            "wall_shape": self.profile.kind,
            "tilt_deg": float(np.degrees(self.tilt)),
        }


def rule_action(env: R100ReachWallEnv) -> np.ndarray:
    """규칙 정책 (RL 비교 기준, 테스트용): 점의 법선 위 8 cm 지점으로 간 뒤, 법선을 따라 정렬 지점까지 직진.
    평평한 벽이면 ready(벽 15 cm 앞)에서 정렬 지점으로 바로 가는 것과 거의 같다.
    기울어진 벽에서 정렬 지점으로 바로 가면 비스듬히 들어가다 벽 5 cm 안을 스친다 (꺾인 벽 아래 면 등)."""
    far = env.goal + 0.08 * env.normal
    on_axis = env.lateral_error(env.controller.target_pos) < 0.003
    target = env.pre_goal if on_axis else far
    d = (target - env.controller.target_pos) / MAX_STEP
    return d / max(1.0, float(np.abs(d).max()))  # 방향 유지 (축마다 자르지 않음)

