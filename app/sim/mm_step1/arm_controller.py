# 복사본: mobile_manipulation/src/mm/control/arm_controller.py (2026-12-02). 원본은 그 저장소에서 고친다. 여기서는 import 경로만 바꿈.
"""툴 끝 위치 이동량(Δx, Δy, Δz) → 관절 목표각. 툴 자세는 고정.

Step 1 행동 공간이 "TCP 위치 이동량"이라서, 정책·키보드가 주는 Δxyz를
팔의 position 서보가 받는 관절 목표각 6개로 바꿔 준다.

동작
1. 내부에 "툴 끝 목표 위치"를 들고 있다. step(delta)마다 delta만큼 옮긴다
   (한 번에 움직이는 양 제한 + 작업 공간 박스로 자르기)
2. 그 위치와 고정 자세(기본: 툴이 +x 벽을 수직으로 바라봄)를 만족하는 관절각을
   감쇠 최소자승(DLS) 차등 IK로 푼다. 시작값은 직전 관절 목표각 (연속성 유지)
3. 결과를 data.ctrl에 넣는다. 실제로 움직이는 건 mj_step을 돌리는 쪽 몫이다

목표 위치를 측정값이 아니라 내부 값으로 누적하는 이유: 서보가 따라가는 중에
측정값 기준으로 더하면 지연만큼 명령이 계속 깎여서 목표가 흘러내린다.

IK는 별도 MjData에서 풀기 때문에 시뮬레이션 상태(data)를 건드리지 않는다.

두산 API처럼 쓰는 이동 명령 (시뮬레이션을 직접 돌리며 끝날 때까지 기다림)
- movel(pos): 툴 끝을 직선으로 pos까지 (자세 고정). 중간에 until()이 참이면 멈춤 (예: 벽 접촉)
- movej(q): 관절각을 직선 보간해서 q까지. 툴 끝 경로는 곡선
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

# 열 = 툴 x·y·z 축의 월드 방향. 툴 z(막대 방향)가 월드 +x(벽 쪽), 툴 x는 아래(-z)
TOOL_FACING_WALL = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ]
)


@dataclass
class MoveResult:
    reached: bool  # 목표까지 가서 멈췄나
    stopped: bool  # until()이 참이 돼서 중간에 멈췄나
    steps: int  # 걸린 제어 스텝 수


class ArmController:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site: str = "tool_tip",
        target_rot: np.ndarray = TOOL_FACING_WALL,
        workspace: tuple[np.ndarray, np.ndarray] | None = None,
        max_step: float = 0.02,
        ik_iters: int = 50,
        ik_damping: float = 1e-4,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
        control_dt: float = 0.1,
    ) -> None:
        """
        site       : 제어할 점 (툴 끝)
        target_rot : 고정할 툴 자세 (3x3 회전행렬, 열 = 툴 축의 월드 방향)
        workspace  : (low, high) 툴 끝 목표 위치를 이 박스 안으로 자른다. None이면 안 자름
        max_step   : step() 한 번에 축마다 움직일 수 있는 최대 거리 (m)
        control_dt : movel/movej가 목표를 갱신하는 주기 (s)
        """
        self.model = model
        self.data = data
        self.site_id = model.site(site).id
        self.target_rot = np.asarray(target_rot, dtype=float)
        self.workspace = None if workspace is None else (np.asarray(workspace[0]), np.asarray(workspace[1]))
        self.max_step = max_step
        self.ik_iters = ik_iters
        self.ik_damping = ik_damping
        self.pos_tol = pos_tol
        self.rot_tol = rot_tol
        self.control_dt = control_dt
        self._n_substeps = max(1, int(round(control_dt / model.opt.timestep)))

        # 액추에이터가 움직이는 관절 = 팔 관절. 순서는 액추에이터 순서
        self.actuator_ids = np.arange(model.nu)
        joint_ids = model.actuator_trnid[:, 0]
        self.qpos_adr = model.jnt_qposadr[joint_ids]
        self.dof_adr = model.jnt_dofadr[joint_ids]
        self.q_low = model.jnt_range[joint_ids, 0]
        self.q_high = model.jnt_range[joint_ids, 1]

        self._ik_data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

        self.target_pos = data.site_xpos[self.site_id].copy()
        self.q_target = data.qpos[self.qpos_adr].copy()

    # ------------------------------------------------------------------ 공개 함수

    def sync(self) -> None:
        """목표를 현재 시뮬레이션 상태로 맞춘다 (리셋·외부에서 자세를 바꾼 뒤 호출)."""
        mujoco.mj_kinematics(self.model, self.data)
        self.target_pos = self.data.site_xpos[self.site_id].copy()
        self.q_target = self.data.qpos[self.qpos_adr].copy()
        self.data.ctrl[self.actuator_ids] = self.q_target

    def teleport(self, tip_pos: np.ndarray, q_init: np.ndarray | None = None) -> bool:
        """IK로 푼 자세로 팔을 바로 옮긴다 (속도 0). 에피소드 리셋용. 성공 여부를 돌려준다."""
        q, ok = self.solve_ik(tip_pos, self.q_target if q_init is None else q_init)
        self.data.qpos[self.qpos_adr] = q
        self.data.qvel[self.dof_adr] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.sync()
        return ok

    def step(self, delta: np.ndarray) -> np.ndarray:
        """툴 끝 목표를 delta(m)만큼 옮기고 data.ctrl을 갱신한다. 새 목표 위치를 돌려준다."""
        delta = np.clip(np.asarray(delta, dtype=float), -self.max_step, self.max_step)
        return self.set_target(self.target_pos + delta)

    def set_target(self, pos: np.ndarray, clip: bool = True) -> np.ndarray:
        """툴 끝 목표를 pos로 바꾼다 (clip이면 작업 공간으로 자름). IK가 못 풀면 닿는 데까지만 간다."""
        pos = np.asarray(pos, dtype=float)
        if clip and self.workspace is not None:
            pos = np.clip(pos, *self.workspace)
        q, ok = self.solve_ik(pos, self.q_target)
        self.q_target = q
        # 못 닿는 목표면 실제로 도달한 위치로 목표를 되돌려서, 목표가 혼자 멀어지지 않게 한다
        self.target_pos = pos if ok else self._ik_data.site_xpos[self.site_id].copy()
        self.data.ctrl[self.actuator_ids] = q
        return self.target_pos

    def solve_ik(self, pos: np.ndarray, q_init: np.ndarray) -> tuple[np.ndarray, bool]:
        """툴 끝 위치 pos + 자세 target_rot를 만족하는 관절각. (관절각, 수렴 여부)."""
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        q = np.clip(np.asarray(q_init, dtype=float).copy(), self.q_low, self.q_high)
        for _ in range(self.ik_iters):
            d.qpos[self.qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            err_p, err_r = self._pose_error(d, pos)
            if np.linalg.norm(err_p) < self.pos_tol and np.linalg.norm(err_r) < self.rot_tol:
                return q, True
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.site_id)
            jac = np.vstack([self._jacp[:, self.dof_adr], self._jacr[:, self.dof_adr]])
            err = np.concatenate([err_p, err_r])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + self.ik_damping * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.q_low, self.q_high)
        d.qpos[self.qpos_adr] = q
        mujoco.mj_kinematics(m, d)
        err_p, err_r = self._pose_error(d, pos)
        return q, bool(np.linalg.norm(err_p) < self.pos_tol and np.linalg.norm(err_r) < self.rot_tol)

    # ------------------------------------------------------------- movel / movej

    def movel(
        self,
        pos: np.ndarray,
        speed: float = 0.05,
        until: Callable[[], bool] | None = None,
        on_step: Callable[[], None] | None = None,
        clip: bool = False,
        settle_tol: float = 1e-3,
        timeout: float = 10.0,
    ) -> MoveResult:
        """툴 끝을 지금 목표 위치에서 pos까지 직선으로 옮긴다 (자세는 target_rot 고정).

        speed   : 툴 끝 목표가 움직이는 속도 (m/s)
        until   : 매 제어 스텝 뒤 호출. True면 그 자리에서 목표를 멈추고 끝낸다 (예: 벽 접촉)
        on_step : 매 제어 스텝 뒤 호출 (뷰어 갱신 등)
        clip    : True면 작업 공간으로 자른다. 기본 False (규칙 동작은 작업 공간 밖도 갈 수 있음.
                  예: 누르기는 벽 안쪽 몇 mm까지 목표를 넣는다)
        목표에 닿은 뒤 툴 끝이 settle_tol 안으로 들어올 때까지 기다린다. timeout(s)이 지나면 실패.
        """
        start = self.target_pos.copy()
        goal = np.asarray(pos, dtype=float)
        length = float(np.linalg.norm(goal - start))
        n_moves = max(1, int(np.ceil(length / (speed * self.control_dt))))
        max_steps = int(np.ceil(timeout / self.control_dt))
        steps = 0
        for i in range(1, max_steps + 1):
            if i <= n_moves:
                self.set_target(start + (goal - start) * i / n_moves, clip=clip)
            self._run_control_step(on_step)
            steps = i
            if until is not None and until():
                return MoveResult(reached=False, stopped=True, steps=steps)
            if i >= n_moves and np.linalg.norm(self.tip_pos - self.target_pos) < settle_tol:
                return MoveResult(reached=True, stopped=False, steps=steps)
        return MoveResult(reached=False, stopped=False, steps=steps)

    def movej(
        self,
        q: np.ndarray,
        duration: float = 2.0,
        on_step: Callable[[], None] | None = None,
        settle_tol: float = 1e-3,
        timeout: float = 10.0,
    ) -> MoveResult:
        """관절각을 지금 목표에서 q까지 duration(s) 동안 직선 보간한다. 툴 끝 경로는 곡선이 된다."""
        start = self.q_target.copy()
        goal = np.clip(np.asarray(q, dtype=float), self.q_low, self.q_high)
        n_moves = max(1, int(np.ceil(duration / self.control_dt)))
        max_steps = n_moves + int(np.ceil(timeout / self.control_dt))
        for i in range(1, max_steps + 1):
            if i <= n_moves:
                self.q_target = start + (goal - start) * i / n_moves
                self.data.ctrl[self.actuator_ids] = self.q_target
            self._run_control_step(on_step)
            if i >= n_moves and np.max(np.abs(self.data.qpos[self.qpos_adr] - goal)) < settle_tol:
                break
        # 끝난 자세의 툴 끝 위치를 새 목표로 (이후 step/movel이 여기서 이어감)
        d = self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[self.qpos_adr] = goal
        mujoco.mj_kinematics(self.model, d)
        self.target_pos = d.site_xpos[self.site_id].copy()
        reached = bool(np.max(np.abs(self.data.qpos[self.qpos_adr] - goal)) < settle_tol)
        return MoveResult(reached=reached, stopped=False, steps=i)

    # -------------------------------------------------------------- 현재 상태 조회

    @property
    def tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def rot_error_deg(self) -> float:
        """현재 툴 자세가 고정 자세에서 벗어난 각도 (도)."""
        cur = self.data.site_xmat[self.site_id].reshape(3, 3)
        cos = np.clip((np.trace(self.target_rot.T @ cur) - 1.0) / 2.0, -1.0, 1.0)
        return float(np.degrees(np.arccos(cos)))

    # ------------------------------------------------------------------ 내부

    def _run_control_step(self, on_step: Callable[[], None] | None) -> None:
        for _ in range(self._n_substeps):
            mujoco.mj_step(self.model, self.data)
        if on_step is not None:
            on_step()

    def _pose_error(self, d: mujoco.MjData, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        err_p = pos - d.site_xpos[self.site_id]
        cur = d.site_xmat[self.site_id].reshape(3, 3)
        # 작은 각도 근사의 자세 오차 (월드 기준 회전 벡터)
        err_r = 0.5 * sum(np.cross(cur[:, i], self.target_rot[:, i]) for i in range(3))
        return err_p, err_r
