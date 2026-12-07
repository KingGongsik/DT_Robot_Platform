"""학습 [4] 배치 → MuJoCo 작업 장면 + 키보드 조종(모방학습 시연 녹화).

좌표: 로봇 좌표 = 로봇 받침 바닥 중심이 원점, 로봇 정면 +x (twin_reach 와 같은 약속).
트윈 좌표 → 로봇 좌표 = twin_reach.to_robot(slot, p), slot = {base, yaw, floor_z}.

장면 = 로봇 모델 + 손(tools.attach) + 주변 트윈 부품 볼록 조각(정적 충돌체) + 물체(직육면체, 자유 관절) + 놓을 곳·목표 표시.
조종: 툴 끝(tcp) 목표 위치를 키로 옮기고, 손은 아래를 보게 고정(Q/E 로 손목 돌리기). 감쇠 최소제곱 IK → 팔 관절 위치 서보.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from app.robots import robot_models as RM
from app.sim import twin_reach as TR
from app.robots.tools import attach, TOOLS

CTRL_DT = 0.05            # 20 Hz (녹화 fps)
EPISODE_S = 40.0
SPEED = 0.25              # 툴 끝 이동 m/s
ACCEL = 2.0               # 툴 끝 가속 m/s² (키를 누르자마자 최고 속도로 튀지 않게 → 잡은 물체가 덜 빠짐)
YAW_SPEED = 1.2           # 손목 rad/s
ARM_JOINTS = {"m1013": [f"joint_{i}" for i in range(1, 7)], "r100_m1013": [f"arm_joint_{i}" for i in range(1, 7)]}
HOME = np.array([0, 0, 1.5708, 0, 1.5708, 0])    # 팔 ㄱ자, 손이 아래를 봄
SKIP = {"world", "twin"}
CAM_W, CAM_H = 160, 120       # 녹화 영상 크기 (카메라마다)
CAMS = ("top", "wrist")        # 녹화하는 카메라
VIEW_W, VIEW_H = 384, 288      # 화면 표시용 크기
VIEW_CAMS = ("top", "wrist", "side")   # side = 조종 도움용 (옆에서 수평으로, 높이 보기), 녹화 안 함


def _look_quat(pos, target, up=(0, 0, 1.0)):
    """MuJoCo 카메라는 -z 를 본다 → pos 에서 target 을 보는 쿼터니언 (화면 위쪽 = up 쪽)"""
    f = np.asarray(target, float) - np.asarray(pos, float); f /= np.linalg.norm(f)
    z = -f
    x = np.cross(np.asarray(up, float), z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x); y = np.cross(z, x)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.stack([x, y, z], 1).ravel())
    return q


def setup_hash(robot: str, task: str, tool: str | None, setup: dict) -> str:
    keep = {k: setup.get(k) for k in ("robot", "object", "goal", "target", "objSize", "mount")}
    s = json.dumps([robot, task, tool, keep], sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:8]


def _add_twin_visuals(spec, tw, slot, nodes) -> int:
    """노드의 vis (Export 0.3 보기용 OBJ) 를 카메라에만 보이는 geom 으로 넣는다 (충돌 없음, group 2).
    배치마다 몸 하나: 로봇 기준 위치 + yaw 차이. 같은 OBJ·텍스처는 한 번만 불러옴."""
    meshes, mats, n = {}, {}, 0
    yaw0 = float(slot.get("yaw") or 0)
    for i, nd in enumerate(nodes):
        vs = nd.get("vis")
        if not vs:
            continue
        p = TR.to_robot(slot, [vs["pos"]])[0]
        a = (float(vs["yaw"]) - yaw0) / 2
        b = tw.add_body(name=f"twin_vis{i}", pos=[float(p[0]), float(p[1]), float(p[2])], quat=[np.cos(a), 0, 0, np.sin(a)])
        for part in vs["parts"]:
            f = part["obj"]
            if not Path(f).exists():
                continue
            if f not in meshes:
                m = spec.add_mesh(name=f"tvm{len(meshes)}", file=f)
                m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                meshes[f] = m.name
            key = (tuple(np.round(part["rgba"], 4)), part.get("tex"))
            if key not in mats:
                mt = spec.add_material(name=f"tvmat{len(mats)}", rgba=list(part["rgba"]))
                mt.specular, mt.shininess = 0.2, 0.3
                if part.get("tex") and Path(part["tex"]).exists():
                    t = spec.add_texture(name=f"tvtex{len(mats)}", type=mujoco.mjtTexture.mjTEXTURE_2D, file=part["tex"])
                    tx = [""] * len(mt.textures); tx[mujoco.mjtTextureRole.mjTEXROLE_RGB] = t.name; mt.textures = tx
                mats[key] = mt.name
            g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=meshes[f], material=mats[key])
            g.group, g.contype, g.conaffinity, g.density = 2, 0, 0, 0
            n += 1
    return n


def build(robot: dict, task: str, tool: str | None, setup: dict, nodes: list[dict]) -> tuple[mujoco.MjModel, dict]:
    rid = robot["id"]
    if rid not in ARM_JOINTS:
        raise ValueError("이 로봇은 아직 팔 조종 장면이 없어요 (로봇팔·모바일 매니퓰레이터만)")
    rb = setup["robot"]
    slot = {"base": rb["p"][:2], "yaw": float(rb.get("yaw") or 0.0), "floor_z": float(rb["p"][2])}
    p = Path(robot["model"])
    spec = mujoco.MjSpec.from_file(str(p.parent / "scene.xml" if rid == "m1013" else p))
    spec.option.timestep = 0.001        # 0.002 면 잡은 물체가 손가락 사이에서 미끄러짐
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC      # 잡기: 타원 마찰 원뿔 + impratio (물체가 손에서 천천히 미끄러지는 것 방지)
    spec.option.impratio = 10
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]     # 카메라 영상이 하얗게 날아가지 않게
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.visual.headlight.specular = [0, 0, 0]
    if tool:
        attach(spec, RM.FLANGE[rid], tool)
    joints = ARM_JOINTS[rid]
    if rid == "m1013":                       # 원본은 토크 모터 → 위치 서보 + 중력 보상
        for a in list(spec.actuators):
            if a.target in joints:
                spec.delete(a)
        for i in range(1, 7):
            spec.body(f"link_{i}").gravcomp = 1
        for j in joints:
            spec.joint(j).damping = [5, 0, 0]          # 원본 감쇠 800/300 은 토크 제어용 → 서보가 너무 느려짐
            spec.joint(j).armature = 0.1
            a = spec.add_actuator(name="pos_" + j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=3000, kv=150)
            a.forcerange = [-350, 350]; a.forcelimited = True
    # 손에도 중력 보상 (팔 서보가 손 무게 때문에 처지지 않게)
    for b in spec.bodies:
        if b.name.startswith("ee_"):
            b.gravcomp = 1
    wb = spec.worldbody
    mount = float(setup.get("mount") or 0.0) if rid == "m1013" else 0.0
    if rid == "m1013":                        # 밑동 메시가 월드에 바로 붙어 있음 → body "base_link" 로 옮김 (받침대 위로 같이 올라가고 화면에도 그려짐)
        bl = wb.add_body(name="base_link", pos=[0, 0, mount])
        for g in [g for g in spec.geoms if g.parent.name == "world" and g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            ng = bl.add_geom(type=g.type, meshname=g.meshname, material=g.material, pos=list(g.pos), quat=list(g.quat))
            ng.group, ng.contype, ng.conaffinity, ng.density = g.group, g.contype, g.conaffinity, 0
            spec.delete(g)
        l1 = spec.body("link_1")
        l1.pos = [l1.pos[0], l1.pos[1], l1.pos[2] + mount]
    if mount > 0:                             # 받침대 상자
        pd = wb.add_body(name="pedestal", pos=[0, 0, mount / 2])
        g = pd.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.16, 0.16, mount / 2], rgba=[0.35, 0.37, 0.42, 1])
        g.group = 1; g.contype, g.conaffinity = 3, 3
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms):
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.7, 0.7, 0.72, 1])
    for g in spec.geoms:                      # 바닥도 손과 부딪히게 · 카메라에는 트윈 바닥처럼 회색
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.contype, g.conaffinity = 3, 3
            g.material = ""; g.rgba = [0.48, 0.49, 0.52, 1]
    # 트윈 부품 (정적)
    tw = wb.add_body(name="twin")
    k = 0
    nvis = _add_twin_visuals(spec, tw, slot, nodes)       # Export 0.3: 카메라에 진짜 모습 (OBJ·색·텍스처)
    for n in nodes:
        for h in n["hulls"]:
            v = TR.to_robot(slot, h)
            if v[:, 2].max() < 0.01 or v[:, 2].min() > 2.4 or np.linalg.norm(v[:, :2], axis=1).min() > 2.2:
                continue
            v = TR._thicken(v)
            spec.add_mesh(name=f"twin{k}", uservert=v.ravel().tolist())
            g = tw.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"twin{k}", rgba=[0.6, 0.62, 0.68, 1])
            g.group = 3 if n.get("vis") else 2    # 보기 형상이 있으면 충돌 조각은 숨김 / 없으면 조각이 카메라에 보임 (3D 화면용 GLB 에는 안 넣음: body "twin" 은 SKIP)
            g.contype, g.conaffinity = 3, 3                      # 화면에는 트윈 GLB 가 이미 있음
            k += 1
    info = {"slot": slot, "joints": joints, "n_twin": k, "n_twin_vis": nvis, "task": task, "tool": tool, "mount": mount}
    if setup.get("object"):
        a = float(setup.get("objSize") or 0.1)
        op = TR.to_robot(slot, [setup["object"]["p"]])[0]
        ob = wb.add_body(name="object", pos=[op[0], op[1], op[2] + a / 2 + 0.003])
        ob.add_freejoint(name="object")
        g = ob.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[a / 2] * 3, rgba=[0.96, 0.62, 0.04, 1], mass=0.15,
                        friction=[1.2, 0.05, 0.002], condim=6)
        g.solref = [0.004, 1]; g.solimp = [0.95, 0.99, 0.001, 0.5, 2]      # 손가락과 같은 단단한 접촉 (미끄러짐 방지)
        g.group = 1
        g.contype, g.conaffinity = 3, 3
        info["object0"] = ob.pos.tolist(); info["obj_size"] = a
    # 카메라 2대: 상단(작업 위 고정) · 손목(손에 붙음)
    pts = [np.array([0.0, 0.0, mount + 0.3])] + [TR.to_robot(slot, [setup[k]["p"]])[0] for k in ("object", "goal", "target") if setup.get(k)]
    look = np.mean(pts, 0); look[2] = max(np.mean([p[2] for p in pts[1:]] or [0.5]), 0.0)
    cpos = look + np.array([-0.35, 0.0, 1.9])
    cb = wb.add_body(name="cam_top_body", pos=cpos.tolist())
    g = cb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.035, 0.03], rgba=[0.12, 0.13, 0.16, 1], contype=0, conaffinity=0)
    g.group = 1
    cb.add_camera(name="top", pos=[0, 0, 0], quat=_look_quat(cpos, look, up=(1, 0, 0)).tolist(), fovy=60)   # 화면 위 = 로봇 앞(W)
    # 옆 카메라: 로봇→작업 방향의 옆에서 수평으로 (높이 맞추기용)
    d = look[:2] / (np.linalg.norm(look[:2]) or 1.0)
    side = np.array([-d[1], d[0]])
    spos = np.array([look[0] + side[0] * 1.8, look[1] + side[1] * 1.8, max(look[2], 0.0) + 0.35])
    slook = np.array([look[0], look[1], max(look[2], 0.0) + 0.2])
    sb = wb.add_body(name="cam_side_body", pos=spos.tolist())
    sb.add_camera(name="side", pos=[0, 0, 0], quat=_look_quat(spos, slook).tolist(), fovy=55)
    ee = next((b for b in spec.bodies if b.name.startswith("ee_") and b.parent.name == RM.FLANGE[rid]), None)
    if ee is not None:
        wc = ee.add_body(name="cam_wrist_body", pos=[0.0, 0.07, 0.06])
        g = wc.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.018, 0.012, 0.015], rgba=[0.12, 0.13, 0.16, 1], contype=0, conaffinity=0)
        g.group = 1
        # 손 축(+z = 손끝 방향)을 보고, 손끝 쪽으로 조금 기울임
        wc.add_camera(name="wrist", pos=[0, 0, 0.02], quat=_look_quat([0, 0.07, 0.06], [0, 0, 0.2]).tolist(), fovy=75)
    for key, rgba, shape in (("goal", [0.09, 0.64, 0.29, 0.55], "disc"), ("target", [0.94, 0.27, 0.27, 1], "sphere")):
        if setup.get(key):
            gp = TR.to_robot(slot, [setup[key]["p"]])[0]
            mb = wb.add_body(name=key + "_mark", pos=gp.tolist())
            g = mb.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER if shape == "disc" else mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[0.07, 0.002, 0] if shape == "disc" else [0.02, 0, 0], rgba=rgba, contype=0, conaffinity=0)
            g.group = 1
            info[key] = gp.tolist()
    return spec.compile(), info


class TeleopSession:
    """키보드 조종 한 판. step(keys) 를 CTRL_DT 마다 부른다."""

    def __init__(self, model: mujoco.MjModel, info: dict, seed: int = 0):
        self.m, self.info = model, info
        self.d = mujoco.MjData(model)
        self.dk = mujoco.MjData(model)       # IK 계산용
        m = model
        self.jid = [m.joint(j).id for j in info["joints"]]
        self.qadr = np.array([m.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in self.jid])
        self.act = [next(a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == j) for j in self.jid]
        self.tcp = m.site("tcp").id
        names = [m.actuator(a).name for a in range(m.nu)]
        self.grip_act = [names.index(n) for n in ("ee_grip", "ee_grip_r", "ee_suction") if n in names] or None
        self.grip_open_val = 0.0425 if "ee_grip" in names else 0.0
        self.grip_close_val = 0.0 if "ee_grip" in names else 30.0
        self.obj = m.body("object").id if "object0" in info else None
        self.objq = m.jnt_qposadr[m.joint("object").id] if self.obj is not None else None
        self.rec_bodies = [b for b in range(1, m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) not in SKIP
                           and any(m.geom_bodyid[g] == b and m.geom_group[g] <= 2 for g in range(m.ngeom))]
        self.substeps = int(round(CTRL_DT / m.opt.timestep))
        self.cams = [c for c in CAMS if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) >= 0]
        self.view_cams = [c for c in VIEW_CAMS if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) >= 0]
        self.renderer = None              # 렌더링하는 스레드에서 처음 쓸 때 만든다 (GL 문맥은 스레드마다)
        self.view_renderer = None
        self._align_wrist = True
        self.obj_home = None              # 녹화 전에 사람이 옮긴 물체 시작 자리 (로봇 좌표). None = 배치 그대로 (±2 cm 흔들기)
        tw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "twin")
        not_robot = {0, tw, self.obj if self.obj is not None else -1} | {
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("pedestal", "cam_top_body", "cam_side_body", "goal_mark", "target_mark")}
        self.twin_body = tw
        self.robot_bodies = np.array([b for b in range(m.nbody) if b not in not_robot], int)
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ---------- IK
    def _rot_des(self):
        z = np.array([0, 0, -1.0]); x = np.array([np.cos(self.wyaw), np.sin(self.wyaw), 0])
        return np.stack([x, np.cross(z, x), z], 1)          # 열 = 축

    def _ik(self, q, p_des, iters=8):
        m, d = self.m, self.dk
        Rd = self._rot_des()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.tcp].reshape(3, 3)
            ep = p_des - d.site_xpos[self.tcp]
            er = 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))
            e = np.concatenate([ep, er * 0.5])
            if np.linalg.norm(e) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.tcp)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr] * 0.5])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            q = q + np.clip(dq, -0.2, 0.2)
        return q

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    # ---------- 한 판
    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        self.wyaw = 0.0
        if self.obj is not None:                            # 물체 시작 위치를 조금씩 흔들기 (±2 cm, ±15°)
            if self.obj_home is not None:
                p0 = self.obj_home.copy()
            else:
                p0 = np.array(self.info["object0"]); p0[:2] += self.rng.uniform(-0.02, 0.02, 2)
            yaw = self.rng.uniform(-0.26, 0.26)
            d.qpos[self.objq:self.objq + 3] = p0
            d.qpos[self.objq + 3:self.objq + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            ref = np.array(self.info["object0"])          # 팔 시작 자세는 배치한 자리 기준으로 고정 (옮긴 물체 쪽을 미리 보면 정답을 알려 주는 셈)
        else:
            ref = np.array(self.info.get("target") or [0.5, 0, 0.6])
        start = np.array([min(max(ref[0] * 0.6, 0.35), 0.6), ref[1] * 0.6, max(ref[2] + 0.30, 0.45)])
        q = HOME.copy()
        for _ in range(30):
            q = self._ik(q, start, iters=10)
        d.qpos[self.qadr] = q
        self.q_des = q.copy(); self.p_des = start.copy()
        self.grip_closed = False
        self._apply_ctrl()
        mujoco.mj_forward(m, d)
        for _ in range(100):                               # 가라앉히기
            mujoco.mj_step(m, d)
        self.p_des = self.tcp_pos()
        self.v = np.zeros(3)
        self.t = 0.0
        if getattr(self, "_align_wrist", False):
            self._align_wrist = False
            self._roll_wrist_cam()
        self.buf = {"state": [], "env": [], "action": []} | {f"img_{c}": [] for c in self.cams}

    def _roll_wrist_cam(self):
        """시작 자세에서 손목 카메라 화면 위 = 로봇 앞(W) 이 되게 카메라를 보는 축으로 돌린다"""
        m, d = self.m, self.d
        c = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        if c < 0:
            return
        Rc = d.cam_xmat[c].reshape(3, 3)
        z = Rc[:, 2]                                       # 보는 방향의 반대
        up = np.array([1.0, 0, 0]) - z * z[0]
        if np.linalg.norm(up) < 1e-3:
            return
        y = up / np.linalg.norm(up); x = np.cross(y, z)
        Rb = d.xmat[m.cam_bodyid[c]].reshape(3, 3)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, (Rb.T @ np.stack([x, y, z], 1)).ravel())
        m.cam_quat[c] = q
        mujoco.mj_forward(m, d)

    def _apply_ctrl(self):
        self.d.ctrl[self.act] = self.q_des
        if self.grip_act is not None:
            self.d.ctrl[self.grip_act] = self.grip_close_val if self.grip_closed else self.grip_open_val

    def toggle_grip(self):
        self.grip_closed = not self.grip_closed

    def step(self, keys: set[str]):
        v = np.zeros(3)
        v[0] = ("w" in keys) - ("s" in keys)
        v[1] = ("a" in keys) - ("d" in keys)
        v[2] = ("shiftright" in keys) - ("shiftleft" in keys)
        self.wyaw += (("q" in keys) - ("e" in keys)) * YAW_SPEED * CTRL_DT
        dv = v * SPEED - self.v
        self.v = self.v + np.clip(dv, -ACCEL * CTRL_DT, ACCEL * CTRL_DT)
        p = self.p_des + self.v * CTRL_DT
        p[2] = max(p[2], 0.004)                            # 손끝이 바닥 위 4 mm 까지
        if np.linalg.norm(p - self.tcp_pos()) < 0.08:       # 목표가 실제 손끝에서 너무 멀어지지 않게
            self.p_des = p
        else:
            self.v[:] = 0
        q_now = self.d.qpos[self.qadr].copy()
        q = self._ik(q_now, self.p_des)                    # 지금 실제 자세에서 출발 (해가 다른 자세로 튀지 않게)
        self.q_des = q_now + np.clip(q - q_now, -0.08, 0.08)
        self._apply_ctrl()
        self.buf["state"].append(self.state()); self.buf["env"].append(self.env_state())
        self.buf["action"].append(np.concatenate([self.q_des, [1.0 if self.grip_closed else 0.0]]))
        if self.record_images:
            for c, im in self.images().items():
                self.buf[f"img_{c}"].append(im)
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
        self.t += CTRL_DT

    def step_vel(self, a, grip: bool) -> bool:
        """강화학습(HIL-SERL) 한 틱 (50 ms): 손끝 속도 a[:3] ∈ [−1, 1] × SPEED + 손. 키보드 조종과 같은 가속 제한·IK.
        → 트윈 설비에 닿았나"""
        self.grip_closed = bool(grip)
        dv = np.clip(np.asarray(a[:3], float), -1, 1) * SPEED - self.v
        self.v = self.v + np.clip(dv, -ACCEL * CTRL_DT, ACCEL * CTRL_DT)
        p = self.p_des + self.v * CTRL_DT
        p[2] = max(p[2], 0.004)
        if np.linalg.norm(p - self.tcp_pos()) < 0.08:
            self.p_des = p
        else:
            self.v[:] = 0
        q_now = self.d.qpos[self.qadr].copy()
        q = self._ik(q_now, self.p_des)
        self.q_des = q_now + np.clip(q - q_now, -0.08, 0.08)
        self._apply_ctrl()
        hit = False
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
            hit = hit or self.twin_hit()
        self.t += CTRL_DT
        return hit

    def move_object(self, mode: str, dx: float = 0.0, dy: float = 0.0, tries: int = 25) -> tuple[bool, str]:
        """녹화 전에 물체 시작 자리 바꾸기. mode: home (배치 그대로) · nudge (dx, dy m 만큼) · rand (배치 자리 ±15 cm 안 무작위).
        같은 높이(배치한 면)에 두고, 놓을 곳과 10 cm 이상 떨어지고, 팔이 닿는 거리(0.3 m ~ 배치 거리 또는 0.85 m)이고,
        놓았을 때 트윈 설비에 닿거나 미끄러지지 않는 자리만 받는다. → (됐나, 설명)"""
        if self.obj is None:
            return False, "옮길 물체가 없어요"
        base = np.array(self.info["object0"], float)
        cur = self.obj_home if self.obj_home is not None else base
        old = self.obj_home
        if mode == "home":
            self.obj_home = None; self.reset()
            return True, "물체를 배치한 자리로 되돌렸어요"
        cands = [cur + [dx, dy, 0]] if mode == "nudge" else [base + [*self.rng.uniform(-0.15, 0.15, 2), 0] for _ in range(tries)]
        why = "그 자리엔 놓을 수 없어요"
        r_max = max(0.85, float(np.hypot(base[0], base[1])) + 0.02)     # 배치한 자리까지는 닿는다고 봄
        for p in cands:
            r = float(np.hypot(p[0], p[1]))
            if not 0.3 <= r <= r_max:
                why = "팔이 닿지 않는 거리예요"; continue
            if "goal" in self.info and np.hypot(*(p[:2] - np.array(self.info["goal"])[:2])) < 0.10:
                why = "놓을 곳과 너무 가까워요"; continue
            self.obj_home = p; self.reset()
            moved = np.linalg.norm(self.obj_pos() - p)
            if moved < 0.01 and not self._obj_touches_twin():
                off = (p - base) * 100
                return True, f"물체 자리: 배치에서 앞뒤 {off[0]:+.0f} cm · 좌우 {off[1]:+.0f} cm"
            why = "트윈 설비와 겹치거나 받칠 면이 없어요"
        self.obj_home = old; self.reset()
        return False, why

    def _obj_touches_twin(self) -> bool:
        if self.twin_body < 0:
            return False
        gb = self.m.geom_bodyid
        for i in range(self.d.ncon):
            b = {gb[self.d.contact[i].geom1], gb[self.d.contact[i].geom2]}
            if b == {self.obj, self.twin_body}:
                return True
        return False

    def obj_offset(self):
        if self.obj_home is None:
            return None
        return [round(float(v) * 100) for v in (self.obj_home - np.array(self.info["object0"]))[:2]]

    def obj_pos(self):
        return self.d.qpos[self.objq:self.objq + 3].copy()

    def step_action(self, a):
        """학습된 정책의 행동 (팔 관절 목표 6 + 손 0/1) 으로 한 번 (50 ms)"""
        a = np.asarray(a, float)
        q_now = self.d.qpos[self.qadr].copy()
        self.q_des = q_now + np.clip(a[:6] - q_now, -0.08, 0.08)       # 녹화와 같은 한 번 최대 변화
        self.grip_closed = bool(a[6] > 0.5)
        self._apply_ctrl()
        hit = False
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
            hit = hit or self.twin_hit()
        self.t += CTRL_DT
        return hit

    def twin_hit(self) -> bool:
        """팔·손이 트윈 설비에 닿았나"""
        if self.twin_body < 0:
            return False
        d, gb = self.d, self.m.geom_bodyid
        for i in range(d.ncon):
            b1, b2 = gb[d.contact[i].geom1], gb[d.contact[i].geom2]
            if (b1 == self.twin_body and b2 in self.robot_bodies) or (b2 == self.twin_body and b1 in self.robot_bodies):
                return True
        return False

    def replay_hits(self, states) -> int:
        """녹화한 관절값을 그대로 놓아 보며 (물리 없이) 트윈에 닿은 순간 수"""
        n, prev = 0, False
        for st in states:
            self.d.qpos[self.qadr] = st[:6]
            mujoco.mj_forward(self.m, self.d)
            h = self.twin_hit()
            n += h and not prev; prev = h
        return n

    record_images = True

    def images(self) -> dict:
        """카메라마다 지금 영상 (H×W×3 uint8)"""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.m, CAM_H, CAM_W)
        out = {}
        for c in self.cams:
            self.renderer.update_scene(self.d, camera=c)
            out[c] = self.renderer.render().copy()
        return out

    def cam_keys(self, cam: str = "wrist") -> dict:
        """카메라 화면의 위·아래·왼쪽·오른쪽으로 손을 움직이려면 누를 키 (손목이 돌면 바뀜)"""
        c = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        if c < 0:
            return {}
        R = self.d.cam_xmat[c].reshape(3, 3)          # 열 0 = 화면 오른쪽, 열 1 = 화면 위
        keys = [("W", [1, 0, 0]), ("S", [-1, 0, 0]), ("A", [0, 1, 0]), ("D", [0, -1, 0])]   # 높이는 옆 카메라로 → 가로 키만
        out = {}
        for name, v in (("up", R[:, 1]), ("down", -R[:, 1]), ("right", R[:, 0]), ("left", -R[:, 0])):
            v = np.array([v[0], v[1], 0.0]); v /= np.linalg.norm(v) or 1.0
            dots = sorted(((float(np.dot(v, k)), n) for n, k in keys), reverse=True)
            pick = [n for d, n in dots[:2] if d > 0.38]   # 비스듬하면 두 키 (예: W+A)
            out[name] = "+".join(pick) or dots[0][1]
        return out

    def jpegs(self, quality: int = 72) -> dict:
        """화면 표시용 (크게): 카메라마다 JPEG data URL"""
        import base64, io
        from PIL import Image
        if self.view_renderer is None:
            self.view_renderer = mujoco.Renderer(self.m, VIEW_H, VIEW_W)
        out = {}
        for c in self.view_cams:
            self.view_renderer.update_scene(self.d, camera=c)
            b = io.BytesIO(); Image.fromarray(self.view_renderer.render()).save(b, "JPEG", quality=quality)
            out[c] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
        return out

    def state(self):
        g = 1.0 if self.grip_closed else 0.0
        return np.concatenate([self.d.qpos[self.qadr], [g]]).astype(np.float32)

    def env_state(self):
        o = self.d.qpos[self.objq:self.objq + 7] if self.objq is not None else np.zeros(7)
        goal = np.array(self.info.get("goal") or self.info.get("target") or [0, 0, 0])
        return np.concatenate([self.tcp_pos(), o, goal]).astype(np.float32)

    def outcome(self) -> tuple[str | None, str]:
        """→ ('success' | 'fail' | None, 설명)"""
        task, info = self.info["task"], self.info
        if self.obj is not None:
            op = self.d.qpos[self.objq:self.objq + 3]
            a = info["obj_size"]
            if op[2] < -0.5:
                return "fail", "물체가 떨어졌어요"
            if "goal" in info:
                g = np.array(info["goal"])
                dxy = np.hypot(*(op[:2] - g[:2])); dz = abs(op[2] - a / 2 - g[2])
                still = np.linalg.norm(self.d.qvel[self.m.jnt_dofadr[self.m.joint("object").id]:][:3]) < 0.05
                if dxy < 0.06 and dz < 0.03 and still and (task == "push" or not self.grip_closed):
                    return "success", "놓을 곳에 들어갔어요"
                if op[2] - a / 2 < info["object0"][2] - a / 2 - 0.3 and dz > 0.05:
                    return "fail", "물체를 떨어뜨렸어요"
        elif "target" in info:
            if np.linalg.norm(self.tcp_pos() - np.array(info["target"])) < 0.015:
                return "success", "목표 점에 닿았어요"
        if self.t >= EPISODE_S:
            return "fail", f"{int(EPISODE_S)}초가 지났어요"
        return None, ""

    def frame(self):
        d = self.d
        return [round(float(v), 4) for b in self.rec_bodies for v in (*d.xpos[b], *d.xquat[b])]

    def body_names(self):
        return [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.rec_bodies]

    def export_glb(self, path: Path):
        """body 마다 노드 하나 (body 좌표). 브라우저가 frame() 대로 옮긴다"""
        import trimesh
        from trimesh.transformations import quaternion_matrix
        m = self.m
        sc = trimesh.Scene()
        for b in self.rec_bodies:
            parts = []
            for g in range(m.ngeom):
                if m.geom_bodyid[g] != b or m.geom_group[g] > 2:
                    continue
                t, sz = m.geom_type[g], m.geom_size[g]
                if t == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
                    mesh = trimesh.Trimesh(m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy(), process=False)
                    if len(mesh.faces) > 20_000:
                        mesh.merge_vertices()
                        s2 = mesh.simplify_quadric_decimation(face_count=20_000)
                        if s2.area > mesh.area * 0.97:
                            mesh = s2
                elif t == mujoco.mjtGeom.mjGEOM_BOX:
                    mesh = trimesh.creation.box(extents=2 * sz)
                elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    mesh = trimesh.creation.cylinder(radius=sz[0], height=2 * sz[1], sections=24)
                elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    mesh = trimesh.creation.capsule(radius=sz[0], height=2 * sz[1], count=[12, 12])
                elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                    mesh = trimesh.creation.icosphere(subdivisions=2, radius=sz[0])
                else:
                    continue
                T = quaternion_matrix(m.geom_quat[g]); T[:3, 3] = m.geom_pos[g]
                mesh.apply_transform(T)
                rgba = m.geom_rgba[g] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]]
                mesh.visual.vertex_colors = np.tile((np.clip(rgba, 0, 1) * 255).astype(np.uint8), (len(mesh.vertices), 1))
                parts.append(mesh)
            if parts:
                name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
                sc.add_geometry(trimesh.util.concatenate(parts), node_name=name, geom_name=name)
        sc.export(str(path))

    def save_episode(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        n = len(list(folder.glob("ep_*.npz")))
        f = folder / f"ep_{n:03d}.npz"
        np.savez_compressed(f, **{k: np.array(v, np.uint8 if k.startswith("img_") else np.float32) for k, v in self.buf.items()})
        return f
