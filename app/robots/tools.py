"""로봇팔 끝 손(엔드 이펙터). MuJoCo MjSpec 으로 팔 마지막 링크(플랜지, +z = 바깥)에 붙인다.

손마다 관절·구동기까지 넣어 실제 시뮬에서 쓴다:
- gripper2f : 2지 평행 그리퍼. 손가락 2개 미끄럼 관절(0 ~ 42.5 mm 씩, 합 85 mm), 같이 움직이게 묶음, 위치 구동기 1개 (0 = 닫힘, 0.0425 = 열림)
- suction   : 흡착 컵. MuJoCo adhesion 구동기 (켜면 컵에 닿은 물체를 끌어당김)
- screw     : 스크류 드라이버. 비트가 도는 경첩 관절 + 속도 구동기
- pointer   : 포인터 막대 15 cm (Step 1 정렬 정책이 학습한 툴)
모든 손 끝에 site "tcp" (툴 끝 기준점) 를 둔다.
"""
from __future__ import annotations

import mujoco

G = mujoco.mjtGeom
TOOLS = {
    "gripper2f": {"name": "2지 그리퍼", "desc": "평행 2지 · 벌림 0~85 mm · 집기", "tcp": 0.16,
                  "obj_sizes": [0.03, 0.05, 0.06], "obj_max": 0.065},   # 벌림 85 mm. 7 cm 는 15° 비뚤면 대각선 8.6 cm → 못 들어감
    "suction": {"name": "흡착 컵", "desc": "진공 흡착 · 평평한 윗면 · 집기", "tcp": 0.12,
                "obj_sizes": [0.05, 0.1, 0.2], "obj_max": 0.3},
    "screw": {"name": "스크류 드라이버", "desc": "회전 비트 · 나사 체결", "tcp": 0.19},
    "pointer": {"name": "포인터 막대", "desc": "15 cm 막대 · 닿기·누르기·밀기", "tcp": 0.15},
}
DARK, ALU, PAD, BLUE = [0.18, 0.19, 0.22, 1], [0.72, 0.74, 0.78, 1], [0.1, 0.1, 0.1, 1], [0.2, 0.4, 0.9, 1]


def _geom(b, t, size, pos=(0, 0, 0), rgba=DARK, mass=0.05, **kw):
    g = b.add_geom(type=t, size=list(size) + [0] * (3 - len(size)), pos=list(pos), rgba=rgba, mass=mass, **kw)
    g.group = 1
    g.contype, g.conaffinity = 2, 2          # 손 ↔ 팔은 안 부딪힘 (물체·트윈은 2 도 켜서 손과 부딪힘)
    return g


def attach(spec: mujoco.MjSpec, flange: str, tool: str) -> None:
    """spec 의 flange 이름 body 에 손을 붙인다 (원래 붙어 있던 'tool' body 는 지움)"""
    fl = spec.body(flange)
    old = spec.body("tool")
    if old is not None:
        spec.delete(old)
    pref = "ee_"
    b = fl.add_body(name=pref + tool, pos=[0, 0, 0])
    tcp = TOOLS[tool]["tcp"]
    if tool == "gripper2f":
        _geom(b, G.mjGEOM_CYLINDER, [0.04, 0.02], (0, 0, 0.02), ALU, 0.3)                 # 연결부
        _geom(b, G.mjGEOM_BOX, [0.065, 0.025, 0.025], (0, 0, 0.065), DARK, 0.5)             # 몸통
        for side, sgn in (("l", 1), ("r", -1)):
            f = b.add_body(name=f"{pref}finger_{side}", pos=[0, 0, 0.09])
            j = f.add_joint(name=f"{pref}finger_{side}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[sgn, 0, 0], range=[0, 0.0425])
            j.damping = [5, 0, 0]
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE    # 한계를 꼭 켬 (안 켜면 손가락 둘이 같이 옆으로 밀려 물체를 놓침)
            j.armature = 0.01
            j.solref_limit = [0.004, 1]; j.solimp_limit = [0.95, 0.99, 0.001, 0.5, 2]   # 한계를 단단하게
            _geom(f, G.mjGEOM_BOX, [0.006, 0.025, 0.035], (sgn * 0.013, 0, 0.035), ALU, 0.05,
                  friction=[2.5, 0.1, 0.005], condim=6)
            # 고무 패드: 손가락 끝까지 전체 길이 · 폭 5 cm · 큰 마찰 + 비틀림 마찰(condim 6, 물체가 돌아 빠지지 않게)
            _geom(f, G.mjGEOM_BOX, [0.004, 0.025, 0.034], (sgn * 0.005, 0, 0.036), PAD, 0.01,
                  friction=[2.5, 0.1, 0.005], condim=6)
        for g in spec.body(f"{pref}finger_l").geoms + spec.body(f"{pref}finger_r").geoms:
            # 단단한 접촉: 기본(말랑한 접촉)은 쥐는 힘이 커질수록 물체가 손가락 사이에서 천천히 미끄러져 빠짐 (초당 ~5 mm)
            g.solref = [0.004, 1]; g.solimp = [0.95, 0.99, 0.001, 0.5, 2]
        for side, nm in (("l", "grip"), ("r", "grip_r")):   # 손가락마다 같은 명령 (한쪽만 구동하고 묶으면 좌우가 어긋나 물체를 밀어냄)
            a = spec.add_actuator(name=f"{pref}{nm}", target=f"{pref}finger_{side}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=1500, kv=20)   # 제어 = 손가락 하나 벌림 (m): 0 닫힘 ~ 0.0425 열림. 쥐는 힘 최대 ~40 N
            a.ctrlrange = [0, 0.0425]; a.ctrllimited = True
            a.forcerange = [-40, 40]; a.forcelimited = True
    elif tool == "suction":
        _geom(b, G.mjGEOM_CYLINDER, [0.035, 0.02], (0, 0, 0.02), ALU, 0.2)
        _geom(b, G.mjGEOM_CYLINDER, [0.012, 0.035], (0, 0, 0.075), DARK, 0.05)
        cup = b.add_body(name=f"{pref}cup", pos=[0, 0, 0.11])
        _geom(cup, G.mjGEOM_CYLINDER, [0.025, 0.006], (0, 0, 0.004), [0.15, 0.55, 0.85, 1], 0.02)
        a = spec.add_actuator(name=f"{pref}suction", target=f"{pref}cup", trntype=mujoco.mjtTrn.mjTRN_BODY)
        a.set_to_adhesion(gain=1.0)
        a.ctrlrange = [0, 30]; a.ctrllimited = True
    elif tool == "screw":
        _geom(b, G.mjGEOM_CYLINDER, [0.035, 0.05], (0, 0, 0.05), [0.85, 0.55, 0.1, 1], 0.6)   # 모터 몸통
        bit = b.add_body(name=f"{pref}bit", pos=[0, 0, 0.1])
        j = bit.add_joint(name=f"{pref}bit", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
        j.damping = [0.01, 0, 0]
        _geom(bit, G.mjGEOM_CYLINDER, [0.012, 0.02], (0, 0, 0.02), ALU, 0.02)
        _geom(bit, G.mjGEOM_CYLINDER, [0.003, 0.035], (0, 0, 0.055), DARK, 0.005)
        a = spec.add_actuator(name=f"{pref}spin", target=f"{pref}bit", trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_velocity(kv=0.5)
    elif tool == "pointer":
        _geom(b, G.mjGEOM_CYLINDER, [0.005, 0.0725], (0, 0, 0.0725), BLUE, 0.05)
        _geom(b, G.mjGEOM_SPHERE, [0.005], (0, 0, 0.145), BLUE, 0.001)
    b.add_site(name="tcp", pos=[0, 0, tcp], size=[0.004, 0, 0])
