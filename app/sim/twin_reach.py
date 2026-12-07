"""트윈 위 Step 1 검증: 트윈 설비 면에 시험 패널을 붙이고, 그 앞에 R100+M1013 을 세워 정책을 N 회 돌린다.

좌표
- 트윈(시뮬 좌표, Z-up): workspace/twin_geom 기준
- 로봇 좌표: Step 1 환경의 월드 = R100 base_link (바닥), +x = 패널 쪽. 패널 표면 x = 0.766
- 로봇 자리 (bx, by, yaw): 로봇 좌표 → 트윈 좌표 = Rz(yaw) · p + (bx, by, 0)

시나리오
- base  : 트윈 배치 그대로
- noise : 목표 위치를 카메라로 추정했다고 보고 관측의 목표에 σ 3 mm 잡음 (근거 4-3: 스테레오 잡음 σ 1.6 mm)
- servo : 다른 엔진·실기 설정처럼 무거운 관절 감쇠 (모든 관절 kv = 2000, 근거 4-4 Isaac 1/3 사건)
"""
from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import mujoco
import numpy as np

from .mm_step1.reach_wall import CONTROL_DT, EPISODE_STEPS, R100ReachWallEnv, SCENE_PATH
from .policy_numpy import Step1Actor

PANEL_X = 0.766          # 로봇 받침 중심 → 패널 표면 (Step 1 학습 조건)
TARGET_Z = (0.35, 0.85)  # 학습한 목표 높이 (바닥 기준)
FOOTPRINT = (-0.45, 0.47, -0.32, 0.32)   # R100 받침 바닥 면 (로봇 좌표 x0, x1, y0, y1), 자리 비어 있나 확인용
REACH_RADIUS = 1.6       # 이 반경 안 트윈 부품을 충돌체로 넣는다
SCENARIOS = {
    "base": "기본 (트윈 배치 그대로)",
    "noise": "목표 추정 잡음 σ 3 mm",
    "servo": "서보 차이 (관절 감쇠 2000)",
}
SKIP_BODIES = {"world", "twin", "pre_target", "status_lamp"}


def rz(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def slot_from_click(point, normal, floor_z: float = 0.0) -> dict:
    """설비 면을 클릭한 점·법선(트윈 시뮬 좌표) → 로봇 자리. 패널 표면이 그 면, 로봇은 면 앞 0.766 m.
    floor_z: 그 자리 바닥 윗면 높이 (트윈 바닥이 z 0 이 아닐 때. 로봇은 이 바닥 위에 선다)"""
    p, n = np.asarray(point, float), np.asarray(normal, float)
    nh = np.array([n[0], n[1], 0.0])
    if np.linalg.norm(nh) < 0.5:        # 거의 수평인 면 (윗면·바닥) 이면 안 됨
        return {"ok": False, "reason": "세로로 선 면(벽·설비 옆면)을 클릭하세요. 윗면·바닥은 안 됩니다"}
    nh /= np.linalg.norm(nh)
    xr = -nh                            # 로봇 +x = 면 쪽
    yaw = float(np.arctan2(xr[1], xr[0]))
    base = p - PANEL_X * xr
    base[2] = floor_z
    return {"ok": True, "base": base[:2].round(4).tolist(), "yaw": round(yaw, 5), "yaw_deg": float(round(np.degrees(yaw), 1)),
            "floor_z": round(float(floor_z), 4),
            "panel_center": (base + rz(yaw) @ np.array([PANEL_X, 0, 0.6])).round(4).tolist(),
            "click_height": round(float(p[2] - floor_z), 3)}


def to_robot(slot, pts):
    return (np.asarray(pts, float) - np.array([*slot["base"], slot.get("floor_z", 0.0)])) @ rz(slot["yaw"])   # = Rz(-yaw)·(p - b)


def _hull2d(p: np.ndarray) -> np.ndarray:
    """2D 볼록 껍질 (monotone chain), 반시계."""
    p = np.unique(np.round(p, 5), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]
    def half(q):
        h = []
        for a in q:
            while len(h) >= 2 and np.cross(h[-1] - h[-2], a - h[-2]) <= 0:
                h.pop()
            h.append(a)
        return h
    lo, up = half(p), half(p[::-1])
    return np.array(lo[:-1] + up[:-1])


def _overlap_rect(poly: np.ndarray, x0, x1, y0, y1) -> bool:
    """볼록 다각형과 축 정렬 사각형이 겹치나 (분리축 정리)."""
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    axes = [np.array([1.0, 0]), np.array([0, 1.0])]
    if len(poly) >= 3:
        e = np.roll(poly, -1, 0) - poly
        axes += [np.array([-d[1], d[0]]) for d in e if np.hypot(*d) > 1e-9]
    elif len(poly) == 2:
        d = poly[1] - poly[0]; axes.append(np.array([-d[1], d[0]]))
    for a in axes:
        pa, ra = poly @ a, rect @ a
        if pa.max() < ra.min() or ra.max() < pa.min():
            return False
    return True


def check_slot(slot, nodes, footprint=None) -> dict:
    """로봇 받침 자리에 설비가 있나: 부품 껍질 조각을 로봇 좌표로 옮겨, 높이 1 m 아래 부분의 바닥 그림자(2D 볼록 껍질)가
    받침 사각형과 겹치는지 (분리축 정리 — 꼭짓점이 밖에 있어도 면이 겹치면 잡는다)."""
    x0, x1, y0, y1 = footprint or FOOTPRINT
    hits = []
    # 1) 속 빈 설비(벽판만 있는 기계 외함) 안에 서는 경우: 로봇 중심이 설비 바닥 범위 안이고, 둘레 3방향 이상에 그 설비 조각이 있음.
    #    방·로봇 셀처럼 큰 것(바닥 6 m² 이상)은 안에 서도 된다.
    groups: dict[str, list] = {}
    for n in nodes:
        groups.setdefault(n.get("zone", n["name"]), []).extend(n["hulls"])
    for zname, hs in groups.items():
        pts = [to_robot(slot, h) for h in hs]
        pts = [c for c in pts if c[:, 2].min() < 1.5 and c[:, 2].max() > 0.3]
        if not pts:
            continue
        allp = np.vstack(pts)
        lo, hi = allp[:, :2].min(0), allp[:, :2].max(0)
        if not (lo[0] < 0 < hi[0] and lo[1] < 0 < hi[1]) or (hi - lo).prod() >= 6.0:
            continue
        dirs = {int(np.floor((np.arctan2(*c[:, :2].mean(0)[::-1]) + np.pi / 4) / (np.pi / 2))) % 4 for c in pts}
        if len(dirs) >= 3:
            lab = next((n.get("label") or n["name"] for n in nodes if n.get("zone", n["name"]) == zname), zname)
            hits.append(f"{lab} (안쪽)")
    # 2) 받침 사각형과 겹치는 조각
    for n in nodes:
        if any(h.startswith(n.get("label") or n["name"]) for h in hits):
            continue
        for h in n["hulls"]:
            c = to_robot(slot, h)
            if c[:, 2].min() > 1.0 or c[:, 2].max() < 0.02:
                continue
            if _overlap_rect(_hull2d(c[:, :2]), x0, x1, y0, y1):
                hits.append(n.get("label") or n["name"])
                break
    return {"free": not hits, "blocking": hits[:8], "n_blocking": len(hits)}


def _thicken(v: np.ndarray, t: float = 0.004) -> np.ndarray:
    """납작한 꼭짓점 묶음(판)은 MuJoCo 가 볼록 껍질을 못 만든다 → 가장 얇은 방향으로 ±t 두께를 준다."""
    c = v - v.mean(0)
    _, s, vt = np.linalg.svd(c, full_matrices=False)
    if len(s) < 3 or s[-1] / max(s[0], 1e-9) < 1e-3 or np.ptp(c @ vt[-1]) < 2 * t:
        n = vt[-1]
        v = np.vstack([v + t * n, v - t * n])
    if np.linalg.matrix_rank(v - v.mean(0), tol=1e-5) < 3:      # 선처럼 가는 것
        v = np.vstack([v + d for d in np.eye(3) * t] + [v - d for d in np.eye(3) * t])
    return v


def build_scene(slot, nodes, exclude=(), out_dir: Path | None = None) -> Path:
    """Step 1 장면 + 트윈 부품 볼록 껍질 (로봇 좌표로) → 새 장면 XML 경로."""
    src = Path(SCENE_PATH)
    xml = src.read_text()
    xml = xml.replace('file="../r100_m1013.xml"', f'file="{(src.parent.parent / "r100_m1013.xml").resolve()}"')
    meshes, geoms, names = [], [], []
    k = 0
    for n in nodes:
        if n["name"] in exclude:
            continue
        for h in n["hulls"]:
            v = to_robot(slot, h)
            if v[:, 0].min() > PANEL_X - 0.03:          # 패널 뒤(설비 면 자체)는 패널이 대신함
                continue
            if np.linalg.norm(v[:, :2], axis=1).min() > REACH_RADIUS or v[:, 2].min() > 2.4:
                continue
            v = _thicken(v)
            vs = " ".join(f"{a:.4f}" for a in v.ravel())
            meshes.append(f'<mesh name="twin{k}" vertex="{vs}"/>')
            geoms.append(f'<geom name="twin{k}" type="mesh" mesh="twin{k}" rgba="0.6 0.62 0.68 1" group="1"/>')
            names.append(n["name"])
            k += 1
    xml = xml.replace("</asset>", "\n".join(meshes) + "\n</asset>", 1)
    xml = xml.replace("</worldbody>", '<body name="twin">\n' + "\n".join(geoms) + "\n</body>\n</worldbody>", 1)
    out_dir = out_dir or Path("/tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "scene_twin.xml"
    p.write_text(xml)
    (out_dir / "scene_twin_names.json").write_text(json.dumps(names))
    return p


class TwinReach:
    def __init__(self, scene_xml: Path, policy: Step1Actor | None = None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.env = R100ReachWallEnv(scene_path=scene_xml)
        m = self.env.model
        self.pol = policy or Step1Actor()
        twin_body = m.body("twin").id
        self.twin_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == twin_body}
        names = json.loads((Path(scene_xml).parent / "scene_twin_names.json").read_text())
        self.twin_name = {g: names[k] for k, g in enumerate(sorted(self.twin_geoms))}
        self.kv0 = m.actuator_biasprm[:, 2].copy()
        # 3D 재생용으로 기록할 body (보이는 geom 이 있는 것)
        self.rec_bodies = [b for b in range(1, m.nbody)
                           if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) not in SKIP_BODIES
                           and any(m.geom_bodyid[g] == b and m.geom_group[g] <= 2 for g in range(m.ngeom))]

    def export_glb(self, path: Path):
        """3D 재생용: 기록하는 body 마다 노드 하나 (이름 = body 이름, 모양은 body 좌표). 브라우저가 프레임대로 옮긴다."""
        import trimesh
        from trimesh.transformations import quaternion_matrix
        m = self.env.model
        self.env.reset(seed=0)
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

    def twin_contact(self):
        d = self.env.data
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1 in self.twin_geoms, c.geom2 in self.twin_geoms
            if a != b:
                return self.twin_name[c.geom1 if a else c.geom2]
        return None

    def frame(self):
        d = self.env.data
        return [v for b in self.rec_bodies for v in (*d.xpos[b].round(4).tolist(), *d.xquat[b].round(4).tolist())]

    def episode(self, scenario: str, seed: int, record=True) -> dict:
        env, m = self.env, self.env.model
        m.actuator_biasprm[:, 2] = -2000.0 if scenario == "servo" else self.kv0
        rng = np.random.default_rng(seed + 7919)
        noise = rng.normal(0, 0.003, 3) if scenario == "noise" else np.zeros(3)
        obs, info = env.reset(seed=seed)
        frames = [self.frame()] if record else []
        tip = [env.tip.round(4).tolist()]
        reason, hit = None, None
        for k in range(EPISODE_STEPS):
            o = obs["agent_pos"].astype(float).copy()
            o[15:18] += noise; o[18:21] += noise          # 정책이 보는 목표만 어긋남 (판정은 진짜 목표로)
            obs, r, term, trunc, info = env.step(self.pol(o))
            if record:
                frames.append(self.frame())
            tip.append(env.tip.round(4).tolist())
            hit = self.twin_contact()
            if hit:
                reason = "twin_collision"
                break
            if term or trunc:
                reason = None if info["is_success"] else info.get("fail_reason", "timeout")
                break
        ok = reason is None and bool(info["is_success"])
        return {"seed": seed, "scenario": scenario, "success": ok, "reason": reason, "hit": hit,
                "time": round((k + 1) * CONTROL_DT, 2), "error_mm": round(float(info["distance"]) * 1000, 2),
                "lateral_mm": round(float(info["error_yz"]) * 1000, 2), "goal": np.asarray(info["goal"]).round(4).tolist(),
                "frames": frames, "tip": tip}


def run_validation(scene_xml: Path, scenarios=("base", "noise", "servo"), n=50, out_dir: Path | None = None,
                   progress=lambda done, total: None, policy_path: Path | None = None) -> dict:
    """시나리오마다 n 회. 회차 기록은 out_dir/ep_<시나리오>_<번호>.json, 요약은 report.json.
    policy_path: 정책 actor .npz (없으면 기본 Step 1 정책)"""
    tr = TwinReach(scene_xml, Step1Actor(policy_path) if policy_path else None)
    total, done, t0 = n * len(scenarios), 0, time.time()
    rows = []
    for sc in scenarios:
        for i in range(n):
            ep = tr.episode(sc, seed=1000 + i)
            eid = f"{sc}_{i:03d}"
            if out_dir:
                (out_dir / f"ep_{eid}.json").write_text(json.dumps({"id": eid, **ep}))
            rows.append({k: v for k, v in ep.items() if k not in ("frames", "tip")} | {"id": eid})
            done += 1
            progress(done, total)
    summary = {}
    for sc in scenarios:
        r = [x for x in rows if x["scenario"] == sc]
        s = [x for x in r if x["success"]]
        reasons = {}
        for x in r:
            if not x["success"]:
                reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
        summary[sc] = {"label": SCENARIOS[sc], "n": len(r), "success": len(s), "rate": round(len(s) / len(r), 3),
                       "time_mean": round(float(np.mean([x["time"] for x in s])), 2) if s else None,
                       "lateral_mean_mm": round(float(np.mean([x["lateral_mm"] for x in s])), 2) if s else None,
                       "fail_reasons": reasons}
    m = tr.env.model
    report = {"summary": summary, "episodes": rows, "seconds": round(time.time() - t0, 1),
              "bodies": [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in tr.rec_bodies],
              "twin_parts": len(tr.twin_geoms), "control_dt": CONTROL_DT}
    if out_dir:
        tr.export_glb(out_dir / "robot.glb")
        (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False))
    return report
