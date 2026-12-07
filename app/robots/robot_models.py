"""로봇 모델 → MuJoCo 로 열기 → 미리보기 GLB (학습 화면 [2] 에서 로봇을 보여 줄 때).

MJCF 는 그대로, URDF 는 package:// 경로를 풀고 MuJoCo 가 못 읽는 .dae 보기 메시는 뺀다.
GLB 는 시작 자세(키프레임 0, 없으면 기본 자세)의 월드 좌표 그대로, Z-up → 브라우저가 Y-up 으로 돌린다.
"""
from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np

TB3 = Path("/opt/ros/humble/share/turtlebot3_description")
CACHE = Path(__file__).resolve().parents[2] / "data/cache/meshes"


def _mesh_paths(x: str, base: Path) -> list[str]:
    return [f if f.startswith("/") else str(base / f) for f in re.findall(r'filename="([^"]+\.(?:stl|STL|obj|dae))"', x)]


def _binary_stl(f: str) -> str:
    """ASCII STL 은 MuJoCo 가 못 읽음 → 바이너리로 바꿔 캐시에 두고 그 경로를 돌려준다"""
    p = Path(f)
    if p.suffix.lower() != ".stl" or not p.exists():
        return f
    raw = p.read_bytes()
    n = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else -1
    if len(raw) == 84 + 50 * n and n <= 200_000:      # MuJoCo STL 읽기는 면 20만 개까지
        return f
    import trimesh
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / (p.stem + ".obj")                    # ASCII 이거나 너무 큰 STL → OBJ
    if not out.exists():
        trimesh.load(str(p), force="mesh").export(str(out))
    return str(out)


def urdf_text(path: Path) -> str:
    x = path.read_text()
    x = re.sub(r"<xacro:include[^>]*/>", "", x)
    x = x.replace("package://turtlebot3_description/", str(TB3) + "/")
    x = re.sub(r"<visual>(?:(?!</visual>).)*?\.dae(?:(?!</visual>).)*?</visual>", "", x, flags=re.S)   # .dae 는 MuJoCo 가 못 읽음
    return x


def model_ok(robot: dict) -> bool:
    """모델 파일과 (URDF 면) 메시 파일이 모두 이 PC 에 있나"""
    p = robot.get("model")
    if not p or not Path(p).exists():
        return False
    if robot["format"] == "URDF":
        return all(Path(f).exists() for f in _mesh_paths(urdf_text(Path(p)), Path(p).parent))
    return True


def _urdf_model(path: Path) -> mujoco.MjModel:
    x = urdf_text(path)
    for f in set(re.findall(r'filename="([^"]+\.(?:stl|STL))"', x)):
        x = x.replace(f'filename="{f}"', f'filename="{_binary_stl(f if f.startswith("/") else str(path.parent / f))}"')
    x = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler strippath="false" discardvisual="false" balanceinertia="true"/></mujoco>', x, 1)
    return mujoco.MjModel.from_xml_string(x)


FLANGE = {"m1013": "link_6", "r100_m1013": "arm_link_6"}     # 손을 붙이는 팔 마지막 링크


def load(robot: dict, tool: str | None = None) -> tuple[mujoco.MjModel, set[int] | None]:
    """→ (모델, 보여 줄 body 들 (None = 전부)). tool: 팔 끝에 붙일 손 (app/robots/tools.py)"""
    p = Path(robot["model"])
    if robot["id"] in FLANGE and tool:
        from app.robots.tools import attach
        spec = mujoco.MjSpec.from_file(str(p.parent / "scene.xml" if robot["id"] == "m1013" else p))
        attach(spec, FLANGE[robot["id"]], tool)
        return spec.compile(), None
    if robot["id"] == "m1013":
        m = mujoco.MjModel.from_xml_path(str(p.parent / "scene.xml"))   # m1013.xml 은 meshdir 를 scene.xml 이 잡아 줌
        return m, None
    if robot["format"] == "URDF":
        return _urdf_model(p), None
    m = mujoco.MjModel.from_xml_path(str(p))
    if robot["id"] == "r100":                                          # R100+M1013 모델에서 받침만
        keep = {b for b in range(m.nbody) if not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).startswith(("arm_", "tool"))}
        return m, keep
    return m, None


def export_glb(robot: dict, out: Path, tool: str | None = None) -> dict:
    import trimesh
    m, keep = load(robot, tool)
    d = mujoco.MjData(m)
    if m.nkey:
        mujoco.mj_resetDataKeyframe(m, d, 0)
    for side in ("l", "r"):                              # 그리퍼는 벌린 모습으로
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"ee_finger_{side}")
        if j >= 0:
            d.qpos[m.jnt_qposadr[j]] = 0.03
    mujoco.mj_forward(m, d)
    # URDF: 보기용(충돌 안 함) geom 이 있으면 그것만 (충돌 형상과 겹쳐 그리지 않게)
    vis = [g for g in range(m.ngeom) if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0]
    geoms = vis if robot["format"] == "URDF" and vis else range(m.ngeom)
    parts = []
    for g in geoms:
        b = m.geom_bodyid[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or (keep is not None and b not in keep) or m.geom_group[g] > 2:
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
        if len(mesh.faces) > 20_000:                     # 미리보기용: 부품마다 면 2만 개까지 (브라우저 가볍게)
            mesh.merge_vertices()                         # STL 은 꼭짓점이 면마다 따로라 먼저 합쳐야 줄일 때 안 깨짐
            n = 20_000
            while n < len(mesh.faces) * 0.7:              # 줄였더니 면적이 3% 넘게 줄면 (형상이 깨짐) 덜 줄인다
                s = mesh.simplify_quadric_decimation(face_count=n)
                if s.area > mesh.area * 0.97:
                    mesh = s
                    break
                n *= 2
        T = np.eye(4); T[:3, :3] = d.geom_xmat[g].reshape(3, 3); T[:3, 3] = d.geom_xpos[g]
        mesh.apply_transform(T)
        rgba = m.geom_rgba[g] if m.geom_matid[g] < 0 else m.mat_rgba[m.geom_matid[g]]
        if rgba[3] < 0.05:
            continue
        mesh.visual.vertex_colors = np.tile((np.clip(rgba, 0, 1) * 255).astype(np.uint8), (len(mesh.vertices), 1))
        parts.append(mesh)
    allm = trimesh.util.concatenate(parts)
    lo, hi = allm.bounds
    allm.export(str(out))
    return {"size": (hi - lo).round(3).tolist(), "tris": int(len(allm.faces))}
