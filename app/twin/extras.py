"""트윈에 플랫폼이 더 넣는 설비 (Export 에 없는 것). 지금은 메인 라인 롤러 컨베이어.

.zip 내용(raw/)과 섞지 않고 data/workspaces/<ws>/extras/ 에 둔다:
  extras.json  = 배치 목록 (meta.json 의 zones 와 같은 모양, group "추가 설비") → workspace.load_meta 가 합친다
  *.glb        = 모양 (glTF Y-up, 배치 원점 기준)
충돌은 배치마다 manifest 와 같은 형식의 상자(collision) → twin_geom 이 그대로 쓴다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

H = 0.85          # 롤러 윗면 높이 (바닥 기준)
W = 0.80          # 롤러 폭
GROUP = "추가 설비"


def _sim_to_gltf(m: trimesh.Trimesh) -> trimesh.Trimesh:
    T = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # (x, y, z) → (x, z, -y)
    m.apply_transform(T)
    return m


def _color(m, rgb):
    m.visual.vertex_colors = np.tile(np.array([*rgb, 255], np.uint8), (len(m.vertices), 1))
    return m


def _box(ext, pos, rgb):
    b = trimesh.creation.box(extents=ext); b.apply_translation(pos)
    return _color(b, rgb)


def conveyor_mesh(L: float, pallets: list[float] = ()) -> trimesh.Trimesh:
    """길이 L 롤러 컨베이어 (+x 방향, 가운데 원점, 바닥 z 0). pallets: 팔레트+엔진 블록을 놓을 x 위치"""
    FRAME, ROLL, LEG, PAL, ENG = (70, 80, 96), (185, 190, 198), (50, 56, 66), (150, 110, 60), (95, 100, 110)
    parts = []
    for s in (-1, 1):                                                     # 옆 프레임
        parts.append(_box([L, 0.06, 0.16], [0, s * (W / 2 + 0.03), H - 0.06], FRAME))
        parts.append(_box([L, 0.04, 0.04], [0, s * (W / 2 + 0.03), 0.18], FRAME))
    n = int(L / 0.15)
    for i in range(n):                                                    # 롤러
        c = trimesh.creation.cylinder(radius=0.03, height=W, sections=10)
        c.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        c.apply_translation([-L / 2 + (i + 0.5) * L / n, 0, H - 0.03])
        parts.append(_color(c, ROLL))
    k = max(2, int(L / 1.6) + 1)
    for i in range(k):                                                    # 다리
        x = -L / 2 + 0.05 + i * (L - 0.1) / (k - 1)
        for s in (-1, 1):
            parts.append(_box([0.06, 0.06, H - 0.14], [x, s * (W / 2 + 0.03), (H - 0.14) / 2], LEG))
    for x in pallets:                                                     # 팔레트 + 엔진 블록
        parts.append(_box([0.7, 0.6, 0.06], [x, 0, H + 0.03], PAL))
        parts.append(_box([0.55, 0.42, 0.38], [x, 0, H + 0.06 + 0.19], ENG))
        parts.append(_box([0.45, 0.3, 0.08], [x, 0, H + 0.06 + 0.42], ENG))
    return _sim_to_gltf(trimesh.util.concatenate(parts))


def add_conveyor(data: Path, ws: str, name: str, label: str, a, b, floor_z: float, pallets_frac=()) -> dict:
    """시뮬 좌표 a → b (xy) 직선 컨베이어 하나를 extras 에 넣는다"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a)); mid = (a + b) / 2
    yaw = float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
    pal = [(f - 0.5) * L for f in pallets_frac]
    d = data / ws / "extras"; d.mkdir(parents=True, exist_ok=True)
    mesh = conveyor_mesh(L, pal)
    mesh.export(str(d / f"{name}.glb"))
    coll = [{"type": "box", "pos": [0, 0, H / 2], "size": [L, W + 0.12, H]}]
    coll += [{"type": "box", "pos": [x, 0, H + 0.25], "size": [0.6, 0.45, 0.5]} for x in pal]
    lo, hi = mesh.bounds
    # 배치 bbox (glTF): 회전 반영해 꼭짓점으로
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    r = np.radians(yaw)
    R = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    pg = np.array([mid[0], floor_z, -mid[1]])
    cw = c @ R.T + pg
    return {"name": name, "label": label, "asset": "dtp-conveyor", "file": f"_extras/{name}.glb",
            "position_gltf": pg.round(4).tolist(), "pos": [round(mid[0], 4), round(mid[1], 4), floor_z], "yaw_deg": round(yaw, 3),
            "group": GROUP, "in_region": True, "size": [round(L, 3), W + 0.12, H], "collision": coll,
            "bbox_min": cw.min(0).round(4).tolist(), "bbox_max": cw.max(0).round(4).tolist(), "tris": int(len(mesh.faces)), "extra": True}


def save(data: Path, ws: str, zones: list[dict]):
    d = data / ws / "extras"; d.mkdir(parents=True, exist_ok=True)
    (d / "extras.json").write_text(json.dumps({"zones": zones}, ensure_ascii=False, indent=1))
    cache = data / ws / "cache"
    for z in zones:                                    # 충돌 캐시 새로
        (cache / f"{z['name']}.json").unlink(missing_ok=True)


def load(data: Path, ws: str) -> list[dict]:
    f = data / ws / "extras" / "extras.json"
    return json.loads(f.read_text())["zones"] if f.exists() else []
