"""트윈 GLB → 시뮬용 충돌 형상 (부품 노드마다 볼록 껍질), 좌표는 시뮬 좌표(Z-up).

좌표: glTF (x, y, z) = 시뮬 (x, z, -y)  →  시뮬 = (gx, -gz, gy)
캐시: data/workspaces/<ws>/cache/<구역>.json  (노드마다 이름, AABB, 볼록 껍질 목록 — 큰 부품은 여러 조각, 조각당 꼭짓점 ≤ 48개)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh

from .glb_read import read_meshes
from .workspace import DATA, load_meta

MAX_HULL_PTS = 48


def gltf_to_sim(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def sim_to_gltf(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)


def _thin(pts: np.ndarray, k: int) -> np.ndarray:
    """꼭짓점을 k 개로 줄인다 (가장 먼 점 고르기). 볼록 껍질 모양이 거의 유지된다."""
    if len(pts) <= k:
        return pts
    idx = [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    d = np.linalg.norm(pts - pts[idx[0]], axis=1)
    for _ in range(k - 1):
        i = int(np.argmax(d))
        idx.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[idx]


BIG = 0.6      # 이보다 큰 부품은 나눠서 껍질 (속 빈 프레임·L자 벽이 덩어리로 막히지 않게)
CELL = 0.4     # 나눌 때 칸 크기 (m)
MAX_PIECES = 60


def _hull(v: np.ndarray) -> np.ndarray:
    try:
        h = trimesh.convex.convex_hull(v).vertices
    except Exception:
        lo, hi = v.min(0), v.max(0)
        h = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return _thin(np.asarray(h), MAX_HULL_PTS)


def _pieces(mesh: trimesh.Trimesh) -> list[np.ndarray]:
    """큰 부품 → 꼭짓점 묶음 여러 개: 연결된 조각으로 나누고, 조각이 크면 삼각형 중심 기준 CELL 칸으로."""
    try:
        comps = mesh.split(only_watertight=False)
    except Exception:
        comps = [mesh]
    out = []
    for c in comps:
        if len(c.vertices) < 4:
            continue
        if (c.bounds[1] - c.bounds[0]).max() <= BIG:
            out.append(np.asarray(c.vertices))
            continue
        key = np.floor(c.triangles_center / CELL).astype(int)
        for k in np.unique(key, axis=0):
            tri = c.triangles[(key == k).all(1)].reshape(-1, 3)
            if len(tri) >= 4:
                out.append(tri)
    if len(out) > MAX_PIECES:   # 너무 많으면 큰 것부터
        out.sort(key=lambda p: -np.ptp(p, 0).prod())
        out = out[:MAX_PIECES]
    return out or [np.asarray(mesh.vertices)]


GIANT = 200.0   # 이보다 큰 배치(사이트 전체를 덮는 묶음: 지면·가로등·펜스 …)는 충돌에서 뺀다


def zone_transform(zone: dict) -> np.ndarray:
    """구역/배치의 glTF 4×4 변환: position_gltf 로 옮기고, 새 규격이면 yaw(시뮬 Z = glTF Y) 로 돌린다."""
    M = np.eye(4)
    a = np.radians(float(zone.get("yaw_deg") or 0))
    M[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    M[:3, 3] = zone.get("position_gltf") or [0, 0, 0]
    return M


def _read_obj(path: Path) -> np.ndarray:
    return np.array([[float(x) for x in l.split()[1:4]] for l in path.read_text().splitlines() if l.startswith("v ")])


def _manifest_collision(ws_id: str, zone: dict) -> list[dict]:
    """manifest collision (asset 기준 Z-up: box = 중심 pos + 전체 크기 size, mesh = 볼록 OBJ) → 배치 위치·yaw 로 옮긴 조각들.
    배치 하나 = 노드 하나."""
    base = DATA / ws_id / "raw" / (zone["base"] if zone.get("base") else Path(zone["file"]).parent.parent)   # Export 폴더 (0.2: visual/<x>.glb 의 두 단계 위)
    a = np.radians(float(zone.get("yaw_deg") or 0))
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    t = np.asarray(zone.get("pos") or [0, 0, 0], float)
    hulls = []
    for c in zone["collision"]:
        if c.get("type") == "box":
            h = np.asarray(c["size"], float) / 2
            v = np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])]) + c.get("pos", [0, 0, 0])
        elif c.get("type") == "mesh" and (base / c["file"]).exists():
            v = _read_obj(base / c["file"])
        else:
            continue
        hulls.append(v @ R.T + t)
    hulls = [h for h in hulls if len(h) >= 4]
    if not hulls:
        return []
    allv = np.vstack(hulls)
    lo, hi = allv.min(0), allv.max(0)
    if hi[2] < 0.05 + t[2] or max(hi[0] - lo[0], hi[1] - lo[1]) > GIANT:   # 바닥판·사이트 덮는 묶음
        return []
    out = {"name": zone["name"], "zone": zone["name"], "label": zone.get("label", ""), "min": lo.round(4).tolist(),
           "max": hi.round(4).tolist(), "hulls": [_hull(h).round(4).tolist() for h in hulls]}
    if zone.get("vis"):     # 0.3: 카메라에 보일 진짜 모습 (raw 기준 OBJ 경로를 절대 경로로) + 배치 위치·yaw
        root = DATA / ws_id / "raw"
        out["vis"] = {"pos": t.tolist(), "yaw": float(a),
                      "parts": [{**v, "obj": str(root / v["obj"]), "tex": str(root / v["tex"]) if v.get("tex") else None} for v in zone["vis"]]}
    return [out]


def zone_nodes(ws_id: str, zone: dict) -> list[dict]:
    """구역(이전 Export) 또는 배치(새 규격) 하나의 부품 노드 → [{name, zone, min, max, hulls}] (시뮬 좌표). 처음 한 번 계산하고 캐시.
    GLB 는 app/twin/glb_read.py 로 읽는다 (meshopt 압축·복사본 instancing 도 정확히)."""
    cache = DATA / ws_id / "cache" / f"{zone['name']}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    if zone.get("collision"):   # 새 규격: Export 가 만든 충돌 형상(상자·볼록 OBJ)을 그대로 쓴다
        out = _manifest_collision(ws_id, zone)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
        return out
    out = []
    lo_z, hi_z = zone.get("bbox_min"), zone.get("bbox_max")
    giant = lo_z is not None and max(abs(hi_z[0] - lo_z[0]), abs(hi_z[2] - lo_z[2])) > GIANT
    if not giant:
        M = zone_transform(zone)
        merged: dict[str, list] = {}
        for name, v, f in read_meshes(DATA / ws_id / "raw" / zone["file"]):
            if "BBoxAnchor" in name or len(v) < 4:
                continue
            merged.setdefault(name, []).append((v, f))
        for name, parts in merged.items():
            off, V, F = 0, [], []
            for v, f in parts:
                V.append(v); F.append(f + off); off += len(v)
            v = gltf_to_sim(np.vstack(V) @ M[:3, :3].T + M[:3, 3]); f = np.vstack(F)
            lo, hi = v.min(0), v.max(0)
            if hi[2] < 0.05 + zone.get("floor_z", 0.0) or len(v) < 4:   # 바닥 슬래브·마감면·표시선
                continue
            hulls = _pieces(trimesh.Trimesh(v, f)) if (hi - lo).max() > BIG else [v]
            out.append({"name": name, "zone": zone["name"], "label": zone.get("label", ""), "min": lo.round(4).tolist(), "max": hi.round(4).tolist(),
                        "hulls": [_hull(h).round(4).tolist() for h in hulls]})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def nodes_near(ws_id: str, center_sim, radius: float, zmax: float = 2.6) -> list[dict]:
    """시뮬 좌표 center 둘레 radius(m) 안에 걸치는 부품 노드."""
    meta = load_meta(ws_id)
    c = np.asarray(center_sim, float)
    out = []
    for z in meta["zones"]:
        if z.get("bbox_min") is not None:   # 구역 bbox 로 먼저 거른다 (빠름)
            a, b = gltf_to_sim(z["bbox_min"]), gltf_to_sim(z["bbox_max"])
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            if np.any(c[:2] + radius < lo[:2]) or np.any(c[:2] - radius > hi[:2]):
                continue
        for n in zone_nodes(ws_id, z):
            lo, hi = np.array(n["min"]), np.array(n["max"])
            if lo[2] > zmax:
                continue
            q = np.clip(c[:2], lo[:2], hi[:2])   # 수평 거리
            if np.linalg.norm(q - c[:2]) <= radius:
                out.append(n)
    return out


def floor_at(ws_id: str, xy, radius: float = 5.0) -> float:
    """그 자리 바닥 윗면 높이. 새 규격은 배치 높이(pos z)가 바닥에 놓인 높이라서, 근처 배치 높이의 중앙값.
    이전 Export(구역 GLB)는 바닥 = 0."""
    meta = load_meta(ws_id)
    c = np.asarray(xy[:2], float)
    zs = []
    for z in meta["zones"]:
        if z.get("pos") is None or z.get("bbox_min") is None:
            continue
        a, b = gltf_to_sim(z["bbox_min"]), gltf_to_sim(z["bbox_max"])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        if max(hi[0] - lo[0], hi[1] - lo[1]) > GIANT:
            continue
        if np.linalg.norm(np.clip(c, lo[:2], hi[:2]) - c) <= radius:
            zs.append(z["pos"][2])
    return float(np.median(zs)) if zs else 0.0
