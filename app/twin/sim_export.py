"""Export 0.3 (원본 GLB 없음) 읽기 — 모델마다 meshes/<id>/vis_mNN.obj (재질 하나당 OBJ 하나) + textures/.

- asset_glb():  보기용 OBJ·재질(색·금속성·거칠기·투명도)·텍스처 → 웹 3D 용 GLB 한 개 (glTF Y-up, 모델 원점 그대로)
- asset_vis():  MuJoCo 카메라용 보기 목록 [{obj, rgba, tex}] (경로는 raw/ 기준)
OBJ 는 시뮬 좌표(Z-up, 모델 원점 = bbox 하단 중앙), UV 는 Export 가 이미 v → 1-v 로 뒤집어 둠 (MuJoCo 기준).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

Z2Y = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])    # 시뮬 (x, y, z) → glTF (x, z, -y)


def read_obj(path: Path):
    """→ (V n×3, N n×3 | None, UV n×2 | None, F m×3). v/vt/vn 묶음이 다르면 꼭짓점을 나눠 맞춘다."""
    v, vt, vn, faces = [], [], [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("vn "):
            vn.append(line.split()[1:4])
        elif line.startswith("f "):
            ids = [tuple(int(x) - 1 if x else -1 for x in (c.split("/") + ["", ""])[:3]) for c in line.split()[1:]]
            for k in range(1, len(ids) - 1):                     # 다각형 → 삼각형 부채꼴
                faces.append((ids[0], ids[k], ids[k + 1]))
    v, vt, vn = np.array(v, float), np.array(vt, float) if vt else None, np.array(vn, float) if vn else None
    key: dict[tuple, int] = {}
    F = np.array([[key.setdefault(c, len(key)) for c in f] for f in faces], dtype=np.int64).reshape(-1, 3)
    corners = np.array(list(key), dtype=np.int64).reshape(-1, 3)
    V = v[corners[:, 0]]
    UV = vt[corners[:, 1]] if vt is not None and (corners[:, 1] >= 0).all() else None
    N = vn[corners[:, 2]] if vn is not None and (corners[:, 2] >= 0).all() else None
    return V, N, UV, F


def _mat_by_part(asset: dict) -> dict[str, dict]:
    return {m["name"]: m for m in asset.get("materials") or []}


def _part_name(f: str) -> str:
    return Path(f).stem.replace("vis_", "")                     # vis_m03.obj → m03


def asset_glb(base: Path, asset: dict, out: Path) -> int:
    """base = Export 폴더(manifest.json 있는 곳). 만든 GLB 의 삼각형 수를 준다."""
    mats, sc, tris = _mat_by_part(asset), trimesh.Scene(), 0
    for f in (asset.get("meshes") or {}).get("visual") or []:
        if not (base / f).exists():
            continue
        V, N, UV, F = read_obj(base / f)
        if not len(F):
            continue
        m = mats.get(_part_name(f), {})
        col = list(m.get("color") or [0.7, 0.7, 0.7]) + [float(m.get("opacity", 1))]
        img = None
        tx = m.get("texture")
        if tx and UV is not None:
            p = base / (tx.get("file") or tx.get("png"))
            if p.exists():
                img = Image.open(p).convert("RGB")
        pbr = trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.clip(np.array(col) * 255, 0, 255).astype(np.uint8),
            metallicFactor=float(m.get("metallic", 0)), roughnessFactor=float(m.get("roughness", 0.8)),
            baseColorTexture=img, alphaMode="BLEND" if col[3] < 0.99 else "OPAQUE", doubleSided=True)
        uv = None if UV is None else np.column_stack([UV[:, 0], 1 - UV[:, 1]])     # glTF 는 위가 v 0
        mesh = trimesh.Trimesh(V, F, vertex_normals=N, process=False,
                               visual=trimesh.visual.TextureVisuals(uv=uv, material=pbr))
        mesh.apply_transform(Z2Y)
        sc.add_geometry(mesh, node_name=_part_name(f), geom_name=_part_name(f))
        tris += len(F)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(sc.export(file_type="glb"))
    return tris


def asset_vis(base_rel: str, asset: dict) -> list[dict]:
    """MuJoCo 보기용 목록. base_rel = raw/ 기준 Export 폴더."""
    mats, out = _mat_by_part(asset), []
    for f in (asset.get("meshes") or {}).get("visual") or []:
        m = mats.get(_part_name(f), {})
        tx = m.get("texture") or {}
        out.append({"obj": f"{base_rel}/{f}", "rgba": [*(m.get("color") or [0.7, 0.7, 0.7]), float(m.get("opacity", 1))],
                    "tex": f"{base_rel}/{tx['png']}" if tx.get("png") else None})
    return out
