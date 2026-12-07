"""GLB 에서 메시(점·삼각형)만 읽는다 — meshopt 압축·양자화 GLB 도 (trimesh 는 못 읽음).

지원: EXT_meshopt_compression (ATTRIBUTES / TRIANGLES / INDICES, 필터 NONE·OCTAHEDRAL·QUATERNION·EXPONENTIAL),
      KHR_mesh_quantization (정규화 정수 좌표 → 노드 scale 로 m), EXT_mesh_gpu_instancing, 노드 계층 변환.
결과 좌표는 glTF 장면 좌표 (Y-up, m).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_NORM = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def _parse(path: Path):
    b = Path(path).read_bytes()
    if b[:4] != b"glTF":
        raise ValueError("GLB 가 아님")
    off, j, bins = 12, None, []
    while off < len(b):
        n, kind = struct.unpack("<I4s", b[off:off + 8])
        chunk = b[off + 8:off + 8 + n]
        if kind == b"JSON":
            j = json.loads(chunk)
        elif kind == b"BIN\x00":
            bins.append(chunk)
        off += 8 + n
    return j, bins


def _buffers(j, bins):
    """buffer 마다 bytearray. 압축된 bufferView 는 풀어서 fallback buffer 자리에 써 넣는다."""
    bufs = []
    for i, bf in enumerate(j.get("buffers", [])):
        if "uri" in bf:
            raise ValueError("외부 .bin 버퍼는 지원 안 함")
        bufs.append(bytearray(bins[0]) if i == 0 and bins else bytearray(bf.get("byteLength", 0)))
    for bv in j.get("bufferViews", []):
        ext = bv.get("extensions", {}).get("EXT_meshopt_compression")
        if not ext:
            continue
        import meshoptimizer as mo
        src = bytes(bufs[ext["buffer"]][ext.get("byteOffset", 0):ext.get("byteOffset", 0) + ext["byteLength"]])
        cnt, stride, mode = ext["count"], ext["byteStride"], ext["mode"]
        if mode == "ATTRIBUTES":
            out = np.asarray(mo.decode_vertex_buffer(cnt, stride, src)).view(np.uint8).reshape(-1)[:cnt * stride]
            flt = ext.get("filter", "NONE")
            if flt != "NONE":
                fn = {"OCTAHEDRAL": mo.decode_filter_oct, "QUATERNION": mo.decode_filter_quat, "EXPONENTIAL": mo.decode_filter_exp}[flt]
                out = np.asarray(fn(out.copy(), cnt, stride)).view(np.uint8).reshape(-1)[:cnt * stride]
        elif mode == "TRIANGLES":   # 결과 배열의 앞 cnt*stride 바이트가 풀린 인덱스 (uint16/uint32)
            out = np.ascontiguousarray(mo.decode_index_buffer(cnt, stride, src)).view(np.uint8).reshape(-1)[:cnt * stride]
        else:  # INDICES
            out = np.ascontiguousarray(mo.decode_index_sequence(cnt, stride, src)).view(np.uint8).reshape(-1)[:cnt * stride]
        o = bv.get("byteOffset", 0)
        bufs[bv["buffer"]][o:o + len(out)] = out.tobytes()
    return bufs


def _accessor(j, bufs, i) -> np.ndarray:
    a = j["accessors"][i]
    dt, nc, cnt = np.dtype(_CT[a["componentType"]]), _NC[a["type"]], a["count"]
    bv = j["bufferViews"][a["bufferView"]]
    raw = bufs[bv["buffer"]]
    start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = bv.get("byteStride") or dt.itemsize * nc
    arr = np.ndarray((cnt, nc), dtype=dt, buffer=bytes(raw), offset=start, strides=(stride, dt.itemsize)).copy()
    arr = arr.astype(np.float64)
    if a.get("normalized"):
        arr = np.maximum(arr / _NORM[a["componentType"]], -1.0)
    return arr if nc > 1 else arr[:, 0]


def _node_matrix(n) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    t = n.get("translation", [0, 0, 0]); x, y, z, w = n.get("rotation", [0, 0, 0, 1]); s = n.get("scale", [1, 1, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4); M[:3, :3] = R * np.asarray(s, float); M[:3, 3] = t
    return M


def _trs(t, r, s) -> np.ndarray:
    return _node_matrix({"translation": list(t), "rotation": list(r), "scale": list(s)})


def read_meshes(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """[(노드 이름, 점 (N,3) 장면 좌표, 삼각형 (M,3))] — 메시 있는 노드(복사본 포함)마다 하나."""
    j, bins = _parse(path)
    bufs = _buffers(j, bins)
    cache: dict[int, list] = {}

    def mesh_geo(mi):
        if mi not in cache:
            parts = []
            for p in j["meshes"][mi]["primitives"]:
                if p.get("mode", 4) != 4 or "POSITION" not in p["attributes"]:
                    continue
                v = _accessor(j, bufs, p["attributes"]["POSITION"])
                f = _accessor(j, bufs, p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(len(v)).reshape(-1, 3)
                parts.append((v, f))
            cache[mi] = parts
        return cache[mi]

    out = []

    def walk(i, M):
        n = j["nodes"][i]
        M = M @ _node_matrix(n)
        if "mesh" in n:
            mats = [M]
            inst = n.get("extensions", {}).get("EXT_mesh_gpu_instancing")
            if inst:
                at = inst["attributes"]
                k = len(_accessor(j, bufs, next(iter(at.values()))))
                T = _accessor(j, bufs, at["TRANSLATION"]) if "TRANSLATION" in at else np.zeros((k, 3))
                R = _accessor(j, bufs, at["ROTATION"]) if "ROTATION" in at else np.tile([0, 0, 0, 1.0], (k, 1))
                S = _accessor(j, bufs, at["SCALE"]) if "SCALE" in at else np.ones((k, 3))
                mats = [M @ _trs(T[q], R[q], S[q]) for q in range(k)]
            for q, Mq in enumerate(mats):
                for v, f in mesh_geo(n["mesh"]):
                    vw = v @ Mq[:3, :3].T + Mq[:3, 3]
                    out.append((n.get("name", f"node{i}") + (f"#{q}" if len(mats) > 1 else ""), vw, f))
        for c in n.get("children", []):
            walk(c, M)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return out


def bounds(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """장면 좌표 bbox 와 삼각형 수 (압축을 풀지 않고 accessor min/max 로 빠르게)."""
    j, _ = _parse(path)
    lo, hi, tris = np.full(3, np.inf), np.full(3, -np.inf), 0

    def walk(i, M):
        nonlocal lo, hi, tris
        n = j["nodes"][i]; M = M @ _node_matrix(n)
        if "mesh" in n:
            for p in j["meshes"][n["mesh"]]["primitives"]:
                a = j["accessors"][p["attributes"]["POSITION"]]
                if "min" not in a:
                    continue
                mn, mx = np.array(a["min"], float), np.array(a["max"], float)
                if a.get("normalized"):
                    d = _NORM[a["componentType"]]; mn, mx = mn / d, mx / d
                c = np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]) @ M[:3, :3].T + M[:3, 3]
                lo, hi = np.minimum(lo, c.min(0)), np.maximum(hi, c.max(0))
                if "indices" in p:
                    tris += j["accessors"][p["indices"]]["count"] // 3
        for c in n.get("children", []):
            walk(c, M)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    return lo, hi, tris
