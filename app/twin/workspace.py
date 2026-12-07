"""워크스페이스: 트윈 Export .zip 을 풀고, 검사하고, 해시로 잠근다.

지원 형식
- dtp-sim-export: manifest.json
- 이전 Export (2026-12-01): <이름>/01_LOD2_원본/*_placements.json (zones: file, position_gltf, bbox_gltf_min/max)
  → 충돌 정보가 없으므로 GLB 노드마다 볼록 껍질을 만들어 쓴다 (app/twin/twin_geom.py)

저장 위치: data/workspaces/<ws_id>/
  raw/            zip 을 그대로 푼 것
  meta.json       이름, 형식, 구역 목록(웹용 URL·위치), 검사 결과, 해시
  cache/          충돌 형상 캐시
  runs/           검증 기록
"""
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "workspaces"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def glb_json(path: Path) -> dict:
    """GLB 의 JSON 부분만 읽는다 (메시 데이터는 안 읽음)."""
    with open(path, "rb") as f:
        magic, _ver, _length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError("GLB 가 아님")
        n, kind = struct.unpack("<I4s", f.read(8))
        return json.loads(f.read(n))


def list_workspaces() -> list[dict]:
    out = []
    if DATA.exists():
        for d in sorted(DATA.iterdir()):
            m = d / "meta.json"
            if m.exists():
                meta = json.loads(m.read_text())
                out.append({k: meta[k] for k in ("id", "name", "format", "version", "hash", "imported", "counts", "passed")})
    return out


def load_meta(ws_id: str) -> dict:
    meta = json.loads((DATA / ws_id / "meta.json").read_text())
    from . import extras                      # 플랫폼이 더 넣은 설비 (Export 에 없는 것, 예: 컨베이어)
    meta["zones"] = meta.get("zones", []) + extras.load(DATA, ws_id)
    return meta


def import_zip(zip_path: Path, log=print) -> dict:
    """zip → 워크스페이스. 같은 내용(zip 해시)이면 같은 id 로 다시 만든다."""
    zip_path = Path(zip_path)
    zhash = _sha256(zip_path)
    ws_id = zhash[:10]
    wdir = DATA / ws_id
    if wdir.exists():
        shutil.rmtree(wdir)
    raw = wdir / "raw"
    raw.mkdir(parents=True)
    log("풀기")
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():   # 경로 탈출(../) 막기
            target = (raw / info.filename).resolve()
            if not str(target).startswith(str(raw.resolve())):
                raise ValueError(f"zip 안에 잘못된 경로: {info.filename}")
        z.extractall(raw)
    files = [p for p in raw.rglob("*") if p.is_file()]

    checks: list[dict] = []
    def check(cid, status, label, detail=""):
        checks.append({"id": cid, "status": status, "label": label, "detail": detail})

    manifest = next(iter(raw.rglob("manifest.json")), None)
    placements = next(iter(raw.rglob("*_placements.json")), None)
    zones: list[dict] = []
    meta_extra: dict = {}
    name = zip_path.stem
    fmt = None
    if manifest is not None:
        fmt = "dtp-sim-export"
        mb = manifest.read_bytes()
        mf = json.loads(mb.decode("utf-8-sig"))
        name = mf.get("name", name)
        base = manifest.parent
        assets = {a["id"]: a for a in mf.get("assets", [])}
        site_big = 200.0   # 이보다 큰 충돌 상자는 "사이트 전체를 덮는 묶음" (가로등·펜스 묶음 등) 으로 보고 경고
        n_coll, no_coll, giant = 0, [], []
        base_rel = str(base.relative_to(raw))
        glb_need: set[str] = set()
        for p in mf.get("placements", []):
            a = assets.get(p.get("asset"), {})
            vis = a.get("visual") or a.get("visual_gltf")     # 0.1: visual, 0.2: visual_gltf (보기용 GLB)
            v03 = not vis and isinstance((a.get("meshes") or {}).get("visual"), list) and bool(a["meshes"]["visual"])
            if not vis and not v03:                          # 0.3: GLB 없음 → 보기용 OBJ 로 GLB 를 만든다
                continue
            size = a.get("size")
            pos, yaw = p.get("pos", [0, 0, 0]), float(p.get("yaw_deg", 0) or 0)
            z = {"name": p["name"], "label": p.get("label") or a.get("label", ""), "asset": a.get("id"),
                 "file": str((base / vis).relative_to(raw)) if vis else f"_glb/{a['id']}.glb", "base": base_rel,
                 "position_gltf": p.get("position_gltf"),
                 "pos": pos, "yaw_deg": yaw, "group": p.get("zone") or p.get("site") or "",
                 "in_region": p.get("in_region", True), "size": size, "collision": a.get("collision") or []}
            if size:   # 돌린 상자의 수평 범위 → glTF bbox (근처 부품 찾기용)
                import math
                c, s_ = abs(math.cos(math.radians(yaw))), abs(math.sin(math.radians(yaw)))
                hx, hy = (c * size[0] + s_ * size[1]) / 2, (s_ * size[0] + c * size[1]) / 2
                lo, hi = [pos[0] - hx, pos[1] - hy, pos[2]], [pos[0] + hx, pos[1] + hy, pos[2] + size[2]]
                z["bbox_min"] = [lo[0], lo[2], -hi[1]]; z["bbox_max"] = [hi[0], hi[2], -lo[1]]
                if max(size[0], size[1]) > site_big and z["collision"]:
                    giant.append(z["label"] or z["name"])
            if v03:
                from .sim_export import asset_vis
                z["vis"] = asset_vis(base_rel, a)          # MuJoCo 카메라용 보기 형상 (OBJ·색·텍스처)
                glb_need.add(a["id"])
            if z["collision"]:
                n_coll += 1
            elif z["in_region"]:
                no_coll.append(z["label"] or z["name"])
            zones.append(z)
        if glb_need:
            from .sim_export import asset_glb
            log(f"3D 파일 만들기 ({len(glb_need)}종)")
            for aid in sorted(glb_need):
                asset_glb(base, assets[aid], wdir / "glb" / f"{aid}.glb")
        check("format", "ok" if zones else "bad", "형식", f"dtp-sim-export {mf.get('format_version', '?')} · {mf.get('source', {}).get('export_tool', '')}"
              + ("" if zones else " · 읽을 수 있는 배치가 없음"))
        sims = mf.get("simulators") or {}
        need = [("mujoco", (sims.get("mujoco") or {}).get("scene")), ("gazebo", (sims.get("gazebo") or {}).get("world")),
                ("usd", (sims.get("usd") or {}).get("stage"))]
        miss_sim = [k for k, f in need if not f or not (base / f).exists()]
        def _lst(x):
            return x if isinstance(x, list) else [x] if x else []
        objs = [f for a in assets.values() for f in _lst((a.get("meshes") or {}).get("visual")) + _lst((a.get("meshes") or {}).get("collision"))]
        miss_obj = [f for f in objs if not (base / f).exists()]
        check("sim_files", "bad" if miss_sim or miss_obj else "ok", "시뮬 장면 3종",
              ("없음: " + ", ".join(miss_sim) + " · " if miss_sim else "MuJoCo · Gazebo · USD 있음 · ") + f"OBJ {len(objs) - len(miss_obj)}/{len(objs)}개")
        u, fr = mf.get("units", {}), mf.get("frame", {})
        check("units", "ok" if u.get("length") == "m" and fr.get("up") == "Z" else "bad", "단위 · 위쪽 축", f"{u.get('length')} · {fr.get('up')}-up")
        check("encoding", "warn" if mb[:3] == b"\xef\xbb\xbf" or b"\r\n" in mb else "ok", "글자 형식", "UTF-8 · BOM 없음 · LF" if not (mb[:3] == b"\xef\xbb\xbf" or b"\r\n" in mb) else "BOM 또는 CRLF 있음")
        check("collision", "warn" if giant else ("warn" if no_coll else "ok"), "충돌 형상",
              (f"사이트를 덮는 거대 상자 {len(giant)}개 ({', '.join(giant[:3])}…) → 검증 때 무시 · " if giant else "")
              + f"충돌 있음 {n_coll}개 · 없음 {len(no_coll)}개" + (" → 로봇 주변은 GLB 에서 자동 생성" if no_coll else ""))
        ins = [z for z in zones if z["in_region"]]
        check("region", "warn" if len(ins) == len(zones) and len(zones) > 60 else "ok", "범위 (region)",
              f"{mf.get('region', {}).get('mode', '?')} · 범위 안 {len(ins)} / 전체 {len(zones)}")
        zs = sorted({round(z["pos"][2], 3) for z in zones})
        floor_bad = [v for v in zs if abs(v) > 0.002]
        check("floor", "warn" if floor_bad else "ok", "바닥 높이", f"z 0 아닌 배치 높이: {floor_bad[:4]} m" if floor_bad else "모두 z 0")
        rs, wp = mf.get("robot_slots") or [], mf.get("work_points") or []
        check("robot_slots", "ok" if rs else "warn", "로봇 자리", f"{len(rs)}개" + ("" if rs else " → 트윈에서 직접 클릭"))
        check("work_points", "ok" if wp else "warn", "작업 지점", f"{len(wp)}개" + ("" if wp else " → 트윈에서 직접 클릭"))
        meta_extra = {"manifest": {k: mf.get(k) for k in ("id", "env_version", "created", "source", "frame", "region")},
                      "robot_slots": rs, "work_points": wp, "zones_def": mf.get("zones") or [],
                      "manifest_hash": mf.get("hash", {})}
    elif placements is not None:
        fmt = "legacy-placements"
        pj = _read_json(placements)
        name = pj.get("name", name)
        base = placements.parent
        for zn in pj.get("zones", []):
            zones.append({"name": zn["name"], "file": str((base / zn["file"]).relative_to(raw)),
                          "position_gltf": zn["position_gltf"], "bbox_min": zn.get("bbox_gltf_min"),
                          "bbox_max": zn.get("bbox_gltf_max"), "tris": zn.get("tris", 0)})
        check("format", "warn", "형식", "이전 Export (placements.json) · 충돌·로봇 자리·작업 지점 없음 → 자동 생성·직접 찍기")
        units = pj.get("units", "?")
        check("units", "ok" if units == "m" else "bad", "단위 · 위쪽 축", f"{units} · Y-up(glTF) → Z-up 변환")
    else:
        check("format", "bad", "형식", "manifest.json 도 *_placements.json 도 없음")

    def zp(z):                    # 구역 GLB 실제 경로 (0.3 은 플랫폼이 만든 glb/)
        return wdir / "glb" / z["file"][5:] if z["file"].startswith("_glb/") else raw / z["file"]

    if fmt == "dtp-sim-export":   # 배치마다 GLB 실제 범위(돌린 것)와 삼각형 수 — 근처 부품 찾기·거대 묶음 거르기에 쓴다
        from .glb_read import bounds
        from .twin_geom import zone_transform
        bcache = {}
        for z in zones:
            fp = zp(z)
            if not fp.exists():
                continue
            if z["file"] not in bcache:
                bcache[z["file"]] = bounds(fp)
            lo, hi, t = bcache[z["file"]]
            c = np.array([[x, y, w, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for w in (lo[2], hi[2])]) @ zone_transform(z).T
            z["bbox_min"], z["bbox_max"], z["tris"] = c[:, :3].min(0).round(4).tolist(), c[:, :3].max(0).round(4).tolist(), int(t)

    log("파일 검사")
    missing = [z["file"] for z in zones if not zp(z).exists()]
    check("files", "bad" if missing else "ok", "파일 목록", f"구역 {len(zones)}개 중 없는 파일 {len(missing)}개" + (f": {missing[:3]}" if missing else ""))
    bad_glb, nodes, inst, exts, seen = [], 0, 0, set(), set()
    for z in zones:
        p = zp(z)
        if not p.exists():
            continue
        try:
            if z["file"] in seen:
                continue
            seen.add(z["file"])
            g = glb_json(p)
            exts.update(g.get("extensionsRequired", []))
            nodes += len(g.get("nodes", []))
            inst += sum(1 for n in g.get("nodes", []) if "EXT_mesh_gpu_instancing" in n.get("extensions", {}))
        except Exception:
            bad_glb.append(z["file"])
    check("glb", "bad" if bad_glb else "ok", "3D 파일 (GLB)", f"{len(seen) - len(bad_glb)}종 열림 · 부품 노드 {nodes:,}개" + (f" · 복사본(instancing) {inst}" if inst else "")
          + (" · 압축 " + ", ".join(sorted(e.replace("EXT_", "").replace("KHR_", "") for e in exts)) if exts else ""))
    tris = sum(z.get("tris", 0) for z in zones)
    if tris:
        check("tris", "ok" if tris < 2_000_000 else "warn", "삼각형 수", f"{tris:,}개 (브라우저 표시 가능)")
    if fmt == "legacy-placements":
        check("collision", "warn", "충돌 형상", "없음 → 로봇 주변 부품의 볼록 껍질을 자동으로 만듦")
    nav = next(iter(raw.rglob("*_map.yaml")), None)
    check("nav", "ok" if nav else "warn", "자율주행 지도", nav.name if nav else "없음")

    log("해시")
    rel = sorted(str(p.relative_to(raw)) for p in files)
    fh = {r: _sha256(raw / r) for r in rel}
    all_hash = hashlib.sha256("".join(fh[r] for r in rel).encode()).hexdigest()
    mh = meta_extra.get("manifest_hash", {}).get("files") or {}
    if mh:
        mbase = manifest.parent
        bad = [f for f, h in mh.items() if not (mbase / f).exists() or fh.get(str((mbase / f).relative_to(raw))) != h]
        check("hash", "bad" if bad else "ok", "잠금 (해시)", f"manifest 해시 {len(mh)}개 " + (f"불일치 {len(bad)}개" if bad else "모두 일치") + f" · {all_hash[:12]}")
    else:
        check("hash", "ok", "잠금 (해시)", all_hash[:12])

    meta = {
        "id": ws_id, "name": name, "format": fmt, "zip": zip_path.name, "zip_sha256": zhash,
        "version": (meta_extra.get("manifest", {}) or {}).get("env_version") or "v1", "hash": all_hash, "imported": time.strftime("%Y-%m-%d %H:%M"),
        "counts": {"files": len(files), "zones": len(zones), "nodes": nodes, "tris": tris},
        "zones": zones, "checks": checks,
        "passed": not any(c["status"] == "bad" for c in checks),
        "file_hashes": fh, **meta_extra,
    }
    (wdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log("끝")
    return meta
