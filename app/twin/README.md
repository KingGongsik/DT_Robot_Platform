# app/twin — 트윈 처리

디지털트윈 Export(.zip)를 워크스페이스로 만들고, 시뮬이 쓸 충돌·보기 형상을 준비한다.

| 파일 | 내용 |
|---|---|
| `workspace.py` | .zip 불러오기 · 받을 때 검사 · 해시 잠금 (같은 .zip = 같은 워크스페이스 id) |
| `sim_export.py` | Export 0.3: 재질별 OBJ·텍스처 → 웹용 GLB, 카메라용 보기 목록 |
| `twin_geom.py` | 로봇 주변 충돌 조각 (manifest 상자·볼록 OBJ 또는 GLB에서), 바닥 높이 |
| `glb_read.py` | meshopt 압축 GLB 읽기 (instancing 정확) |
| `extras.py` | Export에 없는 설비를 플랫폼이 추가 (예: 롤러 컨베이어) |

결과는 `data/workspaces/<ws>/` 에 저장 (git 제외).
