# app/robots — 로봇

| 파일 | 내용 |
|---|---|
| `robot_models.py` | 로봇 모델(MJCF/URDF) 불러오기 → 미리보기 GLB (`/api/robots/{id}/preview.glb`) |
| `tools.py` | 팔 끝에 붙이는 손 4종: 2지 그리퍼 · 흡착 컵 · 스크류 드라이버 · 포인터 |

모델이 있는 로봇: M1013 · R100 · R100+M1013 · TurtleBot3 Burger/Waffle. 로봇 목록은 `server.py` 의 `ROBOTS`.
