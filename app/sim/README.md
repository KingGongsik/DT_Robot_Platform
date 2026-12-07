# app/sim — 시뮬 장면 (MuJoCo)

| 위치 | 내용 |
|---|---|
| `task_env.py` | 학습 배치 → 장면 (로봇 · 손 · 받침대 · 트윈 조각 · 물체 · 놓을 곳 · 카메라), 키보드 조종(IK), 녹화 |
| `twin_reach.py` | 정렬 정책 검증 장면 (트윈 설비 면 + 시험 패널) · 시나리오 · 회차 기록 |
| `policy_numpy.py` | Step 1 정렬 정책을 numpy로 계산 (서버엔 torch 없음) |
| `mm_step1/` | 근거 프로젝트(mobile_manipulation) Step 1 환경 복사본 |
| `assets/` | R100+M1013 MJCF · 장면 (메시는 `scripts/fetch_assets.sh` 로 복사) |
