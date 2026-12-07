# app — 서버

FastAPI 서버와 그 뒤에서 도는 트윈 처리·시뮬·학습 코드.

| 위치 | 내용 |
|---|---|
| `server.py` | API 전부 (워크스페이스 · 학습 배치 · 녹화 웹소켓 · 학습 · 검증 · 리포트 · 외부 정책) |
| [twin/](twin/README.md) | 트윈 .zip 불러오기 · 검사 · 충돌 조각 · GLB |
| [robots/](robots/README.md) | 로봇 모델 · 미리보기 · 손 4종 |
| [sim/](sim/README.md) | MuJoCo 장면 (학습 배치 장면, 정렬 검증 장면) |
| [methods/](methods/README.md) | 학습 방법별 학습기·평가기 (ACT · HIL-SERL · SAC) |
| [policies/](policies/README.md) | 외부 정책 꾸러미 받기 |
| `models/` | 기본 정책 가중치 (git 제외, `scripts/fetch_assets.sh` 가 채움) |

서버는 `.venv`(torch 없음)에서 돌고, 학습기는 GPU용 파이썬(`DTP_TRAIN_PYTHON`)으로 `python -m app.methods.<방법>.<파일>` 하위 프로세스로 띄운다.
