# DT Robot Platform

**디지털트윈을 로봇 학습·검증 공간으로 쓰는 웹 플랫폼**

디지털트윈 Export(.zip)를 불러와 트윈 공장 안에 로봇을 세우고, 그 자리에서 **학습**(모방학습·강화학습)하거나 다른 곳에서 학습한 정책을 가져와 여러 조건으로 **검증**합니다. 결과는 리포트와 트윈 위 3D 재생으로 봅니다.

```
트윈 .zip ─▶ 워크스페이스 ─▶ 트윈 3D ─▶ 학습 (ACT · HIL-SERL · SAC) ─▶ 검증 ─▶ 리포트 · 3D 재생
                                         ▲
                                외부 정책 꾸러미 (.zip)
```

![트윈 보기](docs/images/01_twin.jpg)

## 결과

모두 디지털트윈 공장 안에서, 노트북 GPU(RTX 4060) 한 대로 낸 결과입니다.

| 무엇 | 결과 |
|---|---|
| 모방학습 **ACT** (M1013 픽앤플레이스, 웹 키보드 시연 20개, 6시간) | 트윈 검증 **26/50 (52%)**. 중간 평가 0/10 → 5/10 → 9/10 |
| 강화학습 **HIL-SERL** (같은 작업, 시연 20개 섞기, 20분) | 평가 **20/20 (100%)**, 설비 닿음 0 |
| **SAC 이어서 학습** (R100+M1013 정렬, 트윈 자리에서 10분) | 전체 **126 → 143/150**, 서보 차이 시나리오 54 → 96% |
| 트윈이라서 찾은 실패 | 엔진 옆 자리는 설비 충돌로 실패 · ACT는 물체를 10 cm 옮기면 0/3 (위치를 외움) |

### 모방학습 ACT: 학습한 정책이 트윈 공장에서 상자를 옮김 (2배속)
트윈 3D · 상단 · 옆 · 손목 카메라. 정책은 상단·손목 카메라 영상만 보고 움직입니다.

![ACT 재생](docs/images/act_rollout.gif)

### 강화학습 HIL-SERL: 20분 학습한 정책
![HIL-SERL 재생](docs/images/hil_serl_rollout.gif)

### 검증 리포트: 회차를 트윈 위에서 3D로 다시 보기
R100+M1013이 트윈 설비 면의 패널 점에 정렬하는 정책을 시나리오별로 검증한 결과입니다.

![리포트 3D 재생](docs/images/report_replay.gif)

| 트윈에 로봇·물체 놓기 | 웹에서 시연 녹화 (카메라 4분할) |
|---|---|
| ![배치](docs/images/02_place.jpg) | ![녹화](docs/images/03_teleop.jpg) |
| **검증 설정** (시나리오 × 횟수) | **검증 리포트** |
| ![검증](docs/images/07_validate.jpg) | ![리포트](docs/images/06_report.jpg) |

## 시작하기

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # 처음 한 번
bash scripts/fetch_assets.sh                                         # 처음 한 번: 로봇 모델·기본 정책 복사
bash run.sh                                                          # → http://localhost:8000
```

더블클릭으로 켜기: `서버켜기.sh` · `웹열기.sh` · `웹열기_원격용.sh` (원격 데스크톱용, GPU 없이 그림)

## 폴더

| 폴더 | 내용 |
|---|---|
| [app/](app/README.md) | 서버 (FastAPI) · 트윈 처리 · 시뮬 장면 · 학습 방법 · 정책 꾸러미 |
| [web/](web/README.md) | 웹 화면 (빌드 없는 HTML + JS, Three.js) |
| [docs/](docs/README.md) | 구현 현황 · 정책 꾸러미 규격 · 화면 시안 |
| [scripts/](scripts/README.md) | 실행·자산 복사·정책 꾸러미 만들기 스크립트 |
| [twin_exports/](twin_exports/README.md) | 트윈 Export(.zip) 넣는 곳 (git 제외) |

git에 올라가지 않는 것: `data/`(워크스페이스·학습·검증 결과), `twin_exports/*.zip`, `policy_exports/`, 가중치·3D 파일 → [.gitignore](.gitignore)

## 환경

Ubuntu 22.04 · Python 3.10 · MuJoCo 3.x · FastAPI · Three.js 0.160 · 학습: PyTorch + LeRobot 0.4.4 (NVIDIA GPU)
