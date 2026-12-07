# app/methods — 학습 방법

방법마다 폴더 하나. 학습기는 서버가 GPU용 파이썬으로 띄운다: `python -m app.methods.<방법>.<파일>`

| 폴더 | 방법 | 파일 |
|---|---|---|
| `act/` | 모방학습 ACT (LeRobot ACTPolicy, 카메라 2대) | `train.py` 학습 · `eval.py` 트윈 검증 |
| `hil_serl/` | 강화학습 HIL-SERL (SAC + RLPD, 사람 끼어들기) | `learner.py` GPU 학습기 · `actor.py` 서버 안 로봇 쪽 · `common.py` 관측·보상 |
| `sac/` | SAC 이어서 학습 (정렬 정책을 트윈 자리에서) | `finetune.py` |

새 방법(Diffusion · SmolVLA 등)도 같은 모양으로 폴더를 하나 더한다. 결과는 `data/workspaces/<ws>/{act,hil,train}/<job>/`.
