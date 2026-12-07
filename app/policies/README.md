# app/policies — 외부 정책

| 파일 | 내용 |
|---|---|
| `pack.py` | 정책 꾸러미(.zip: `policy.json` + 가중치) 받을 때 검사 → `data/policies/<id>/` 에 numpy로 저장 → 검증 화면 정책 목록 |

규격: [docs/04_정책_꾸러미_규격.md](../../docs/04_정책_꾸러미_규격.md) · 만들기: `scripts/make_policy_pack.py`
