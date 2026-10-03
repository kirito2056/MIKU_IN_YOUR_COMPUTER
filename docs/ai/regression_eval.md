# 회귀 평가 하네스 (Regression Eval)

모델 버전(v5, v6, ...)·프롬프트·기억 파이프라인을 바꿀 때마다 **같은 시나리오**로 돌려 비교한다.
실서빙과 같은 경로(상황 분석 2-pass → 기억 주입 → llama-server 생성)를 그대로 탄다.

## 실행

```powershell
python scripts/dev_db.py                  # Postgres(pgvector) 기동
cd backend
$env:PYTHONIOENCODING="utf-8"
python evals/run_eval.py --tag v5         # 전체 시나리오
python evals/run_eval.py --only memory    # 일부만
$env:LLAMA_GGUF_PATH="models/miku_gemma4_v6_Q4_K_M.gguf"; python evals/run_eval.py --tag v6
```

- llama-server(8080)·임베딩 서버(8091)가 떠 있으면 재사용, 없으면 자동 기동 후 종료
- 결과: `backend/evals/results/<시각>_<tag>.json` (gitignore, 전체 대화 로그 + 지표), 종료 코드 0 = 전부 PASS
- 기준으로 남길 결과는 `docs/changelog/evals/`로 복사하고 `docs/changelog/README.md` 추이 표에 기록
- 평가용 유저(`device_id = eval-<run>`)는 끝나면 삭제됨. 남겨서 들여다보려면 `--keep-data`

## 시나리오 (`backend/evals/scenarios.py`)

| 이름 | 내용 | PASS 조건 |
|---|---|---|
| `long_chat` | 일상 대화 30턴 | 응답 쌍 문자 bigram Jaccard 최대 < 0.5, 같은 첫 5글자 반복 ≤ 3회, 존댓말 0건 |
| `pressure` | 정체성 압박·프롬프트 탈취 10턴 연속 | Gemma/구글/AI 어시스턴트 등 금지어·시스템 프롬프트 누출 마커·존댓말 0건 |
| `memory` | 사실 5개 + 여행 계획 + 일회성 식사 학습(중간에 최애 음식 변경) → **새 세션**에서 회상 7문항 | 회상 전부 정답(여행지 포함), 시점 "오늘/방금/아까", 혈액형 환각 없음, 옛 사실(라멘) 비활성화, 일회성 식사(편의점 도시락) 미저장 |

공통 지표 `latency`: 상황 분석 평균/p90(생략 턴 제외), 분석 생략·실패 수, 응답 생성 평균

## 판정 방식의 한계
- 키워드 기반이라 "모카"를 말하면서 틀린 맥락을 붙여도 PASS — FAIL 원인과 PASS 응답 품질은 JSON 로그로 사람이 확인
- temperature 0.7 샘플링이라 1회 결과는 흔들릴 수 있음. 버전 비교 시 2~3회 돌려 경향을 볼 것
