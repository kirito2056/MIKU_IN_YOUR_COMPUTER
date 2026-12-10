# 파인튜닝 모듈

미쿠의 성격에 맞게 Gemma 4 12B 모델을 파인튜닝하는 도구들입니다.

## Gemma 4 12B QLoRA

### 1. 의존성·모델 다운로드

```bash
cd backend
pip install -r requirements-finetune.txt
python scripts/download_gemma4_12b.py
```

약관 동의: https://huggingface.co/google/gemma-4-12B-it

### 2. QLoRA 학습

```bash
cd backend
python finetuning/train_lora_gemma4.py
```

인자 없이 실행하면 v6 설정을 그대로 쓴다 (`models/outputs/miku_gemma4_v6/metadata.json`):
`num_epochs=2`, `batch_size=1`, `grad_accum=8`, `learning_rate=2e-4`, `lora_r=32`, `lora_alpha=64`,
`max_seq_length=384`(v6 학습 당시 320), `system_prompt_ratio=0.5`, `seed=42`, 4-bit. 출력은 `models/outputs/miku_gemma4_v<N+1>`.
`--model_name`·`--dataset_path`·`--output_dir`의 상대 경로는 실행 위치와 상관없이 모두 `backend/` 기준이다.

- 모델 턴은 서빙(`enable_thinking=False`)과 같은 `<|turn>model\n<|channel>thought\n<channel|>` 접두로 렌더링하고,
  loss는 그 뒤 응답과 `<turn|>`에만 걸린다.
- `max_seq_length`를 넘는 샘플이 하나라도 있으면 모델을 올리기 전에 개수·출처(`파일#인덱스`)를 출력하고 에러로 끝난다. 샘플을 쪼개거나 줄인 뒤 다시 실행한다.
- 출력 경로를 자동 선택하면 학습마다 새 `miku_gemma4_v<N+1>` 폴더를 예약한다. 다른 학습이 먼저 만들었으면 다음 번호를 사용한다. 프로세스가 정상적인 종료 절차를 거칠 때 예약 폴더가 비어 있으면 지운다.
- 학습·테스트·병합에서 모델의 사용자 정의 Python 코드를 허용하려면 `--trust_remote_code`를 명시한다. 기본값은 꺼짐이다.

### 3. 테스트

```bash
python finetuning/test_model.py --mode test
python finetuning/test_model.py --mode chat
python finetuning/test_model.py --lora_path models/outputs/miku_gemma4_v6 --mode chat
python finetuning/test_model.py --no_lora --mode test
```

`--lora_path` 기본값은 `models/outputs/miku_gemma4_v6` (backend 기준). 경로가 없으면 바로 에러로 끝난다.

### 4. 병합 (GGUF 변환 전)

```bash
python scripts/merge_lora.py --lora models/outputs/miku_gemma4_v6
```

### 평가 누수 점검

```bash
python finetuning/check_eval_leakage.py
```

`evals/scenarios.py`의 평가 문장·기억 사실·에피소드가 학습 JSON에 들어 있으면 목록을 출력하고 1로 끝난다.

## 파일 구조

- `train_lora_gemma4.py`: Gemma 4 12B QLoRA 파인튜닝 (기본값 = v6 설정)
- `completion_collator.py`: 응답 구간에만 loss를 거는 collator
- `model_utils.py`: 모델 경로 해석, 데이터 로딩 등 공용 함수
- `test_model.py`: 파인튜닝된 모델 테스트 스크립트
- `generate_memory_recall_data.py`: 실서빙과 같은 기억 블록 시스템 프롬프트로 `memory_recall/recall_multiturn.json` 생성
- `check_eval_leakage.py`: 학습 데이터와 회귀 평가 시나리오 겹침 점검
- `cap_repetition.py`: 동일 응답 과편중(mode collapse 위험)을 `--cap N` 으로 제한. 자를 때 서로 다른 user 발화를 우선 보존. `--dry-run` 으로 분포만 확인 가능
- `merge_datasets.py`: 커스텀 JSON 병합 (`--into` 로 샤드에 이어 붙이기 또는 `--out` 단일 파일)
- `datasets/miku_chat/`: 상황·감정별 Chat JSON (기본 학습 경로, 구조는 `docs/ai/miku_chat_dataset.md`)
- `datasets/custom_miku_example.json`: 커스텀 데이터 템플릿

### 파인튜닝용 데이터 추가하기

1. **형식**: `datasets/custom_miku_example.json` 처럼 `messages` 배열 (user/assistant).
2. **병합**: `python finetuning/merge_datasets.py --into finetuning/datasets/miku_chat/playful_daily/chat.json --custom finetuning/datasets/내대화.json`  
   또는 전체를 한 파일로: `--base finetuning/datasets/miku_chat --custom ... --out finetuning/datasets/miku_merged_chat.json`
3. **학습**: 기본은 `--dataset_path finetuning/datasets/miku_chat` (디렉터리 전체 로드). 단일 파일이면 `--dataset_path finetuning/datasets/miku_merged_chat.json` 처럼 `backend/` 기준 경로 지정.

## 상세 가이드

- 파인튜닝 절차: `docs/ai/finetuning_guide.md`
- **Gemma 4 메타데이터 수정** (채팅 템플릿, config, metadata.json): `docs/ai/gemma_metadata.md`
