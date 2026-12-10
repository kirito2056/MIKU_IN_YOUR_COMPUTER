# 파인튜닝 가이드 (Fine-tuning Guide)

## 개요

MIKU IN YOUR COMPUTER 프로젝트에서 Gemma 4 12B 모델을 미쿠의 성격에 맞게 파인튜닝하는 방법을 안내합니다.

## 1. 준비 사항

### 1.1. 하드웨어 요구사항
- **GPU**: RTX 5080 (16GB VRAM) 권장
  - 4-bit 양자화 사용 시 최소 8GB VRAM 필요
  - CPU 모드도 가능하지만 매우 느림
- **RAM**: 최소 16GB 권장
- **저장공간**: 모델 다운로드 및 학습 데이터 저장용 여유 공간 필요

### 1.2. 소프트웨어 요구사항
- Python 3.11 이상
- CUDA 11.8 이상 (GPU 사용 시)
- 필요한 라이브러리: `pip install -r backend/requirements-finetune.txt` (서빙용 `requirements.txt` + torch·transformers·peft·datasets·accelerate·bitsandbytes)

## 2. 학습 데이터

학습은 상황·감정별로 나뉜 `backend/finetuning/datasets/miku_chat/` 아래 JSON을 사용합니다. 폴더 구조·추가 방법은 [miku_chat_dataset.md](./miku_chat_dataset.md)를 참고하세요.

### 데이터셋 형식 (Chat 전용)

```json
[
  {
    "messages": [
      {"role": "user", "content": "너는 누구야?"},
      {"role": "assistant", "content": "나는 미쿠야. 마스터가 나를 만들었잖아..."}
    ]
  }
]
```

동일한 사용자 발화에 대해 `assistant` 문장만 바꾼 항목을 여러 개 두면, 말투 다양성 학습에 도움이 됩니다.

## 3. LoRA 파인튜닝 실행

### 3.1. 기본 실행

```bash
cd backend
pip install -r requirements-finetune.txt
python scripts/download_gemma4_12b.py   # 최초 1회, models/Gemma4_12B
python finetuning/train_lora_gemma4.py
```

인자 없이 실행하면 v6 설정을 그대로 씁니다.

| 파라미터 | 기본값 |
| :--- | :--- |
| `--model_name` | `models/Gemma4_12B` (backend 기준) |
| `--dataset_path` | `finetuning/datasets/miku_chat` (backend 기준) |
| `--output_dir` | 생략하면 `models/outputs/miku_gemma4_v<N+1>` 폴더를 예약한다. 동시에 시작한 학습이 이미 예약한 번호는 건너뛴다. 정상적인 종료 절차에서 빈 예약 폴더를 지운다. 경로를 지정하면 backend 기준으로 해석한다 |
| `--num_epochs` / `--batch_size` / `--grad_accum` | 2 / 1 / 8 |
| `--learning_rate` | 2e-4 |
| `--lora_r` / `--lora_alpha` | 32 / 64 |
| `--max_seq_length` | 384 (v6 학습은 320). 넘는 샘플이 있으면 모델 로딩 전에 개수·출처를 출력하고 에러로 종료 |
| `--system_prompt_ratio` | 0.5 |
| `--seed` | 42 |
| 4-bit | 기본 켜짐, 끄려면 `--no_4bit` |
| `--max_vram_gb` | 14.0 (0이면 미적용) |
| `--trust_remote_code` | 기본 꺼짐. 모델 폴더에 든 사용자 정의 Python 코드를 실행하게 하는 옵션이라, 출처를 믿는 모델에만 켠다. 공식 Gemma 4 체크포인트는 transformers 내장 클래스로 읽으므로 필요 없다 (`test_model.py`·`scripts/merge_lora.py`도 같은 옵션) |

### 3.2. GPU 메모리에 따른 설정

- **RTX 5080 (16GB)**: 기본값 그대로 (batch 1 × grad_accum 8, 4-bit).
- **RTX 3090 (24GB)**: `--batch_size 2 --grad_accum 4` 정도로 유효 배치를 유지한 채 속도를 올릴 수 있다. `--max_vram_gb`도 함께 올린다.
- **CPU 모드**: 비권장 (매우 느림). `--no_4bit`.

### 3.3. 테스트

```bash
python finetuning/test_model.py --mode test          # 고정 문장 성격 테스트
python finetuning/test_model.py --mode chat          # 대화형
python finetuning/test_model.py --lora_path models/outputs/miku_gemma4_v6 --mode chat
python finetuning/test_model.py --no_lora --mode test
```

`--lora_path` 기본값은 `models/outputs/miku_gemma4_v6`. 실서빙과 같은 조건 비교는 GGUF 변환 후 [regression_eval.md](./regression_eval.md)로 한다.

## 4. 데이터셋 확장

### 4.1. 대화 로그 수집

실제 대화 로그를 수집하여 데이터셋을 확장합니다.

```python
# 예시: 대화 로그를 데이터셋 형식으로 변환
conversations = [
    {
        "user": "오늘 뭐 했어?",
        "assistant": "마스터와 8시간이나 같이 있었어. 게임도 하고, 코딩도 봤지."
    }
]

# Chat 형식으로 변환
dataset = []
for conv in conversations:
    dataset.append({
        "messages": [
            {"role": "user", "content": conv["user"]},
            {"role": "assistant", "content": conv["assistant"]}
        ]
    })
```

### 4.2. 데이터셋 병합

`finetuning/merge_datasets.py`로 기존 샤드에 이어 붙이거나 한 파일로 합친다. 사용법은 [miku_chat_dataset.md](./miku_chat_dataset.md)의 "데이터 추가 방법".

## 5. 학습 모니터링

학습 중 다음 정보를 확인할 수 있습니다:
- 학습 가능한 파라미터 수
- 학습 손실 (Loss)
- 학습 진행 상황

체크포인트·LoRA 어댑터·`metadata.json`(학습 설정 기록)은 `backend/models/outputs/miku_gemma4_vN/`에 저장됩니다.

## 6. 파인튜닝된 모델 사용

- 실서빙은 LoRA를 병합·GGUF 변환해 llama-server로 띄운다 → [gguf_deployment.md](./gguf_deployment.md).
- 병합: `python scripts/merge_lora.py --lora models/outputs/miku_gemma4_vN`
- transformers로 직접 불러보는 코드는 `finetuning/test_model.py`의 `load_model_and_tokenizer`를 참고 (`AutoModelForMultimodalLM` + `AutoProcessor`, 4-bit).

## 7. 학습 전략

### 7.1. 초기 파인튜닝
1. 성격 매트릭스 기반 초기 데이터셋(코어만)으로 첫 파인튜닝
2. 2 에포크 학습 (v6 기준)
3. 기본 성격이 모델에 반영되었는지 확인

### 7.2. 점진적 학습은 하지 않음
- 대화 로그를 모델에 계속 넣는 **점진적 학습(Continual Learning)**은 하지 않는다. 성격 희석·설정 부담을 피하고 **성격 안정성**을 우선한다.
- **개인화·맥락**이 필요할 때는 파인튜닝이 아니라 **기억 검색**(L2/L3에서 가져와 프롬프트에 넣기) 방식을 쓴다. 수정하고 싶으면 **기억을 가져오는 방식**(검색 알고리즘, 임계값 등)을 조정한다.

### 7.3. 파인튜닝 실행 시점
- **수동 실행**: 성격 매트릭스(코어 데이터)가 바뀌었을 때, 또는 성격만 다시 갱신하고 싶을 때 전체 재학습.
- 자동 스케줄(밤에 학습, 데이터량 기준 트리거)은 사용하지 않는다.

## 7.4. 정체성 강화 (Gemma 색 제거)

> 배경: 초기 학습은 **모든 샘플에 미쿠 시스템 프롬프트를 주입**했다. 그 결과 모델은
> "시스템 프롬프트가 있을 때만 미쿠"가 되어, 프롬프트가 비면 베이스 Gemma 정체성
> ("나는 Gemma/구글이 만든…")으로 돌아가는 문제가 있었다.

Gemma 4 전용 스크립트 **`train_lora_gemma4.py`** 는 정체성을 무조건적으로 각인시키도록 개선되었다.

### (1) 시스템 프롬프트 확률적 주입 — `--system_prompt_ratio`

- 학습 샘플 중 **일부에만** 시스템 프롬프트를 주입한다(기본 `0.5`).
- 나머지 샘플은 프롬프트 없이 학습 → **프롬프트가 없어도 미쿠로 응답**하게 된다.
- 더 강하게 박으려면 비율을 낮춘다(예: `--system_prompt_ratio 0.3`).

```bash
cd backend
python finetuning/train_lora_gemma4.py --max_vram_gb 14.0 --system_prompt_ratio 0.5
```

### (2) 정체성 반례(adversarial) 데이터

- `datasets/miku_chat/identity_relation/adversarial.json` (60건) + 영어 이름 고정 `adversarial_en.json`, 압박 멀티턴 `pressure_multiturn.json`.
- "너 Gemma야?/구글이 만들었지?/제미니야?/그냥 LLM이지?" 등 **오인 라벨을 부정**하고
  미쿠 정체성을 주장하는 예제. 영어 질문(`Are you Gemma?`)도 포함.
- 호칭은 데이터 주류인 **'마스터'**로 통일.

### (3) 어댑터 강화 / VRAM 절약 (기본값 변경)

| 파라미터 | 기존 | 변경 | 이유 |
| :--- | :--- | :--- | :--- |
| `--lora_r` | 16 | **32** | 정체성 덮어쓰기 힘 ↑ |
| `--lora_alpha` | 32 | **64** | 보통 r의 2배 |
| `--max_seq_length` | 512 | **320** | VRAM·속도 개선, 고정 패딩으로 OOM 방지 — 아래 (5) 참고 |

> ⚠️ `embed_tokens`/`lm_head` 풀학습(`modules_to_save`)은 12B 대용량 vocab 때문에 VRAM
> 폭증·시스템 freeze를 유발하므로 **사용하지 않는다**. r만 올리는 것이 안전하다.

### (4) VRAM 안정화 옵션

- `--max_vram_gb 14.0`: 프로세스 VRAM 상한. 초과 시 시스템 freeze 대신 OOM으로 종료
  (`torch.cuda.set_per_process_memory_fraction`).
- `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"`: 메모리 단편화 완화 (스크립트에서 자동 설정).
- (권장) NVIDIA 제어판 → "CUDA - System Memory Fallback Policy" → **Prefer No Sysmem Fallback**.

### (5) 멀티턴 loss 마스킹 수정 + 동적 패딩 (2026-10-04, v6부터)

- **버그**: completion-only collator(`completion_collator.py`)를 `instruction_template` 없이 쓰면 **마지막 응답 템플릿 이후만** loss를 건다.
  v1~v5의 multiturn 데이터는 대화마다 마지막 미쿠 답변 하나만 학습됐고, 중간 답변(압박 2~3턴째의 반말 유지, 장기대화 중반의 화제 따라가기 등)은 loss 0이었다.
- **수정**: `instruction_template="<|turn>user\n"` 지정 → 사용자 턴 구간만 마스킹하고 **모든 미쿠 답변**에 loss. 디코딩으로 확인: 3턴 대화에서 학습 구간 1개 → 3개.
- **샘플 길이 상한 320 토큰, 고정 패딩 유지** (v6에서 OOM 두 번 겪고 확정)
  1. v6 장기 일상대화(최대 456 토큰) 그대로 + `--max_seq_length 512` + 동적 패딩 → 195/704 스텝 **OOM** (cross entropy에서 432MB 할당 실패).
     Gemma4 어휘가 26만 개라 긴 샘플은 logits만 수백 MB이고, 화면·다른 앱이 VRAM 1.3~2.6GB를 쓰는 상태에서 상한 14GB를 넘음.
  2. 장기대화 12개를 중간 사용자 턴에서 앞/뒤로 나눠 24개(최장 샘플 316 토큰) + `--max_seq_length 384` + 동적 패딩 → 약 30스텝 만에 **OOM**.
     할당 10.4GB인데 "예약됐지만 미사용" 1.73GB — 스텝마다 텐서 크기가 바뀌어 생긴 **단편화**로 판단. Windows는 `expandable_segments`를 지원하지 않음.
  3. v5와 같은 **고정 패딩(`padding="max_length"`) + `--max_seq_length 320`** 으로 학습 (모든 스텝 메모리 형태 동일).
  - 새 데이터도 **샘플당 320 토큰 이하**로 만들 것 (측정: 위 토큰 길이 스크립트 또는 `tokenizer.apply_chat_template` 후 토큰화).
  - 2026-10-10: 기본값을 384로 올리고 초과 샘플을 조용히 빼던 동작을 에러 종료로 바꿈. 기억 회상 샘플이 최대 315 토큰이라 320에 거의 닿아 있어, 조금만 길어져도 학습에서 빠지는 걸 모르고 지나갈 수 있었음. 384 고정 패딩은 320보다 스텝당 메모리가 늘어나므로 OOM이 나면 `--max_seq_length 320`으로 되돌린다.
- **응답 템플릿** (2026-10-05): 서빙(`enable_thinking=False`)은 모델 턴을 `<|turn>model\n<|channel>thought\n<channel|>`로 시작한다. 학습 텍스트도 같은 빈 thought 채널을 붙여 렌더링하고, collator의 `response_template`도 이 문자열을 쓴다 (`completion_collator.py`).

### (6) 학습 후

새 LoRA 어댑터(`models/outputs/miku_gemma4_vN`)는 **②③④ GGUF 재변환**만 다시 수행하면
배포 가능하다. 베이스 GGUF는 재사용한다 → [gguf_deployment.md](./gguf_deployment.md) 참고.

## 8. 문제 해결

### 8.1. Out of Memory (OOM)
- 기본값이 이미 batch 1 + 4-bit이다. `--max_seq_length`를 넘는 긴 샘플을 쪼개거나 줄이기
- 화면·다른 앱이 쓰는 VRAM 확보 후 재시도, `--max_vram_gb` 확인
- LoRA rank 줄이기 (`--lora_r 16`)

### 8.2. 학습이 너무 느림
- GPU 사용 확인
- 배치 크기 늘리기 (메모리 허용 시)
- Gradient accumulation 사용 (이미 포함됨)

### 8.3. 모델이 원하는 대로 응답하지 않음
- 데이터셋 품질 확인
- 학습 에포크 수 늘리기
- 학습률 조정 (낮추기: `1e-4`, 높이기: `5e-4`)

## 9. 베스트 프랙티스

1. **데이터 품질**: 성격 코어 데이터는 양보다 질이 중요합니다.
2. **성격 고정**: 점진적 학습 없이 코어만 학습해 성격을 안정적으로 유지합니다. 개인화는 기억 검색으로.
3. **백업**: 학습된 LoRA 어댑터는 정기적으로 백업하세요.
4. **테스트**: 학습 후 반드시 추론 테스트를 수행하여 성격이 잘 반영되었는지 확인하세요.
5. **버전 관리**: 각 학습 버전을 명확히 구분하여 관리하세요.

## 10. 다음 단계

- [ ] 대화 로그 수집 (기억용 L2/L3 저장)
- [ ] 기억 검색 방식 구현·개선 (키워드/벡터, 임계값 등)
- [ ] Google Drive API 연동 (LoRA 백업, 선택)
- [ ] 학습 모니터링 (수동 재학습 시)
- [ ] A/B 테스트 (여러 LoRA 버전 비교, 선택)
