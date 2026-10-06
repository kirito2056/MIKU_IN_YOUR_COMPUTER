# Gemma 4 메타데이터 수정 가이드

Gemma 4(및 Hugging Face 모델)와 관련된 메타데이터는 아래와 같이 수정할 수 있습니다.

---

## 0. "넌 사용자를 도와주는 채팅 AI야" 같은 문구 (시스템 프롬프트 느낌)

그런 **역할을 정해 주는 문장**은 보통 두 군데에서 올 수 있습니다.

1. **모델 학습 시**  
   Instruct 계열 모델(Gemma-IT 등)은 학습할 때 “You are a helpful assistant” 같은 지시가 포함된 데이터로 훈련돼 있어서, **별도 문구 없이도** 도우미처럼 답하는 경향이 있습니다. 즉 “도와주는 AI” 느낌은 **모델 안에 이미 들어 있는 것**에 가깝습니다.

2. **채팅 템플릿 / 시스템 메시지**  
   일부 모델·서비스는 `tokenizer_config.json`의 **채팅 템플릿**에 고정 문구를 넣거나, 매 대화마다 **system 메시지**로 “넌 ~ AI야”를 붙입니다.

**Gemma 4 채팅 템플릿은 `system` 역할을 지원합니다.** 이 프로젝트는 학습·서빙 모두 `{"role": "system", ...}` 메시지를 쓴다.

- **학습**: `train_lora_gemma4.py`가 `--system_prompt_ratio` 비율만큼 샘플에 `MIKU_SYSTEM_PROMPT`(`backend/services/persona.py`)를 system 메시지로 넣는다. `memory_recall` 데이터는 기억 블록이 든 system 메시지를 그대로 쓴다.
- **서빙**: `llamacpp_service.py`(기억 없는 경로)와 `memory_service.py`(기억·상황 분석 블록을 붙인 시스템 프롬프트)가 system 메시지로 넣는다.

템플릿 자체를 바꾸고 싶으면 LoRA/모델과 함께 쓰는 **토크나이저**의 `tokenizer_config.json` 안 `chat_template`을 Jinja2로 수정한다. 다만 GGUF로 변환하면 템플릿이 GGUF 메타데이터에 들어가므로, 변환 전에 고쳐야 llama-server에 반영된다.

## 1. 수정 가능한 메타데이터 종류

### 1.1. 모델 디렉토리 내 파일 (로컬 모델만)

모델을 로컬에 다운로드한 경우(`backend/models/Gemma4_12B/`), 해당 폴더 안의 JSON 파일을 직접 편집할 수 있습니다.

| 파일 | 용도 | 수정 시 주의 |
|------|------|--------------|
| `config.json` | 모델 구조, hidden size, layer 수 등 | 값을 잘못 바꾸면 로딩 실패. 주로 `model_type`, `torch_dtype` 등 참고용으로만 변경 권장. |
| `tokenizer_config.json` | **채팅 템플릿**(`chat_template`), 특수 토큰, 채팅 포맷 | 대화 포맷을 바꾸고 싶을 때 수정. Jinja2 문법 사용. |
| `generation_config.json` | 기본 생성 옵션 (max_new_tokens, temperature 등) | 추론 시 기본값 변경 시 수정. |

**채팅 템플릿 참고**:

- 모델 턴은 `<|turn>model\n`으로 시작하고, thinking을 끈 서빙(`enable_thinking=False`)에서는 바로 뒤에 빈 thought 채널 `<|channel>thought\n<channel|>`이 붙는다. 학습 텍스트도 같은 형태로 렌더링한다 ([finetuning_guide.md](./finetuning_guide.md) §7.4 (5)).
- 템플릿 문법은 [Hugging Face 채팅 템플릿 문서](https://huggingface.co/docs/transformers/main/en/chat_template_advanced) 참고.

### 1.2. 프로젝트 LoRA 메타데이터 (`metadata.json`)

파인튜닝 시 출력 디렉토리에 **자동으로** 저장됩니다.

- **위치**: `backend/models/outputs/miku_gemma4_vN/metadata.json`
- **내용**: 베이스 모델, 데이터셋 경로, 에포크, 배치·누적, 학습률, LoRA 설정, 시퀀스 길이, 시스템 프롬프트 비율, 응답 템플릿, 학습 일시 등
- **수정**: 학습 후 JSON 파일을 직접 열어서 메모, 데이터셋 설명 등을 추가해도 됩니다.

예시 (v6 기본값):

```json
{
  "gemma_version": 4,
  "base_model": "models/Gemma4_12B",
  "dataset_path": "datasets/miku_chat",
  "num_epochs": 2,
  "batch_size": 1,
  "grad_accum": 8,
  "learning_rate": 0.0002,
  "lora_r": 32,
  "lora_alpha": 64,
  "max_seq_length": 320,
  "system_prompt_ratio": 0.5,
  "seed": 42,
  "use_4bit": true,
  "response_template": "<|turn>model\n<|channel>thought\n<channel|>",
  "trained_at": "2026-10-04T12:00:00Z"
}
```

여기에 `"note": "v6 반례 데이터 반영"` 같은 필드를 추가해 두면 나중에 버전 관리에 유용합니다.

## 2. 토크나이저만 수정해서 저장하기 (채팅 포맷 변경)

모델 가중치는 그대로 두고, **채팅 포맷만** 바꾸고 싶다면 프로세서를 로드한 뒤 수정하고 저장하면 됩니다.

```python
from transformers import AutoProcessor

model_path = "models/Gemma4_12B"
processor = AutoProcessor.from_pretrained(model_path)

# 채팅 템플릿 변경 (필요 시)
# processor.chat_template = "..."  # Jinja2 문자열

out_dir = "models/outputs/miku_gemma4_vN"
processor.save_pretrained(out_dir)
```

학습 스크립트가 **LoRA 저장 경로**에 프로세서(토크나이저 포함)를 저장하므로, 해당 경로의 템플릿을 편집해도 병합(`scripts/merge_lora.py`) 이후 단계에 적용됩니다.

## 3. 요약

| 목적 | 수정 대상 |
|------|-----------|
| 대화 포맷/채팅 템플릿 변경 | 모델 또는 LoRA 출력 폴더의 `tokenizer_config.json` (GGUF 변환 전) |
| 추론 기본값 변경 | `generation_config.json` 또는 llama-server 요청 파라미터 (`llamacpp_service.py`) |
| 학습 이력/버전 관리 | `models/outputs/miku_gemma4_vN/metadata.json` (학습 시 자동 생성, 필요 시 필드 추가) |
| 모델 구조 관련 값 참고/변경 | `config.json` (변경 시 로딩 오류 가능성 있음, 신중히) |

**정리**: Gemma 4 메타데이터는 **수정 가능**합니다. 채팅 포맷은 `tokenizer_config.json`, 학습/버전 정보는 `metadata.json`을 활용하면 됩니다.
