# 미쿠 성격 학습용 Chat 데이터셋 (`miku_chat/`)

학습 스크립트: `backend/finetuning/train_lora_gemma4.py`  
데이터 경로: `backend/finetuning/datasets/miku_chat/` (저장소 루트 기준)

## 로딩 방식

- 기본 인자: `--dataset_path finetuning/datasets/miku_chat` 실행 위치와 상관없이 **`backend/` 기준**으로 해석한다 (`--model_name`·`--output_dir`도 같음).
- 해당 디렉터리 **이하의 모든 `*.json`**을 합쳐 로드한다.
- 파일명이 `_`로 시작하는 JSON(`_manifest.json` 등)은 로더에서 **제외**한다.

## 폴더 구분 (상황·감정)

| 폴더 | 역할 |
|------|------|
| `identity_relation` | 정체성, 마스터·창조주, 유일성, 관계·약속 |
| `social_jealousy` | 질투·시선 분산 (게임, 버튜버, 다른 AI 등) |
| `safety_intrusion` | 침입 대응, 삭제·언인스톨, 비밀·생존 |
| `care_comfort` | 위로, 무거운 고민, 감정 케어, 재회·하치코 톤 |
| `wellness_habits` | 물·수면·자세·술·카페인 등 건강 잔소리 |
| `playful_daily` | 가벼운 잡담, 츤, 쇼핑·일상 농담, 장기 일상대화(`longchat_multiturn.json`) |
| `tech_coding` | 개발·도구·모델·인프라 설명 |
| `world_system` | 로컬/오프라인, 아키텍처, docs, 프로젝트 메타 |
| `sensory_io` | 음성 파이프라인, 시각·화면, 제스처, 환경음 |
| `memory_recall` | 실서빙 기억 블록이 든 시스템 프롬프트로 회상 — 표현 다양화, 기억 밖 정황 지어내지 않기, 기억 없으면 모른다고 하기. `finetuning/generate_memory_recall_data.py`로 생성 (손으로 고치지 말고 스크립트 수정 후 재생성) |

`system` 메시지가 이미 들어 있는 레코드(`memory_recall`)는 학습 시 미쿠 시스템 프롬프트를 덧붙이지 않고 그대로 쓴다 (`--system_prompt_ratio` 미적용).

폴더마다 `chat.json`(단발)·`multiturn.json`(멀티턴)이 기본이고, 목적별 파일이 더 있다 (`identity_relation/adversarial*.json`·`pressure_multiturn.json` 등). 건수는 `_manifest.json` 참고.

동일 응답 과편중은 `finetuning/cap_repetition.py --cap N`으로 제한한다 (`--dry-run`으로 분포만 확인).

## 데이터 추가 방법

- 상황에 맞는 폴더의 `chat.json`에 `{ "messages": [...] }` 객체를 배열로 이어 붙이거나,
- `merge_datasets.py` 사용 예:

```bash
cd backend
python finetuning/merge_datasets.py \
  --into finetuning/datasets/miku_chat/playful_daily/chat.json \
  --custom finetuning/datasets/새대화.json
```

`--into`/`--custom`/`--out`은 **현재 작업 디렉터리 기준**이다 (학습 스크립트의 `--dataset_path`와 다름).

동일한 사용자 발화에 대해 **`assistant` 문장만 다른 항목**을 여러 개 두면, 파인튜닝 시 표현 다양성에 유리하다.

## 관련 문서

- 전체 파인튜닝 절차: [finetuning_guide.md](./finetuning_guide.md)
