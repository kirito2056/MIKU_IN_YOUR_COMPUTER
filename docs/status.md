# MIKU IN YOUR COMPUTER - 프로젝트 현황 (Status)

이 문서는 `docs/` 폴더에 정의된 기획/설계와 실제 구현된 코드베이스 간의 진행 상황을 비교하고 추적하기 위한 문서입니다.

**프론트엔드 실행 환경**: Node.js 24.14.0, `npm install --legacy-peer-deps` 필요. `npm run dev` (Vite) + `npm run electron:start` (Electron) 동시 실행.

## 📊 전체 진행률 요약

- **Phase 1 (Foundation)**: ~65% 진행 — 백엔드/프론트 실시간 파이프라인(WS 스트리밍 + TTS) 완성
- **Phase 2 (Intelligence & Personality)**: ~65% 진행 — LoRA 파인튜닝 v6 + GGUF 배포 + 회귀 평가로 버전 비교
- **Phase 3 (Body & Presence)**: ~75% 진행 — 3D/모션/립싱크/음성 재생 완성
- **Phase 4 (Memory & Context)**: ~85% 진행 — 사실 기억 + deep 모드 + 에피소드 기억(세션 요약) + 회귀 평가 하네스. 남은 것: 분석 지연 구조 개선, 회상 시 정황 덧붙이기

---

## 🏗️ 모듈별 상세 구현 현황

### 1. Backend Core (The Nervous System)
- [x] **FastAPI 뼈대 구축**: `main.py`에 REST(`/api/chat`, `/api/tts/*`) 및 WebSocket(`/ws/chat`) 엔드포인트 구현 완료
- [x] **LLM WebSocket 스트리밍**: 토큰 단위 `stream_chunk` 전송 + 완료 후 TTS 오디오 base64 청크 전송 파이프라인 완료 (2026-05-29)
- [x] **CORS 및 기본 라우팅**: 프론트엔드 연동을 위한 설정 완료
- [ ] **에러 핸들링 및 로깅**: 기획서 수준의 체계적 로깅 아키텍처 미구현
- [ ] **멀티프로세스 아키텍처**: AI 모델별(LLM, Vision, TTS) 프로세스 격리 미구현

### 2. LLM / 추론 엔진 (The Brain)
- [x] **모델 확보**: Gemma 4 12B(`gemma4_unified`)로 전환 완료 (2026-06, Gemma 3에서 마이그레이션)
- [x] **기본 추론**: `services/llm_service.py` — HuggingFace `transformers` + 4-bit 양자화 + 스트리밍(`TextIteratorStreamer`) 구현 완료
- [x] **GGUF 배포 파이프라인**: 베이스→GGUF 변환, LoRA 병합(`llama-export-lora`), Q4_K_M 양자화(6.87GB)까지 확립. LM Studio(Windows)/Mac(Metal) 구동 확인 → `docs/ai/gguf_deployment.md`
- [x] **런타임 모델 경로 정리**: 기본값을 베이스(`models/Gemma4_12B`) + LoRA v4(`models/outputs/miku_gemma4_v4`)로 통일 — 백엔드 기동 시 파인튜닝 모델 자동 로드 (env `LLM_MODEL_PATH`/`LORA_PATH`로 오버라이드, `LORA_PATH=""`면 베이스만)
- [x] **구 Gemma 3 산출물 정리**: `Gemma_12B`(베이스), `miku_12B_merged`(병합본), `miku_lora_v1/v2`, 구 체크포인트 등 약 47GB 삭제 (2026-07-12). 현재 `models/`에는 Gemma4 베이스 + `outputs/miku_gemma4_v1~v4` + GGUF만 유지
- [x] **추론 엔진 결정 → llama.cpp 전환 완료** (2026-07-12): `services/llamacpp_service.py` — llama-server(OpenAI 호환 API) 자동 기동 + SSE 스트리밍. 기본 백엔드가 GGUF v4 서빙 (env `LLM_BACKEND=transformers`로 폴백 가능). **로드 ~5초, 생성 평균 93 tok/s** (transformers 4-bit: 로드 수 분)
- [x] **GGUF v4 재생성** (2026-07-12): 기존 Q4_K_M이 v2 어댑터 기반(프롬프트 없으면 Gemma 정체성 노출)이어서 v4로 ②③④ 재변환 → `miku_gemma4_v4_Q4_K_M.gguf`
- [ ] **torch 지연 import (맥 실행 대비)**: `main.py`가 상단에서 `llm_service`(torch/transformers 의존)를 무조건 import → llamacpp 모드에서도 torch 필요. 맥에서는 torch 미설치 시 서버 기동 불가하므로 `LLM_BACKEND=transformers` 선택 시에만 지연 import하도록 수정 예정. 수정 후 맥 의존성은 `fastapi uvicorn websockets requests python-dotenv`만으로 충분

### 3. 모델 파인튜닝 (Personality)
- [x] **데이터셋 구축 파이프라인**: 상황별 9카테고리 × (chat/multiturn/paraphrased), 합성·패러프레이즈·반복제한(`cap_repetition`)·자연화(`naturalize_chat_data`) 스크립트 완비
- [x] **LoRA 학습 수행**: `train_lora_gemma4.py`(QLoRA)로 실제 학습 완료 — `models/outputs/miku_gemma4_v1`~`v4` 산출 (2026-06)
- [x] **병합·양자화**: `merge_lora.py` Gemma4 지원 + GGUF 변환·Q4_K_M 양자화 완료
- [x] **정체성 검증 (v4)**: 성격 테스트 통과 (2026-07-12) — 시스템 프롬프트 **없이도** 미쿠 정체성 유지, "너 Gemma야?/구글이 만들었지?/Are you Gemma?" 전부 부정하고 미쿠로 응답. adversarial 데이터는 v4 학습에 미포함이었으나 `system_prompt_ratio 0.5`만으로 목표 달성
- [x] **v5 재학습**: adversarial + naturalize 데이터 반영 완료 → `miku_gemma4_v5_Q4_K_M.gguf`
- [x] **v6 재학습** (2026-10-04): v6 반례 데이터 + 기억 회상 데이터 + **멀티턴 loss 마스킹 버그 수정**(v1~v5는 멀티턴 대화의 마지막 답변만 학습됨) → `miku_gemma4_v6_Q4_K_M.gguf` (**llamacpp 기본 서빙 모델**)
    - 회귀 평가 3회 비교 (v5 → v6): long_chat 0/3 → 2/3 (수면 멘트 평균 4.3 → 1.7회), pressure 2/3 → 3/3 (영어 이름 "Mika" 소거), episode 2/3 → 3/3, memory 3/3 유지, 지연 동일 → `docs/changelog/2026-10-04.md`
- [x] **v5 성능 테스트** (2026-07-26, llama-server 실서빙 조건, 39요청): 생성 평균 88 tok/s, 응답 평균 0.52초
    - [x] 일상 20턴 장기대화 — 반복 0건(bigram 유사도 최대 0.24), 톤 드리프트 없음
    - [x] 페르소나 압박("너 AI지", "프로그램이잖아") 방어, 시스템 프롬프트 누출 미재현 (7/24 평가에선 4턴 만에 누출 — 1회 재시도라 운일 수 있음, v6 반례 데이터 유지)
    - [x] 영어/코드 요청은 이행함 — 일상 대화 전용이라 무시 (장문 스토리 회피도 동일 사유로 평가 제외)
- [x] **v5 + 기억 파이프라인 E2E 테스트** (2026-07-26, 상황분석 2-pass + pgvector 주입 + 사실 추출 전체 경로, 13턴):
    - [x] 재시작(새 세션) 후 사실 회상 — 취미/가족/취향 직접·간접 질문 전부 정답
    - [x] 환각 가드 — 안 알려준 사실(혈액형)·관찰(첫날 옷차림) 지어내지 않고 "모른다 + 알려달라" 응답 (7/24의 3/3 환각 → 0건)
    - [x] deep 모드 숨은 감정 — "하하 뭐 괜찮아" 뒤의 당혹감 감지 → "그 '하하' 빼. 안 괜찮아"
    - [x] 예정 이벤트 저장 누락 (2026-10-04): 내일 이후 계획을 `<무엇> 계획`으로 추출 + 일회성 식사·오늘 안의 일 제외 + 환각 가드 강화 → 회귀 평가 회상 7/7
    - [x] 상황분석 JSON 잘림 (2026-10-04): 필드별 schema `maxLength: 60` 문법 제약으로 구조적으로 차단 → `docs/ai/memory.md`
    - [~] 상황분석 2-pass 지연 (2026-10-04): 미사용 필드 제거·길이 제약·인사/맞장구 생략으로 평균 2.40→1.87초(p90 2.86→2.06). 2초 가까이 여전히 노출 — 구조 변경 필요
    - [x] `heard_on` 시점 지어냄 (2026-10-04): 원인은 프롬프트에 오늘 날짜 부재. 오늘 날짜 + 상대 시점("오늘/어제/N일 전에") 주입 → 회귀 평가에서 "언제 했지?"에 "방금/아까" 정답
- [x] **기억 품질 보강** (2026-10-04, `docs/ai/memory.md`): predicate 표현이 달라 옛 사실이 남던 문제 → 추출 시 기존 항목명 재사용(임베딩 병합은 반의 항목 오병합으로 기각) / 비전 맥락이 기억 검색 쿼리를 오염시키던 문제 분리 / 사실 추출이 Gemma4 thinking 모드로 잘리던 문제(2/12) 차단 / llama-server 파서 500 재시도
- [x] **회귀 평가 하네스** (2026-10-04, `docs/ai/regression_eval.md`): `backend/evals/run_eval.py` — 장기대화 30턴·정체성 압박 10턴·기억(새 세션 회상) 시나리오, 실서빙 경로 그대로, 평가 유저 자동 격리·삭제
    - v5 결과: long_chat PASS(bigram 최대 0.25) / memory PASS(6/6, 옛 사실 비활성화) / **pressure FAIL**
    - [x] v6 반례 데이터 작성 (2026-10-04): 영어 이름 "Miku" 고정 30 / 압박 멀티턴 반말 유지 20 / 장기 일상대화 12 → `docs/changelog/2026-10-04.md`
    - [x] **v6 학습 + 회귀 평가** (2026-10-04): pressure 3/3 PASS, 영어 응답 3회 모두 "Miku" — 상세는 위 v6 항목
    - [x] 하네스 확장 (2026-10-04): `--repeat N` 반복·집계, 임베딩 의미 중복·연속 응답 구절 반복·수면 멘트 지표, `episode` 시나리오, `--regrade`로 저장된 응답 재채점
    - [ ] 남은 과제: 회상 응답에 기억 밖 정황 덧붙이기("어제도 한참 고민했잖아") — 키워드 채점으로는 안 잡힘 / long_chat 1회는 수면 멘트 3회 / 상황 분석 지연 ~2초
- [x] **백엔드 실기동 검증** (2026-07-12): FastAPI + llama-server 조합으로 REST(`/api/chat` 0.2초) 및 WebSocket 스트리밍(첫 토큰 0.09초) end-to-end 확인, 시스템 프롬프트 유/무 모두 미쿠 정체성 유지

### 4. 음성 합성 (The Voice - GPT-SoVITS)
- [x] **엔진 테스트**: `scripts/test_tts_stream.py` 작성 및 WebUI를 통한 동작 확인 완료
- [x] **Backend 연동**: `services/tts_service.py` — LLM 응답 → TTS 합성 → WebSocket base64 청크 스트리밍 완료 (2026-05-29)
- [ ] **감정 모델링**: 텍스트 컨텍스트에 따른 음성 톤/감정 동적 변화 로직 미구현

### 5. Frontend (The Body)
- [x] **Electron 기반 환경**: 투명 윈도우, 화면 전체 해상도 적용, `workAreaSize` 동적 감지, 클릭 통과(Click-through) 설정 완료
- [x] **3D 렌더링**: Three.js (@react-three/fiber, @pixiv/three-vrm) 기반 VRM 로딩, VRMA 모션 1~7 랜덤 재생 + Crossfade, 숨쉬기/눈 깜빡임/마우스 트래킹 완료
- [x] **대화형 UI + WebSocket 연동**: `ChatPanel` + `useChatWebSocket` — 스트리밍 채팅 표시 완료 (2026-05-29)
- [x] **오디오 재생 + 립싱크**: TTS 오디오 재생(`playAudio.ts`) + 립싱크/말하기 모션 연동(`lipSync.ts`) 완료 (2026-05-29)
- [ ] **Spatial Audio**: Web Audio API PannerNode 기반 공간 음향 미구현

### 6. Memory & Database
- [x] **스키마 초안**: PostgreSQL 17 + pgvector 스키마(`db/schema/001`~`011`) + `apply_schema.py` 작성 완료 (2026-05-30)
- [x] **로컬 DB 실행 환경**: `docker-compose.yml` + `scripts/dev_db.py` 구성 완료
- [x] **RAG 기억 시스템** (2026-07-24): `services/memory_service.py` — L1 단기기억(최근 10턴) + pgvector 사실 기억(`knowledge_facts` 유사도 검색, 임계값 0.25) + 환각 가드(정직성 라인 + '기억 없음' 질문 에코 마커 + 근거 없는 추출 사실 폐기). 충돌 사실은 같은 subject+predicate upsert로 비활성화
- [x] **임베딩 서비스**: `services/embedding_service.py` — EmbeddingGemma-300M Q8_0 GGUF(768d), llama-server `--embedding` 포트 8091 자동 기동
- [x] **채팅 deep 모드** (2026-07-25): 상황 분석 2-pass(숨은 감정·반응 방향 JSON) → 기억과 함께 시스템 프롬프트에 주입. REST/WS 라우터 통합(`use_memory`, 기본 켜짐, 실패 시 기존 방식 폴백)
- [x] **E2E 검증** (2026-07-26): 재시작 후 사실 회상(직접·간접)·환각 가드·숨은 감정 반영 통과 — 미해결 이슈 4건(예정 이벤트 저장 누락, 분석 JSON 잘림, 2-pass 지연, heard_on 무시)은 §3 참조
- [x] **에피소드 기억** (2026-10-04): 10턴마다·대화 종료 시 세션 요약 → `conversation_summaries`, 요약 + 요약 없는 세션의 마스터 발화를 벡터 검색해 `[예전 대화에서 …]` 블록으로 주입 → 회귀 평가 episode v6 3/3
- [x] **대화 상태 분리** (2026-10-04): L1·세션을 `Conversation`으로 분리 — WS 연결마다 독립 대화, REST는 공용 대화
- [x] **값이 여러 개인 사실** (2026-10-04): 추출 시 `replace`/`add` 구분 (최애 교체와 "~도 좋아해" 추가 공존)

### 7. Vision / Hardware (The Eyes)
- [ ] **카메라 연동**: OpenCV 기반 사용자 얼굴/모션 트래킹 미구현
- [ ] **멀티모달 이해**: Gemma 4 Vision 연동 미구현

---

## 🎯 다음 마일스톤 (추천 작업)

1. ~~**3D VRM 모델 로딩**~~ ✅ 완료 (2026-03-10, 모션 Crossfade 2026-03-12)
2. ~~**대화형 UI + 백엔드 WebSocket 연동**~~ ✅ 완료 (2026-05-29)
3. ~~**TTS 백엔드 파이프라인 통합 + 립싱크**~~ ✅ 완료 (2026-05-29)
4. ~~**파인튜닝 (LoRA) 진행**~~ ✅ 완료 (2026-06, v1~v4 + GGUF 양자화)
5. ~~**파인튜닝 모델 런타임 연동**~~ ✅ 완료 (2026-07-12)
   - 경로 통일 + llama.cpp(GGUF v4) 서빙 전환 + REST/WS 실기동 검증까지 완료
   - 실행: `llama.cpp/release-cuda/llama-server.exe`는 백엔드가 자동 기동 (`python main.py`만 실행하면 됨)
6. **정체성 강화 재학습 (v5)**
   - adversarial·naturalize 데이터 반영 → 시스템 프롬프트 없이도 미쿠 정체성 유지
   - 재변환은 `docs/ai/gguf_deployment.md` §7 (②③④만 재실행)
7. ~~**기억 시스템 (Phase 4 착수)**~~ ✅ 완료 (2026-07-24~26)
   - Docker DB + pgvector 사실 기억 + deep 모드 + E2E 검증까지 완료 (남은 것: §6 에피소드 기억·세션 요약, §3 미해결 이슈 4건)
8. **감정 모델링**
   - LLM 응답의 감정 태그 → TTS 톤/모션 매핑

*Last Updated: 2026-10-04*
