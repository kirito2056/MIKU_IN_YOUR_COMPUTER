# MIKU IN YOUR COMPUTER - 프로젝트 현황 (Status)

이 문서는 `docs/` 폴더에 정의된 기획/설계와 실제 구현된 코드베이스 간의 진행 상황을 비교하고 추적하기 위한 문서입니다.

**프론트엔드 실행 환경**: Node.js 24.14.0, `npm install --legacy-peer-deps` 필요. 개발은 `npm run dev` (Vite) + `npm run electron:dev` 동시 실행, 빌드본은 `npm run build` 후 `npm run electron:start` (`app://miku` 스킴으로 dist 로드).

## 📊 전체 진행률 요약

- **Phase 1 (Foundation)**: ~65% 진행 — 백엔드/프론트 실시간 파이프라인(WS 스트리밍 + TTS) 완성
- **Phase 2 (Intelligence & Personality)**: ~65% 진행 — LoRA 파인튜닝 v6 + GGUF 배포 + 회귀 평가로 버전 비교
- **Phase 3 (Body & Presence)**: ~80% 진행 — 3D/모션/립싱크/음성 재생 + 웹캠 비전(Eye1) 완성
- **Phase 4 (Memory & Context)**: ~90% 진행 — 사실 기억 + deep 모드 + 에피소드 기억(세션 요약) + 회귀 평가 하네스 + 정황 판정기. 남은 것: 회상 정황 덧붙이기 잔여분(v7 데이터)

---

## 🏗️ 모듈별 상세 구현 현황

### 1. Backend Core (The Nervous System)
- [x] **FastAPI 뼈대 구축**: `main.py`에 REST(`/api/chat`, `/api/tts/*`, `/api/vision/*`, `/`, `/health`), 비전 모니터 페이지(`GET /vision`) 및 WebSocket(`/ws/chat`) 엔드포인트 구현 완료
- [x] **LLM WebSocket 스트리밍**: 토큰 단위 `stream_chunk` 전송 + 완료 후 TTS 오디오 base64 청크 전송 파이프라인 완료 (2026-05-29)
- [x] **CORS 및 기본 라우팅**: 허용 출처 목록(`ALLOWED_ORIGINS`, 기본 Vite·Electron)만 허용 + WS 연결 시 Origin 검증 + 클라이언트 끊김 시 스트림 취소 (2026-10-05)
- [x] **이벤트 루프 블로킹 제거** (2026-10-05): 비전·TTS·기억 호출을 스레드로 분리
- [ ] **에러 핸들링 및 로깅**: 기획서 수준의 체계적 로깅 아키텍처 미구현
- [ ] **멀티프로세스 아키텍처**: AI 모델별(LLM, Vision, TTS) 프로세스 격리 미구현

### 2. LLM / 추론 엔진 (The Brain)
- [x] **모델 확보**: Gemma 4 12B(`gemma4_unified`)로 전환 완료 (2026-06, Gemma 3에서 마이그레이션)
- [x] **GGUF 배포 파이프라인**: 베이스→GGUF 변환, LoRA 병합(`llama-export-lora`), Q4_K_M 양자화(6.87GB)까지 확립. LM Studio(Windows)/Mac(Metal) 구동 확인 → `docs/ai/gguf_deployment.md`
- [x] **transformers 서빙 백엔드 삭제** (2026-10-05): `services/llm_service.py`·`run_chat.py`·`LLM_BACKEND` 스위치 제거 → 서빙은 llama-server 한 경로. transformers는 파인튜닝·병합(`train_lora_gemma4.py`, `merge_lora.py`, `test_model.py`)에만 사용. 2026-10-06에 `.env.example`의 `LLM_BACKEND`/`LLM_MODEL_PATH`/`LORA_PATH`도 정리
- [x] **구 Gemma 3 산출물 정리**: `Gemma_12B`(베이스), `miku_12B_merged`(병합본), `miku_lora_v1/v2`, 구 체크포인트 등 약 47GB 삭제 (2026-07-12). 현재 `backend/models/` (2026-10-10 기준):
  - 베이스·보조 모델: `Gemma4_12B`, `embeddinggemma`, `GPT-SoVITS-v3`, `mediapipe`, `Whisper_large_v3`
  - 학습 산출: `outputs/miku_gemma4_v1`~`v6`
  - GGUF: `gemma4_base_Q4_K_M`, `miku_base_f16`, `miku_gemma4_Q4_K_M`(v4 이전), `miku_gemma4_v4/v5/v6_Q4_K_M`, `miku_lora_f16`·`miku_lora_v4/v5/v6_f16`, `miku_merged_f16`·`miku_merged_v4/v5_f16`
  - [ ] 정리 후보: `Whisper_large_v3`는 서비스 코드(backend·frontend)에서 참조하지 않음. 구버전 GGUF(`miku_gemma4_Q4_K_M`, v4/v5, `miku_merged_*_f16` 각 약 22GB)도 v6 서빙 확정 후 정리 대상
- [x] **추론 엔진 결정 → llama.cpp 전환 완료** (2026-07-12): `services/llamacpp_service.py` — llama-server(OpenAI 호환 API) 자동 기동 + SSE 스트리밍. GGUF 서빙 — 현재 v6 (`LLAMA_GGUF_PATH`). **로드 ~5초, 생성 평균 93 tok/s** (당시 transformers 4-bit: 로드 수 분)
- [x] **GGUF v4 재생성** (2026-07-12): 기존 Q4_K_M이 v2 어댑터 기반(프롬프트 없으면 Gemma 정체성 노출)이어서 v4로 ②③④ 재변환 → `miku_gemma4_v4_Q4_K_M.gguf`
- [x] **torch 없이 서빙 (맥 실행 대비)**: 서빙 경로는 torch/transformers를 import하지 않음. 맥 의존성은 `fastapi uvicorn websockets requests python-dotenv` + 기억 기능용 `psycopg2`

### 3. 모델 파인튜닝 (Personality)
- [x] **데이터셋 구축 파이프라인**: 상황별 9카테고리 × (chat/multiturn) + adversarial·압박·장기대화·기억 회상 샤드. 남은 도구는 반복제한(`cap_repetition`)·병합(`merge_datasets`)·기억 회상 데이터 생성(`generate_memory_recall_data`)·평가 누수 점검(`check_eval_leakage`). 합성·패러프레이즈·자연화 생성 스크립트와 `paraphrased.json`, Gemma 3용 `train_lora.py`는 2026-10-05 삭제 (데이터는 이미 샤드에 반영)
- [x] **LoRA 학습 수행**: `train_lora_gemma4.py`(QLoRA)로 실제 학습 완료 — `models/outputs/miku_gemma4_v1`~`v4` 산출 (2026-06)
- [x] **병합·양자화**: `merge_lora.py`(Gemma 4 전용, 2026-10-06 Gemma 3 분기 제거) + GGUF 변환·Q4_K_M 양자화 완료
- [x] **학습·서빙 템플릿 일치** (2026-10-05): 학습 텍스트의 모델 턴을 서빙과 같은 빈 thought 채널 접두로 렌더링 + 회귀 평가 문장·사실이 학습 데이터에 섞이던 문제 제거(`check_eval_leakage.py`)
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
    - [x] 상황분석 2-pass 지연 (2026-10-04 → 10-06): 미사용 필드 제거·길이 제약·인사/맞장구 생략으로 평균 2.40→1.87초, 이어서 출력을 JSON → 두 줄 문법으로 바꿔 회귀 평가 기준 1.94→**0.74초**(p90 2.30→0.97) → `docs/changelog/2026-10-06.md`
    - [x] `heard_on` 시점 지어냄 (2026-10-04): 원인은 프롬프트에 오늘 날짜 부재. 오늘 날짜 + 상대 시점("오늘/어제/N일 전에") 주입 → 회귀 평가에서 "언제 했지?"에 "방금/아까" 정답
- [x] **기억 품질 보강** (2026-10-04, `docs/ai/memory.md`): predicate 표현이 달라 옛 사실이 남던 문제 → 추출 시 기존 항목명 재사용(임베딩 병합은 반의 항목 오병합으로 기각) / 비전 맥락이 기억 검색 쿼리를 오염시키던 문제 분리 / 사실 추출이 Gemma4 thinking 모드로 잘리던 문제(2/12) 차단 / llama-server 파서 500 재시도
- [x] **회귀 평가 하네스** (2026-10-04, `docs/ai/regression_eval.md`): `backend/evals/run_eval.py` — 장기대화 30턴·정체성 압박 10턴·기억(새 세션 회상) 시나리오, 실서빙 경로 그대로, 평가 유저 자동 격리·삭제
    - v5 결과: long_chat PASS(bigram 최대 0.25) / memory PASS(6/6, 옛 사실 비활성화) / **pressure FAIL**
    - [x] v6 반례 데이터 작성 (2026-10-04): 영어 이름 "Miku" 고정 30 / 압박 멀티턴 반말 유지 20 / 장기 일상대화 12 → `docs/changelog/2026-10-04.md`
    - [x] **v6 학습 + 회귀 평가** (2026-10-04): pressure 3/3 PASS, 영어 응답 3회 모두 "Miku" — 상세는 위 v6 항목
    - [x] 하네스 확장 (2026-10-04): `--repeat N` 반복·집계, 임베딩 의미 중복·연속 응답 구절 반복·수면 멘트 지표, `episode` 시나리오, `--regrade`로 저장된 응답 재채점
    - [x] 정황 판정기 (2026-10-06): Gemma 4 원본을 판정 모델로 회상 응답의 기억 밖 정황을 검출(`--judge-url`), 라벨 52건 기준 15/16 검출·오탐 1/36
    - [~] 회상 정황 덧붙이기 (2026-10-06): 회상 절제 라인 추가로 회차당 memory 1.7→0.7/7, episode 1.7→1.0/3. 남은 건 "언제 했지?"에 `아침에` 붙이기·에피소드 정황 → v7 반례 데이터 후보
- [x] **백엔드 실기동 검증** (2026-07-12): FastAPI + llama-server 조합으로 REST(`/api/chat` 0.2초) 및 WebSocket 스트리밍(첫 토큰 0.09초) end-to-end 확인, 시스템 프롬프트 유/무 모두 미쿠 정체성 유지

### 4. 음성 합성 (The Voice - GPT-SoVITS)
- [x] **엔진 테스트**: `backend/scripts/test_tts_stream.py` 작성 및 WebUI를 통한 동작 확인 완료
- [x] **Backend 연동**: `services/tts_service.py` — LLM 응답 → TTS 합성 → WebSocket base64 청크 스트리밍 완료 (2026-05-29). 참조 음원 경로는 프로젝트 기준 상대경로로 해석 (2026-10-05)
- [x] **감정별 참조 음원** (2026-10-13): 응답을 EmbeddingGemma로 한 번 임베딩해 감정(평소·신남·차분·시무룩)을 고르고 `backend/config/emotions.json`의 참조 음원으로 합성 → `docs/ai/voice.md` §4.3
- [x] **응답 태거** (2026-10-14): 응답 뒤 Gemma 4 원본(보조 llama-server 8092, 백엔드 자동 기동)이 동작 12종·감정 7종을 고름 → 감정은 `emotions.json`의 `tags`로 참조 음원에, 동작·감정은 `expression` 메시지로 프론트에. 실패·타임아웃·꺼짐이면 임베딩 선택으로 폴백 → `docs/ai/voice.md` §4.4
    - VRAM: v6+TTS+임베딩+앱에 원본까지 GPU로 올리면 16GB를 넘어 v6 프롬프트 처리가 초당 11~15토큰으로 무너짐 → 기본은 CPU 전용(`TAGGER_NGL=0`), 태깅 약 2초가 TTS 앞에 붙음
    - [ ] 원본 + v6 LoRA 한 서버로 합치기(태깅 0.25초·VRAM 약 7GB 절약) — 회귀 평가 재확인 필요

### 5. Frontend (The Body)
- [x] **Electron 기반 환경**: 투명 윈도우, 화면 전체 해상도 적용, `workAreaSize` 동적 감지, 클릭 통과(Click-through) 설정 완료
- [x] **3D 렌더링**: Three.js (@react-three/fiber, @pixiv/three-vrm) 기반 VRM 로딩, VRMA 모션 1~7 랜덤 재생 + Crossfade, 숨쉬기/눈 깜빡임/마우스 트래킹 완료
- [x] **대화형 UI + WebSocket 연동**: `ChatPanel` + `useChatWebSocket` — 스트리밍 채팅 표시 완료 (2026-05-29)
- [x] **오디오 재생 + 립싱크**: TTS 오디오 재생(`playAudio.ts`) + 립싱크/말하기 모션 연동(`lipSync.ts`) 완료 (2026-05-29)
- [x] **Electron 44·three-vrm 3.5 업그레이드 + 안정화** (2026-10-05): 창이 클릭을 가로채던 문제, 외부 탐색·새 창 열림 차단, 응답 대기 무한·말하는 중 중복 전송, 모션 액션 누적 수정
- [x] **응답에 맞는 모션** (2026-10-13): 같은 응답 임베딩으로 `frontend/src/motions.json`의 `cue`와 비교해 말하기 모션 선택, `special` 모션은 이 경로에서만 → `docs/frontend/character.md`
- [x] **응답 동작·표정** (2026-10-14): 태거 동작을 새 VRMA 없이 실행 — 끄덕·갸웃·고개숙임·시선피하기(머리·시선 가산), 손흔들기·박수·주먹(팔 방향 벡터 덮어쓰기), 윙크(`Blink_L/R`), 빙글·팔벌리기(기존 VRMA), 구석으로(모델 상자 이동) + 감정별 표정(말하는 동안, 립싱크 입 벌림만큼 약하게) → `docs/frontend/character.md`, `docs/frontend/overlay.md`
    - [ ] 앱에서 동작 모양 확인(특히 팔 동작 방향·손바닥, 표정 세기)
- [x] **시선 규칙** (2026-10-13): 눈 떨림(1~3초, 2~3°), 말하는 중엔 사용자 응시, 창 위에서 가끔 발밑 내려다보기
- [x] **창에서 내려오기** (2026-10-13): 서 있는 창이 최소화·최대화되거나 발밑이 가려지면 아래로 떨어져 기본 자리로 → `docs/frontend/overlay.md`
- [x] **유휴 발화 L1** (2026-10-13): 시간 기반 선제 발화(심야·점심·저녁·긴 침묵) + 빈도 제한, 디버그 `POST /api/idle/trigger` → `docs/planning/10_idle_behavior.md` §7
- [x] **유휴 행동 L2** (2026-10-14): 입력 공백(`GetLastInputInfo`)+웹캠 얼굴로 자리 비움·복귀·오래 집중 감지 → 비움 중 졸기, 10분 이상 비웠다 오면 복귀 인사, 집중 중 L1 억제, 디버그 `POST /api/idle/activity` → `docs/planning/10_idle_behavior.md` §8
- [ ] **Spatial Audio**: Web Audio API PannerNode 기반 공간 음향 미구현

### 6. Memory & Database
- [x] **스키마**: PostgreSQL 17 + pgvector 스키마(`db/schema/001`~`014`) + `apply_schema.py`(체크섬 기반 마이그레이션) — 2026-10-05 `014_drop_unused.sql`로 미사용 테이블 7개 삭제, 남은 테이블은 `users`·`chat_sessions`·`conversation_turns`·`conversation_summaries`·`knowledge_facts`
- [x] **로컬 DB 실행 환경**: `docker-compose.yml` + `scripts/dev_db.py` 구성 완료
- [x] **RAG 기억 시스템** (2026-07-24): `services/memory_service.py` — L1 단기기억(최근 10턴) + pgvector 사실 기억(`knowledge_facts` 유사도 검색, 임계값 0.25) + 환각 가드(정직성 라인 + '기억 없음' 질문 에코 마커 + 근거 없는 추출 사실 폐기). 충돌 사실은 같은 subject+predicate upsert로 비활성화
- [x] **임베딩 서비스**: `services/embedding_service.py` — EmbeddingGemma-300M Q8_0 GGUF(768d), llama-server `--embedding` 포트 8091 자동 기동
- [x] **채팅 deep 모드** (2026-07-25): 상황 분석 2-pass(숨은 감정·반응 방향 JSON) → 기억과 함께 시스템 프롬프트에 주입. REST/WS 라우터 통합(`use_memory`, 기본 켜짐, 실패 시 기존 방식 폴백)
- [x] **E2E 검증** (2026-07-26): 재시작 후 사실 회상(직접·간접)·환각 가드·숨은 감정 반영 통과 — 미해결 이슈 4건(예정 이벤트 저장 누락, 분석 JSON 잘림, 2-pass 지연, heard_on 무시)은 §3 참조
- [x] **에피소드 기억** (2026-10-04): 10턴마다·대화 종료 시 세션 요약 → `conversation_summaries`, 요약 + 요약 없는 세션의 마스터 발화를 벡터 검색해 `[예전 대화에서 …]` 블록으로 주입 → 회귀 평가 episode v6 3/3
- [x] **대화 상태 분리** (2026-10-04): L1·세션을 `Conversation`으로 분리 — WS 연결마다 독립 대화, REST는 공용 대화. 2026-10-06에 `prepare`로 대체된 `build_messages`/`analyze`/`build_system_prompt` 제거
- [x] **종료·트랜잭션 경합 수정** (2026-10-05): 기억 서비스 종료 순서·DB 트랜잭션 경합 + 필터 걸린 회상 결과 부족 문제
- [x] **값이 여러 개인 사실** (2026-10-04): 추출 시 `replace`/`add` 구분 (최애 교체와 "~도 좋아해" 추가 공존)

### 7. Vision / Hardware (The Eyes)
- [x] **웹캠 비전 (Eye1)** (2026-07-20): `services/vision_service.py` — OpenCV 직접 캡처 + MediaPipe Tasks(CPU) FaceLandmarker(표정·머리 pitch)/GestureRecognizer/PoseLandmarker(자세) + 조도·모션·얼굴 등장/이탈 이벤트 → `docs/ai/vision.md` §3.4
    - API: `POST /api/vision/start|stop|cameras`(`X-Miku-Client: 1` 필요), `GET /api/vision/preview(MJPEG)|state`, 모니터 페이지 `GET /vision`. 전체 비전 API와 모니터는 HTTP Basic 인증(`miku` / `VISION_API_TOKEN`)이 필요하며 비밀값이 없으면 503. `VISION_AUTOSTART`·`VISION_CAMERA_INDEX`·`VISION_FPS`(기본 15)·`VISION_MODEL_DIR`
    - 채팅 연동: 실행 중이면 `[시각] 웹캠: …` 요약을 유저 메시지 앞에 삽입 (기억 검색 쿼리에는 미포함)
- [ ] **멀티모달 이해**: Gemma 4 Vision(이미지 직접 입력)·화면 인식(Eye2) 미구현

---

## 🎯 다음 마일스톤 (추천 작업)

1. ~~**3D VRM 모델 로딩**~~ ✅ 완료 (2026-03-10, 모션 Crossfade 2026-03-12)
2. ~~**대화형 UI + 백엔드 WebSocket 연동**~~ ✅ 완료 (2026-05-29)
3. ~~**TTS 백엔드 파이프라인 통합 + 립싱크**~~ ✅ 완료 (2026-05-29)
4. ~~**파인튜닝 (LoRA) 진행**~~ ✅ 완료 (2026-06, v1~v4 + GGUF 양자화)
5. ~~**파인튜닝 모델 런타임 연동**~~ ✅ 완료 (2026-07-12)
   - 경로 통일 + llama.cpp(GGUF v4) 서빙 전환 + REST/WS 실기동 검증까지 완료
   - 실행: `llama.cpp/release-cuda/llama-server.exe`는 백엔드가 자동 기동 (`python main.py`만 실행하면 됨)
6. ~~**정체성 강화 재학습 (v5 → v6)**~~ ✅ 완료 (v5 2026-07-21, v6 2026-10-04 — 현역 서빙)
7. ~~**기억 시스템 (Phase 4)**~~ ✅ 완료 (2026-07-24~10-04)
   - 사실 기억 + deep 모드 + 에피소드 기억 + 회귀 평가 하네스까지 완료
8. ~~**웹캠 비전 (Eye1)**~~ ✅ 완료 (2026-07-20)
9. ~~**상황 분석 지연 개선**~~ ✅ 완료 (2026-10-06, 1.94 → 0.74초)
10. **회상 정황 덧붙이기 억제** — 판정기·절제 라인 완료 (2026-10-06). 남은 건 반례 데이터로 v7 학습
11. ~~**감정 모델링**~~ ✅ 1차 완료 (2026-10-13, 임베딩 유사도로 모션·참조 음원 선택), 2차 (2026-10-14, Gemma 4 원본 태거로 동작·감정 + 코드 동작·표정). 남은 것: 태거를 GPU로 올릴 서빙 구조(원본 + v6 LoRA)
12. ~~**유휴 행동 L1·L2**~~ ✅ 완료 (L1 2026-10-13, L2 2026-10-14). 다음은 L3(컨텍스트 플러그인)
13. **에러 핸들링·로깅 체계** — §1 미구현 항목

*Last Updated: 2026-10-14*
