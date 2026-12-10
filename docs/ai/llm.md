# LLM & Fallback Strategy

## 1. 메인 모델 (Main Brain)
-   **Model**: **Gemma 4 12B Unified** (Instruct tuned: `google/gemma-4-12B-it`) + 미쿠 LoRA v6 병합본 (`miku_gemma4_v6_Q4_K_M.gguf`).
-   **Size**: 12B (11.95B parameters, RTX 5080 16GB VRAM에 최적).
-   **Quantization**: GGUF Q4_K_M (6.87GB) — 변환 절차는 [gguf_deployment.md](./gguf_deployment.md).
-   **Context Window**: 기본 4096 (`LLAMA_CTX_SIZE`, 모델 최대 256K).
-   **Modalities**: 모델은 텍스트·이미지·오디오·비디오 네이티브 입력을 지원하지만, 현재 서빙은 텍스트만 쓴다 (비전은 MediaPipe 요약 텍스트로 주입).
-   **System Prompt**: `backend/services/persona.py`의 `MIKU_SYSTEM_PROMPT`(학습 기준 프롬프트) + `memory_service.render_system_prompt`가 붙이는 오늘 날짜·기억·에피소드·상황 분석 블록 → [memory.md](./memory.md).

## 2. 비상용 보조 모델 (Emergency Brain) — 계획, 미구현
-   **목적**: 메인 모델 오류(OOM, CUDA Error), 로딩 지연, 무거운 작업 중 대화 처리.
-   **Model**: **Qwen 2.5 1.5B** or **Phi-3 Mini**.
-   **특징**: 매우 가볍고 빠름. CPU로도 구동 가능.
-   **Trigger 조건**:
    -   메인 모델 응답 시간 > 5초.
    -   CUDA Out of Memory 예외 발생 시.
-   **대사 예시**:
    -   "잠깐만, 머리가 띵해..."
    -   "생각 정리 중이야, 기다려줘."

## 3. Serving Architecture
-   **Engine**: `llama-server` 바이너리 (llama.cpp). 백엔드(`services/llamacpp_service.py`)가 서브프로세스로 자동 기동하고 OpenAI 호환 API(`/v1/chat/completions`, SSE 스트리밍)로 호출한다. 맥은 `brew install llama.cpp`(Metal).
-   **임베딩**: EmbeddingGemma-300M Q8_0를 별도 `llama-server --embedding`(8091)으로 띄운다 (`services/embedding_service.py`).
-   **생성 옵션**: Gemma 4 thinking 모드는 끔 (`enable_thinking: false`). 파서 실패(500)는 최대 2회 재시도.
-   **컨텍스트 맞추기** (2026-12-10): `chat_messages`·`chat_messages_stream`은 생성 요청과 같은 본문(`chat_template_kwargs`·`response_format`·`grammar`·LoRA 포함)을 `/apply-template`로 렌더링하고 `/tokenize`로 세어 `슬롯 컨텍스트 - max_new_tokens`에 맞춘다. 넘치면 오래된 이력을 사용자 발화로 시작하는 턴 단위로 제거하되, 들어가는 최근 턴은 최대한 남긴다. 마지막 사용자 발화부터의 현재 턴만으로도 넘치면 시스템 프롬프트에서 에피소드 기억, 사실 기억 순으로 항목을 뒤에서부터 하나씩 덜어 내고, 그래도 넘치면 미쿠의 기본 페르소나 뒤에 남은 블록(속마음 분석, 오늘 날짜·정직성 지시 등)을 뒤에서부터 제거한다. 선제 발화의 현재 상황 블록은 보존한다. 기억을 덜어 생긴 여유에는 최근 턴을 다시 채운다. 모두 줄여도 남은 컨텍스트가 요청한 출력 길이보다 짧으면 출력 길이를 줄인다. 이번 발화와 기본 페르소나(선제 발화면 현재 상황 블록 포함)만으로 컨텍스트를 가득 채우면 발화를 줄여 달라는 오류를 반환한다. REST 응답은 설명을 담은 HTTP 422다. 원래 이력과 이번 발화는 수정하지 않는다. 슬롯 컨텍스트는 매 요청 `/props`의 `default_generation_settings.n_ctx`를 쓰고 읽기 실패 시 `LLAMA_CTX_SIZE`를 쓴다. 템플릿·토큰 API 실패 시 UTF-8 바이트 수와 메시지당 128토큰의 여유로 보수적으로 계산한다. 해당 요청에서는 실패한 측정 API를 재시도하지 않는다.
-   transformers(HF 4-bit) 서빙 백엔드는 2026-10-05에 삭제했다. transformers는 파인튜닝·병합에만 쓴다.
