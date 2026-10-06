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
-   transformers(HF 4-bit) 서빙 백엔드는 2026-10-05에 삭제했다. transformers는 파인튜닝·병합에만 쓴다.
