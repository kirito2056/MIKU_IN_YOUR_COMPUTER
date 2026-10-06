# 전체 시스템 아키텍처 (System Architecture)

## 1. High-Level Diagram

```mermaid
graph TD
    User[사용자] -->|Voice/Gesture| Client[Frontend (Electron/React/Zustand)]
    User -->|Screen/Webcam| VisionService[Vision AI Service]
    
    subgraph "Local PC (RTX 5080 + RTX 3090)"
        Client -->|WebSocket/HTTP| Server[Backend (FastAPI)]
        
        VisionService -->|Event| Server
        
        Server -->|Prompt| LLM[Gemma 4 12B Miku GGUF (llama-server)]
        Server -->|Embed| EMB[EmbeddingGemma-300M (llama-server)]
        Server -->|Text| TTS[GPT-SoVITS Engine]
        Server -.->|Image Request (계획)| SD[Stable Diffusion]
        
        LLM -->|Response| Server
        TTS -->|Audio| Server
        SD -->|Image| Server
        
        Server -->|Store/Retrieve| DB[(PostgreSQL + pgvector)]
        Server -.->|Log (계획)| Vault[(Memory Vault - HDD)]
    end
    
    Server -->|Response/Action| Client
    Client -->|Render/Audio| User
```

실선은 구현, 점선은 계획. 비전(Eye1)은 현재 백엔드 프로세스 안의 스레드로 돈다.

## 2. 모듈별 기술 스택

### Frontend (The Body)
-   **Runtime**: **Electron** (투명 윈도우, 시스템 제어).
-   **Language**: **TypeScript** (v5.0+).
-   **Framework**: **React** + **Vite**.
-   **State Mgmt**: **Zustand** (전역 상태). 서버 데이터는 WebSocket 훅(`useChatWebSocket`)으로 직접 관리 — TanStack Query는 쓰지 않는다.
-   **3D Engine**: **Three.js** (@react-three/fiber) + `@pixiv/three-vrm` (VRM 모델, VRMA 모션).
-   **Audio**: Web Audio API (TTS 재생·립싱크 구현, Spatial PannerNode는 미구현).

### Backend (The Brain & Nervous System)
-   **Framework**: **FastAPI** (Python).
-   **Protocol**: WebSocket (실시간 대화), REST (설정/상태).
-   **Serving Engine**: **llama.cpp `llama-server`** (GGUF Q4_K_M, OpenAI 호환 API, 백엔드가 자동 기동). ExLlamaV2 계획은 폐기 (2026-07).
-   **Hardware Allocation**:
    -   **GPU 0 (RTX 5080)**: Main LLM (llama-server), Training.
    -   **GPU 1 (RTX 3090)** (계획): TTS (GPT-SoVITS), STT, 3D Rendering, Stable Diffusion, Eye2. Eye1은 현재 CPU MediaPipe.
-   **Process Mgmt**: LLM·임베딩은 llama-server 서브프로세스, TTS는 별도 GPT-SoVITS API 서버, 비전은 백엔드 내 스레드.

### AI Services (The Cortex)
-   **LLM Serving**: **llama.cpp** (`llama-server`, CUDA 빌드).
-   **Vision**: `OpenCV` (웹캠 캡처) + `MediaPipe` (얼굴·제스처·포즈, Eye1 구현). 소형 VLM(Eye2)은 계획.
-   **TTS**: **GPT-SoVITS** (High Quality Emotional TTS).
-   **STT**: `Faster-Whisper` (Local, 계획).
-   **Generation**: `Diffusers` (Stable Diffusion, 계획).

### Storage (The Memory)
-   **Database**: **PostgreSQL 17+** (Docker, `pgvector/pgvector` 이미지).
-   **Extensions**: `pgvector` (Vector Search, HNSW). 임베딩은 EmbeddingGemma-300M(768d).
-   **Storage Tiering**:
    -   **L1 (RAM)**: Short-term Context (최근 10턴).
    -   **L2 (SSD)**: Mid-term Memory & DB.
    -   **L3 (HDD)**: Long-term Archives (Vault, 계획).
