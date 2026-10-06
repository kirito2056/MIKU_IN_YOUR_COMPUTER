# 배포 및 개발 환경 설정 (Deployment & Setup)

## 1. 시스템 요구사항 (Prerequisites)
### Software
-   **OS**: Windows 11 (23H2 이상 권장). 맥은 llama.cpp(Metal)로 채팅 경로만 구동 확인.
-   **Python**: 3.10 ~ 3.12.
-   **Node.js**: 24.14.0.
-   **Docker Desktop**: PostgreSQL 17 + pgvector 컨테이너용 (네이티브 설치도 가능, `backend/db/README.md` 참고).
-   **llama.cpp CUDA 바이너리**: `llama.cpp/release-cuda/llama-server.exe` (없으면 PATH의 `llama-server`) → `docs/ai/gguf_deployment.md` §2.3
-   **FFmpeg**: 필수 (오디오 처리).

### Hardware Check
-   **GPU VRAM**: 16GB 권장 (Gemma 4 12B Q4_K_M 6.87GB + 임베딩 서버). 파인튜닝(QLoRA)도 RTX 5080 16GB 기준.
-   **Storage**: 여유 공간 100GB+ (모델 가중치 및 DB).

## 2. 설치 가이드 (Installation)

### A. Repository Clone
```bash
git clone https://github.com/your-repo/miku-in-your-computer.git
cd miku-in-your-computer
```

### B. Backend Setup
```powershell
python -m venv venv
./venv/Scripts/activate
# torch: RTX 5080(sm_120)은 cu128 빌드 필요 (파인튜닝용, 서빙에는 불필요)
pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 torchaudio==2.10.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r backend/requirements.txt
copy backend\.env.example backend\.env
```

- 서빙만 할 때(맥 등)는 `fastapi uvicorn websockets requests python-dotenv psycopg2-binary`만 있으면 된다.

### C. Frontend Setup
```bash
cd frontend
npm install --legacy-peer-deps
```

### D. Database Init
```bash
python scripts/dev_db.py           # docker compose up -d postgres → healthcheck 대기 → backend/.env 생성(없을 때) → 스키마 적용
python scripts/dev_db.py --reset   # DB volume 초기화 후 재생성
```

-   수동으로 하려면 `docker compose up -d postgres` 후 `cd backend && python db/apply_schema.py`.
-   호스트 포트는 기본 5433 (루트 `.env`의 `POSTGRES_HOST_PORT`), `backend/.env`의 `DATABASE_URL`과 맞춘다.

## 3. 모델 설정 (Model Setup)

### 3.1. 모델 배치
모든 경로는 `backend/` 기준이며 `backend/.env`로 바꿀 수 있다.

| 모델 | 기본 경로 | 확보 방법 |
| :--- | :--- | :--- |
| 미쿠 LLM (GGUF) | `models/miku_gemma4_v6_Q4_K_M.gguf` (`LLAMA_GGUF_PATH`) | 학습·변환 → `docs/ai/gguf_deployment.md` |
| 임베딩 | `models/embeddinggemma/embeddinggemma-300M-Q8_0.gguf` (`EMBED_GGUF_PATH`) | 수동 다운로드 |
| MediaPipe (비전) | `models/mediapipe/*.task` (`VISION_MODEL_DIR`) | `python scripts/download_vision_models.py` |
| GPT-SoVITS | `models/GPT-SoVITS-v3/` | 수동 다운로드, API는 별도 실행 (`TTS_API_URL`) |
| Gemma 4 12B 베이스 (학습용) | `models/Gemma4_12B` | `python scripts/download_gemma4_12b.py` |

-   **버전 관리**: Google Drive에 별도 저장 (모델 + 성격 메타데이터 압축)

### 3.2. 첫 실행
-   **첫 만남**: 프로젝트 개요(`docs/planning/01_project_overview.md`)의 "첫 만남" 시나리오 실행

## 4. 실행 (Running)
```powershell
cd backend; python main.py        # llama-server(8080)·임베딩 서버(8091) 자동 기동, API는 8000
cd frontend; npm run dev          # Vite
cd frontend; npm run electron:start
```

-   `electron:start`는 `dist/electron/main.js`를 실행하므로 처음이거나 `electron/*.ts`를 고쳤으면 `npx tsc -p electron`으로 먼저 컴파일한다.

-   **Prod Build**: `npm run build` (프론트 + Electron 메인 프로세스 빌드). 인스톨러 패키징은 아직 없음.

## 5. Docker
-   `docker-compose.yml`은 **PostgreSQL(pgvector)만** 띄운다. 백엔드·llama-server는 로컬에서 직접 실행.
-   `backend/Dockerfile`은 있지만 GPU·llama-server 구성이 없어 현재 실행 경로에는 쓰지 않는다.
