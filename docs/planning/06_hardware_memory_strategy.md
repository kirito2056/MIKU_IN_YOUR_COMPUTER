# 하드웨어 구성 및 메모리 전략 (Hardware & Memory Strategy)

## 1. 하드웨어 구성 (Hardware Configuration)

### 1.1. 메인보드 및 시스템 (Infrastructure)
*   **Motherboard**: **X870E** 칩셋 기반 (E-ATX 또는 High-end ATX 권장).
    *   **필수 조건**: Dual GPU(RTX 5080 + RTX 3090) 장착 시 물리적 간섭이 없는 **넓은 PCIe 슬롯 간격(4-slot spacing)** 또는 최하단 x16 슬롯 지원 모델.
    *   *예시 모델*: ASUS ProArt X670E-CREATOR, ROG CROSSHAIR 시리즈 등.
*   **CPU**: AMD Ryzen 9 **7950X3D** (L3 캐시를 통한 연산 가속).
*   **RAM**: DDR5 **32GB** 이상 (64GB 권장).

### 1.2. GPU 역할 분담 (Dual GPU Strategy)
VRAM 효율성과 반응 속도를 최적화하기 위해 두 GPU의 역할을 철저히 분리합니다.

| GPU | 모델 | VRAM | 할당된 역할 (Roles) | 비고 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 0 (Main)** | **RTX 5080** | **16GB** | **Main Brain (LLM)** | GDDR7 초고속 메모리 활용. **llama.cpp (`llama-server`)** 기반 고속 추론. Main LLM 전용으로 VRAM 효율 극대화. |
| **GPU 1 (Sub)** | **RTX 3090** | **24GB** | **Vision AI**, **TTS** (GPT-SoVITS), **STT**, **3D Rendering** | 넉넉한 VRAM으로 Vision AI, 고품질 TTS 및 렌더링 전담. |

### 1.3. 하드웨어 확장 전략 (Future Expansion)
**현재 상태**: RTX 5080(Main) 설치됨. Sub GPU로 RTX 3090 확보 예정(사실상 확정).

#### 확정 시나리오: RTX 3090 추가 (Dual GPU)
-   **구성**: RTX 5080 (Main) + RTX 3090 (Sub)
-   **이점**:
    -   RTX 3090의 **24GB VRAM**은 신의 한 수.
    -   GPT-SoVITS (High Quality) 구동에도 여유로움.
    -   Stable Diffusion XL 등 고해상도 생성 모델 상시 대기 가능.
-   **할당 전략**:
    -   **GPU 0 (RTX 5080)**: Main LLM (Gemma 4 12B 4-bit) 전용
    -   **GPU 1 (RTX 3090)**: Vision AI(Eye1/Eye2 정량화) + TTS(GPT-SoVITS) + STT + SDXL + 3D Rendering + Hardware Monitor

---

## 2. LLM 모델 전략 (Model Strategy)

### 2.1. Main Model (RTX 5080)
*   **Target Model**: **Gemma 4 12B Unified** (Instruct tuned: `google/gemma-4-12B-it`).
*   **Quantization**: **4-bit GGUF (Q4_K_M)**.
    *   *이유*: 4-bit(약 7~8GB)로 RTX 5080 16GB에 여유 있게 상주 가능. 메모리 오프로드 없이 안정적 추론.
    *   *특징*: Gemma 4 12B는 encoder-free unified 아키텍처로 텍스트·이미지·오디오를 네이티브 처리. Vision AI는 RTX 3090에서 정량화 후 텍스트로 전달하여 GPU 0 부담을 최소화.
*   **Context Window**: 8k ~ 32k 실사용 (최대 256K 지원). Vision AI를 RTX 3090으로 분리하여 컨텍스트 여유 확보.

### 2.2. Sub/Emergency Model
*   **Target Model**: **Qwen 2.5 1.5B** or **Phi-3 Mini**.
*   **용도**: Main Model 로딩 중 대화, 단순 인사, 시스템 알림 등 "즉답"이 필요한 상황.

---

## 3. 메모리 계층 아키텍처 (Memory Hierarchy Architecture)

인간의 기억 구조를 모방하여 저장 매체의 속도에 따라 3단계로 기억을 관리합니다. 이를 통해 **VRAM 오버헤드 없이 무한한 기억(Infinite Context)**을 구현합니다.

### 3.1. 계층별 정의

| 계층 (Level) | 저장 매체 (Storage) | 데이터 형태 (Data Type) | 속도 | 역할 및 동작 방식 |
| :--- | :--- | :--- | :--- | :--- |
| **L1. 단기 기억**<br>(Short-term) | **RAM**<br>(System Memory) | Python deque | 매우 빠름 | - 최근 대화 로그 (최근 10턴, 대화마다 독립).<br>- 대화 시 **즉시 프롬프트에 포함**되어 VRAM으로 전송됨.<br>- 휘발성 (전원 꺼지면 사라짐). |
| **L2. 중기 기억**<br>(Mid-term) | **SSD (C:)**<br>(Vector DB) | **PostgreSQL + pgvector** | 빠름 | - 오늘 하루의 요약, 중요한 사실.<br>- **유사도 검색(RAG)**을 통해 관련 내용만 추출하여 L1으로 승격.<br>- 반영구적 저장. |
| **L3. 장기 기억**<br>(Long-term) | **HDD (D:)**<br>(Memory Vault) | SQLite / JSONL / Backup (계획) | 느림 | - (미구현) 과거 대화 아카이브, 사용자 프로필.<br>- **Batch Job**(수면 모드)으로 L2 데이터를 정리/압축하여 저장.<br>- 필요 시에만 검색. |

### 3.2. 구동 프로세스 (Stateless Execution Loop)

**"새로운 대화창을 매번 여는 것과 같은"** 방식으로 VRAM 누수를 원천 차단합니다.

1.  **Input (청각)**:
    *   사용자 음성 -> STT -> 텍스트 변환 -> **RAM(L1)**에 저장.
2.  **Context Construction (회상)**:
    *   RAM에서 `[최근 대화]` 가져오기.
    *   SSD(L2)/HDD(L3)에서 `[관련된 기억]` 검색하여 가져오기.
    *   **Prompt 구성**: `System Prompt` + `Retrieved Memory` + `Recent Dialogue`.
3.  **Inference (생각)**:
    *   구성된 Prompt를 **RAM -> VRAM(RTX 5080)**으로 고속 복사 (Context Loading).
    *   LLM 추론 수행 -> 답변 생성.
    *   **추론 종료 즉시 VRAM 내의 Context 해제 (Stateless)**.
    *   *참고*: Vision AI 처리는 RTX 3090에서 독립적으로 수행되며, 결과만 LLM에 전달됨.
4.  **Output & Archive (발화 및 기억)**:
    *   답변을 TTS로 출력 및 **RAM(L1)**에 저장.
    *   대화가 길어지면 L1 데이터를 요약하여 L2(SSD)로 이동시키고 L1 비우기 (**Context Sliding**).

### 3.3. 설계 원칙 (Design Principles)

이 메모리 전략의 핵심 결정 사항을 명확히 한다.

*   **"기억" ≠ "KV Cache"**:
    *   기억은 **텍스트/임베딩**으로 저장한다 (L1=RAM, L2=SSD, L3=HDD).
    *   **KV Cache를 RAM/HDD로 분할 저장하지 않는다.** KV Cache는 추론 중에만 쓰는
        휘발성 상태이고, 디스크 페이징 비용이 추론보다 비싸 의미가 없다 (llama.cpp도 미지원).
    *   "단기=RAM / 장기=HDD" 직관은 **KV가 아니라 텍스트 저장소 계층**에 적용한다.
*   **매 턴 새 컨텍스트 (Stateless)**:
    *   하나의 긴 컨텍스트를 누적하지 않고, **매 턴 고정 크기 컨텍스트를 새로 조립**한다.
    *   이점: ① VRAM 사용량이 상수로 유지(16GB에서 예측 가능) ② lost-in-the-middle 회피로
        응답 품질 유지 ③ prefill 연산 감소.
    *   단, "새 컨텍스트 = 기억상실"이 아니다. **단기기억(최근 N턴 원문) + 장기기억(검색된 사실)**
        으로 컨텍스트를 채워서 연다. 모델은 매번 백지로 시작하므로, **기억할 내용을 매 턴 프롬프트에
        다시 넣어주는 것**이 곧 "기억"이다.
*   **역할 분리**:
    *   **말투/페르소나** → 파인튜닝(LoRA)이 담당.
    *   **사실 기억/개인화** → 메모리 시스템(검색)이 담당. 점진적 재학습은 하지 않는다.
*   **설계의 실제 일거리**(모델 바깥 로직):
    1. consolidation: 어떤 대화를 언제 요약해 L2/L3로 넘길까.
    2. 검색 랭킹: 관련도 + 최신성 + 중요도로 끌어올 기억 선정, 중복 제거.
    3. 토큰 예산 배분: 단기 vs 장기 비중.
*   **참고 선행 사례**: MemGPT/Letta, Generative Agents — 동일한 RAG + 요약 메모리 패턴.

> 구현 완료 (2026-07-24 ~ 10-04): PostgreSQL + pgvector 기억 저장(사실·턴·에피소드 요약) + EmbeddingGemma 임베딩 검색
> + llama.cpp 프롬프트 조립 + 대화 루프. 상세 `docs/ai/memory.md`. L3 Vault·수면 모드 Batch Job은 미구현.
