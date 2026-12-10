# 듀얼 비전 시스템 (Dual Vision System)

## 1. 구조
두 개의 '눈'을 통해 사용자와 환경을 인식합니다.

### Eye 1: Webcam (사용자 관찰)
-   **Face Recognition**: 주인(반가움) vs 낯선 사람(경계).
-   **Gesture**: 손 흔들기, 고개 끄덕임, 화면 가리기(Blind).
-   **Posture Check**: 거북목 감지 시 잔소리.
-   **Mimic Mode**: 거울 놀이 (표정 따라하기).
-   **Light Sensor**: 방 불 꺼짐 감지 -> 야광봉 모드.
-   **Ghost Check**: 허공에 얼굴 인식 시 공포 반응.

### Eye 2: Screen Capture (화면 인식)
-   **Game/IDE**: 게임 화면이나 코드 에디터 인식 -> 훈수.
-   **Browser URL**: 검색어 감지 -> 취향 훈수.

## 2. 프라이버시 필터 (추후 적용)
-   **Blur Logic**: 비밀번호, 카드번호 등 민감 정보 자동 블러 처리.
-   **Blind Gesture**: 손바닥으로 가리면 "안 볼게" 시전.

---

## 3. 구현: Vision 서비스 + Gemma 4 12B 연동

Eye1/Eye2 결과를 **정량화한 뒤 Gemma 4 12B에 텍스트로 넣어** 자연스러운 응답을 만든다. 프라이버시는 추후 적용.

### 3.1. 역할 분리

| 구성 | 역할 | 비고 |
|------|------|------|
| **GPU (RTX 5080)** | **Gemma 4 12B LLM 전담** (llama-server) | Vision 부하 없음 |
| **CPU (FastAPI 프로세스 내 스레드)** | **Eye1: MediaPipe Tasks** | 백엔드가 OpenCV로 웹캠을 직접 캡처 → 정량화 → 한 줄 요약 |

- 백엔드가 로컬에서 돌기 때문에 클라이언트가 프레임을 보내지 않는다 (`/api/vision/frame` 같은 업로드 API 없음).
- Gemma 4 12B에는 **픽셀이 아닌 정량화 결과(요약 문장)만** 전달한다.
- 이전 계획(두 번째 GPU RTX 3090에 Vision 전용 AI, 클라이언트가 프레임 POST)은 MediaPipe CPU 처리로 충분해 폐기.

### 3.2. 정량화(Structured Output) 정의

Gemma 4 12B는 **이미지를 직접 보지 않고**, Vision AI가 뽑은 **구조화된 데이터를 텍스트로** 받는다. 그래야 토큰 효율이 좋고, “지금 화면에 뭐가 보인다”를 안정적으로 반영할 수 있다.

#### Eye1 (Webcam) 스키마 예시

```json
{
  "source": "webcam",
  "faces": { "count": 1, "recognized_user": true, "expression": "neutral" },
  "gesture": "none | wave | nod | screen_cover",
  "posture": "normal | forward_head",
  "light": "normal | dark",
  "ghost": false
}
```

- **faces**: 인원 수, 주인 여부, 표정(선택).
- **gesture**: 손 흔들기, 고개 끄덕임, 화면 가리기 등.
- **posture**: 거북목 등 자세 이슈.
- **light**: 방 밝기 → 야광봉 등 연출 트리거.
- **ghost**: 허공 얼굴 오탐 시 `true`.

#### Eye2 (Screen) 스키마 예시

```json
{
  "source": "screen",
  "scene_type": "ide | game | browser | unknown",
  "dominant_app": "VS Code | Chrome | ...",
  "url_bar": null,
  "summary_one_line": "에디터에서 Python 코드가 열려 있음."
}
```

- **scene_type**: 게임/IDE/브라우저 등.
- **summary_one_line**: (선택) 소형 VLM 또는 규칙으로 만든 **한 줄 설명** → Gemma 4 12B에 넣기 좋은 형태.

#### Gemma 4 12B에 넣을 최종 “시각 맥락” 텍스트

정량화 JSON을 그대로 넣기보다, **짧은 자연어 문장 1~2줄**로 합치면 Gemma 4 12B가 더 잘 처리한다.

- 현재(Eye1만): `[시각] 웹캠: 얼굴 1개 감지, 밝은 표정, 거북목.`
- Eye2 추가 시 목표: `[시각] 웹캠: ... 화면: VS Code에서 Python 코드 편집 중.`
- 매 턴 유저 메시지 앞에 `현재 시각 맥락: ...` 형태로 삽입 (`routers/chat.py`).

### 3.3. 데이터 흐름 (전체)

1. **Backend (Vision 서비스, CPU 스레드)**: OpenCV로 웹캠 캡처(`VISION_FPS`, 기본 15) → MediaPipe 추론 → `Eye1Schema` + 한 줄 요약(`generate_eye1_summary`)을 메모리에 유지.
2. **Backend (LLM 호출 시)**: vision 실행 중이고 상태가 5초 이내면 `현재 시각 맥락: [시각] 웹캠: ...`을 유저 메시지 앞에 붙인다. 기억 검색·회상 판정은 원문 발화로 한다 ([memory.md](./memory.md)).
3. **Gemma 4 12B**: 텍스트만 받아 상황에 맞는 답변 생성.

### 3.4. Vision 모델

- **Eye1 (웹캠) — 구현 완료 (2026-07-20)**: MediaPipe Tasks (CPU, 기본 15fps)로 대체. YOLO 불필요.
  - `backend/services/vision_service.py` — FaceLandmarker(blendshape 표정 + 머리 pitch) / GestureRecognizer(엄지척·가리키기 + 손 흔들기·화면 가리기 휴리스틱) / PoseLandmarker(거북목·구부정·기울임) / 조도·모션·얼굴 등장/이탈 이벤트.
  - 백엔드가 로컬 실행이므로 프레임 HTTP 전송 없이 OpenCV로 웹캠 직접 캡처.
  - 스키마: `backend/schemas/vision.py` (Eye1Schema, vision_schema.md 기준).
  - API: `POST /api/vision/start`(`?camera_index=`) · `POST /api/vision/stop` · `POST /api/vision/cameras`(사용 가능한 카메라 목록, 훑은 뒤 캡처 복구) · `GET /api/vision/preview`(MJPEG 미리보기) · `GET /api/vision/state`. 모니터 페이지 `GET /vision` (`backend/static/vision_monitor.html`)을 포함해 모두 HTTP Basic 인증이 필요하다. 사용자 이름 `miku`, 비밀번호 `VISION_API_TOKEN`으로 로그인한다. 비밀값이 없으면 503이며, 다른 OS 계정이 읽을 수 없는 설정에 충분히 긴 임의 ASCII 값을 보관한다. 제어 API 3개는 `X-Miku-Client: 1` 헤더도 필요하다. 카메라 훑기와 재시작 중 들어온 시작·정지 요청은 뒤이어 처리한다.
  - 환경변수: `VISION_AUTOSTART=true`면 서버 기동 시 자동 시작, `VISION_CAMERA_INDEX`(기본 0)/`VISION_CAMERA_MAX_INDEX`(카메라 목록을 훑을 최대 인덱스, 기본 10. Linux는 실제 `/dev/video*` 장치를 먼저 찾는다)/`VISION_FPS`(기본 15, 숫자가 아니면 15)/`VISION_MODEL_DIR`(기본 `backend/models/mediapipe`). 신체가 검출되지 않으면 자세는 `unknown`(관측 불가)이다.
  - 채팅 연동: vision 실행 중 + 상태 5초 이내면 `현재 시각 맥락: [시각] 웹캠: ...` 을 유저 메시지 앞에 삽입 (REST `use_vision:false` / WS `"use_vision": false`로 끔).
  - 모델 다운로드: `cd backend && python scripts/download_vision_models.py` → `backend/models/mediapipe/*.task`.
  - 미구현(추후): 주인 얼굴 인식(`recognized_user`는 현재 None), 배경 변화 감지.
- **객체/얼굴/제스처**: ~~YOLO(v8 등) + OpenCV~~ → MediaPipe로 대체 완료 (위 참조).
- **화면 한 줄 요약**:  
  - 규칙 + OCR(예: Tesseract, EasyOCR)로 “에디터/게임/URL”만 구분하거나,  
  - **소형 VLM**(Phi-3 Vision, Qwen2-VL-2B, LLaVA 등)으로 “한 문장 설명” 생성 후 Gemma 4 12B에 전달.
- Gemma 4 12B는 **텍스트만** 입력받으므로, VLM을 붙이더라도 LLM과 분리해 돌린다 (VRAM 여유가 없으면 CPU 또는 별도 GPU).

### 3.5. 구현 단계 제안

| 단계 | 내용 |
|------|------|
| **Phase 1** | Eye1/Eye2 **정량화 스키마 확정** + 더미 JSON으로 Gemma 4 12B 프롬프트에 “시각 맥락” 삽입 테스트. (Vision 모델 없이도 연동 검증) |
| **Phase 2** | ✅ (2026-07-20) 웹캠 얼굴/표정/제스처/자세를 **MediaPipe**로 정량화 (`vision_service.py`). 화면(Eye2) scene_type은 미착수. |
| **Phase 3** | 필요 시 **소형 VLM**으로 Eye2 `summary_one_line` 생성 추가. 이후 프라이버시(블러/Blind 제스처)는 별도 이슈로 적용. |

이렇게 하면 “Eye1·Eye2 → 정량화 → Gemma 4 12B” 경로가 명확해지고, Gemma 4 12B는 해당 텍스트만 잘 처리하면 이쁜 결과물을 내기 쉬워진다.
