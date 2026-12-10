# API 명세 (API Specification)

## 0. 구현된 API (2026-12 기준)

서버: `python main.py` → `http://127.0.0.1:8000`. 아래 §1~§5는 계획(미구현) 명세다.

### 보안
- CORS와 WebSocket은 `ALLOWED_ORIGINS`의 출처 목록을 사용한다. 비우면 `http://localhost:5173`, `http://127.0.0.1:5173`, `app://miku`를 허용한다.
- WS 연결은 Origin 헤더가 없거나 허용 목록에 없으면 1008로 닫는다.
- `POST /api/chat`은 Origin 헤더가 있으면 허용 목록 또는 백엔드 자신의 출처(요청 스킴·호스트·포트와 일치)인지 검사한다. 다른 출처는 추론과 기억 처리 전에 403으로 거부한다. Origin이 없는 curl·스크립트 요청은 받는다.
- `TrustedHostMiddleware`가 `127.0.0.1`, `localhost`, 테스트용 `testserver`를 허용하고 다른 Host 헤더에는 400을 반환한다.
- `/vision`과 모든 `/api/vision/*`는 HTTP Basic 인증을 요구한다. 사용자 이름은 `miku`, 비밀번호는 직접 생성한 충분히 긴 ASCII 비밀값 `VISION_API_TOKEN`이다. 비밀값이 비어 있으면 503, 인증이 없거나 틀리면 401이다. 브라우저에서 `/vision`을 열어 로그인하면 미리보기와 API에도 인증이 적용된다. 비밀값은 다른 OS 계정이 읽을 수 없는 환경변수나 사용자 전용 설정 파일에 보관한다.
- 비전 제어와 `POST /api/idle/trigger`·`POST /api/idle/activity`에는 `X-Miku-Client: 1` 헤더가 필요하다. 헤더가 없거나 값이 다르면 403을 반환한다.

### REST
| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/` | 서버 상태 (`model_loaded`, `tts_ready`, `platform`) |
| GET | `/health` | 헬스체크 (`model_loaded`: 요청마다 llama-server `/health`를 다시 확인, `tts` 상태) |
| POST | `/api/chat` | 텍스트 대화. Body `ChatRequest`: `message`(1~2000자, 공백만 있거나 NUL 문자가 있으면 422), `max_new_tokens`(200), `temperature`(0.7), `top_p`(0.9), `use_vision`(true), `use_memory`(true) → `{response, model_loaded}`. REST는 공용 대화 하나를 쓴다. llama-server가 내려가 있으면 503, 이력과 검색 기억을 제거해도 입력이 컨텍스트에 차면 422를 반환한다. 기억 준비가 실패하면 REST와 WS 모두 현재 발화만으로 답한다. |
| GET | `/api/tts/health` | GPT-SoVITS 설정·연결 상태 (`configured`, `api_reachable`, `ready`). 결과는 5초 캐시 |
| POST | `/api/tts/synthesize` | `{text}`(1~2000자, 공백만 있으면 422) → 음성 스트림. 미설정이거나 TTS API가 첫 음성 청크 없이 끝나면 503 |
| POST | `/api/vision/start` | 웹캠 분석(Eye1) 시작 (`?camera_index=`). 모델 초기화와 카메라 열기를 기다리고, 실패하면 원인과 함께 503. Basic 인증과 `X-Miku-Client: 1` 필요 |
| POST | `/api/vision/stop` | 웹캠 분석 중지. 스레드 종료 대기가 시간 초과되면 503. Basic 인증과 `X-Miku-Client: 1` 필요 |
| POST | `/api/vision/cameras` | 캡처를 잠시 멈추고 카메라를 훑어 목록 반환, 실행 중이었고 정지 요청이 없었으면 다시 시작. `was_running`은 검색 직전 스레드의 실행 여부이다. 훑는 동안 들어온 `start`·`stop`은 훑기와 재시작이 끝난 뒤에 처리된다. 훑은 뒤 캡처를 다시 시작하지 못하면 원인과 함께 503. Basic 인증과 `X-Miku-Client: 1` 필요 |
| GET | `/api/vision/preview` | 분석 프레임 MJPEG 스트림. Basic 인증 필요 |
| GET | `/api/vision/state` | 최신 Eye1 분석 결과. Basic 인증 필요 |
| GET | `/vision` | 비전 모니터 페이지 (`static/vision_monitor.html`). Basic 인증 필요. 다른 페이지의 프레임 안에 넣을 수 없다(`X-Frame-Options: DENY`, `frame-ancestors 'none'`) |
| GET | `/api/idle/state` | 유휴 선제 발화 상태: `enabled`, `activity_enabled`, `now`(가짜 시각 반영), `triggers`, `thresholds`(활동 감지 임계값), 연결별 `sessions`(`activity`(`mode`: `active`/`focused`/`away`/`unknown`, `since`, `last_input_at`, `input_idle_min`, `face`, `streak_min`, `away_min`, `return_blocked`), `last_user_at`, `last_miku_at`, `unanswered`, `history`, `blocked`(차단 사유: `disabled`/`busy`/`away`/`focused`/`no_user_yet`/`unanswered`/`recent_activity`/`hourly_limit`/`daily_limit`), `next_trigger`) |
| POST | `/api/idle/activity?state=<away\|focused\|active>&minutes=<N>` | 열린 모든 WS 연결의 활동 상태를 강제로 바꿈 → `{state, minutes, sessions}`. `away`: N분(기본 30) 전부터 비운 것으로, 3초 뒤의 입력부터 복귀로 판정. `focused`: 연속 입력이 N분(기본 `focus_s`+1분) 전부터 이어진 것으로. 모르는 상태, 음수·NaN·무한대·날짜 범위를 넘는 `minutes`는 400, 활동 감지가 꺼져 있으면 409. `X-Miku-Client: 1` 필요 (테스트용) |
| POST | `/api/idle/trigger?trigger=<id>` | 시간대·빈도 제한을 무시하고 열린 모든 WS 연결에서 선제 발화를 즉시 시작 (응답 처리 중인 연결은 건너뜀) → `{trigger, fired, skipped_busy}`. `fired`는 `proactive_start`를 실제로 보낸 연결 수이고, LLM에 연결할 수 없는 연결은 어느 쪽에도 세지 않는다. 응답은 발화 스트림이 끝나기 전에 돌아온다. 모르는 id면 404. `X-Miku-Client: 1` 필요 (테스트용) |

### WebSocket `/ws/chat`
메시지는 JSON 객체 텍스트여야 한다. 파싱 실패·객체가 아닌 값·바이너리 프레임·알 수 없는 `type`이면 `error`를 보내고 연결은 유지한다. 수신과 처리를 분리해 처리 중에도 `ping`·`settings`는 바로 처리하고, 연결이 끊기면 대기 중이던 요청을 취소한다. 연결당 대기 요청은 32건까지이며 넘친 요청에는 `error`를 보낸다. llama-server가 내려가 있어도 연결은 유지하고 `chat`마다 `error`를 보낸다. 단독 `tts`는 LLM 없이도 동작한다.

연결마다 독립된 `Conversation`(L1 단기기억·세션)을 연다. 재연결하면 새 대화로 시작하며 이전 L1은 복원되지 않는다 (장기 기억은 DB에서 회상).

앱은 이 연결에서 `request_start`를 한 번이라도 받으면 시간 초과 후에도 같은 연결로 재시도한다. 첫 `request_start`를 받기 전에 시간 초과가 나면 연결을 닫고 새 세션에서 재시도할 수 있다. 요청 ID를 지원하지 않는 이전 백엔드에도 이 동작을 적용한다.

클라이언트 → 서버
| type | 필드 |
|---|---|
| `chat` | `message`(공백만 있거나 NUL 문자가 있으면 `error`), `stream`(true), `with_tts`, `use_vision`(true), `use_memory`(true), `max_new_tokens`, `temperature`, `top_p`, 선택적 `request_id` |
| `tts` | `text`(1~2000자), 선택적 `request_id` |
| `settings` | `with_tts`(불리언). 이후 선제 발화의 음성 여부에 바로 반영한다. 앱은 연결 직후와 TTS 토글을 바꿀 때 보낸다 |
| `ping` | 선택적 `request_id` |

서버 → 클라이언트
| type | 설명 |
|---|---|
| `request_start` / `request_end`(`request_id`) | 0 이상의 정수 `request_id`가 있는 `chat`을 처리할 때 보낸다. 두 메시지 사이에 해당 요청의 텍스트·표정·음성·오류가 온다. 앱은 이를 이용해 시간 초과된 응답과 재시도한 질문을 구분한다. |
| `stream_start` / `stream_chunk`(`text`) / `stream_end`(`message`) | 스트리밍 응답 |
| `response`(`message`) | `stream: false`일 때 전체 응답 |
| `expression`(`motion`, `action`, `emotion`, `audio`) | TTS 합성 직전, `audio_start`보다 먼저. `with_tts`가 꺼져 있으면 `stream_end`/`response` 뒤에 `audio: false`로 보내고 프론트는 바로 적용한다. `motion`은 재생할 VRMA 이름(없으면 `null` → VRMA 없이 쉬는 자세), `action`은 몸동작(`없음`·`끄덕`·`갸웃`·`시선피하기`·`고개숙임`·`손흔들기`·`박수`·`주먹`·`윙크`·`빙글`·`팔벌리기`·`구석으로`), `emotion`은 감정(`평소`·`기쁨`·`다정`·`시무룩`·`화남`·`놀람`·`수줍음`). 태거·임베딩 둘 다 안 되면 보내지 않는다 (`docs/ai/voice.md` §4.4) |
| `audio_start`(`format: ogg`) / `audio_chunk` / `audio_end` | TTS 오디오 base64 청크 |
| `tts_error`(`message`) | TTS 실패 |
| `pong` | `ping` 응답 |
| `error`(`message`) | 모델 미로드·llama-server 연결 불가·잘못된 JSON·빈 메시지·파라미터 오류·생성 실패 |
| `activity`(`state`: `active`/`focused`/`away`/`unknown`) | 마스터 활동 상태(유휴 행동 L2)가 바뀔 때마다, 그리고 연결 직후 첫 판정 때. 프론트는 `away`면 미쿠가 졸고 나머지면 깬다. 다른 메시지 사이 어디에나 올 수 있다 |
| `proactive_start`(`trigger`) / `proactive_end` | 미쿠의 선제 발화(유휴 행동 L1, L2의 `return`·`focus_end` 포함) 구간. 사이에 `stream_start`/`stream_chunk`/`stream_end`와 (TTS 켜짐이면) `audio_*`·`tts_error`가 기존 형식 그대로 온다. 실패해도 `proactive_end`는 항상 오고 `error`는 보내지 않는다 |

요청에 `request_id`가 있으면 그 요청에 대한 응답 메시지(`pong`, 처리 중 보내는 텍스트·표정·음성·오류)에 같은 값을 그대로 넣어 돌려준다. 선제 발화와 `activity` 메시지에는 넣지 않는다.

선제 발화: 연결마다 60초 간격으로 시간대·침묵·빈도 제한을 판정해 미쿠가 먼저 말을 건다 (`docs/planning/10_idle_behavior.md` §7). `chat`·`tts` 처리와 선제 발화는 연결별 잠금으로 직렬화되어 메시지가 섞이지 않는다. TTS 여부는 `settings`로 받은 값을, 없으면 마지막 `chat`의 `with_tts`를 따른다. 생성한 발화가 비어 있지 않을 때만 선제 발화 이력과 미응답 횟수를 갱신한다. env: `IDLE_ENABLED`(기본 true), `IDLE_FAKE_NOW`(테스트용 가짜 시각).

활동 감지: 연결마다 2초 간격으로 OS 마지막 입력 시각(`GetLastInputInfo`)과 웹캠 얼굴 유무(비전 실행 중일 때)를 읽어 `active`/`focused`/`away`를 판정한다. `away`·`focused` 동안 L1 선제 발화는 멈추고, 10분 이상 비웠다 돌아오면 `return`, 45분 넘게 집중하다 손을 멈추면 `focus_end` 선제 발화를 한다 (`docs/planning/10_idle_behavior.md` §8). env: `IDLE_ACTIVITY`, `IDLE_AWAY_S`, `IDLE_FOCUS_S`, `IDLE_FOCUS_BREAK_S`, `IDLE_RETURN_GREET_S`, `IDLE_FOCUS_END_TALK`.

재연결은 프론트엔드가 담당: 횟수 제한 없이 지수 백오프 1초 → 최대 30초 (`frontend/src/config.ts`, `useChatWebSocket.ts`). 백오프 횟수는 서버의 정상 메시지를 받은 뒤에만 초기화한다. 다른 요청에 속한 `error`(시간 초과·완료된 요청의 후처리 오류)는 콘솔 경고로만 남기고 현재 질문의 실패로 처리하지 않는다.

---

> 이하 §1~§5는 계획 단계 명세이며 구현되지 않았다.

## 1. Authentication & Security (계획)
-   **Headers**:
    -   `X-MIKU-AUTH`: 사용자 정의 비밀키 (Pre-shared Key). 수시로 변경 가능.
    -   `X-DEVICE-ID`: 클라이언트 디바이스 식별자 (하드웨어 고유 주소, MAC Address or UUID).
    -   `X-PLATFORM`: `windows` | `macos` | `ios` | `android`.
-   **Policy**: 
    -   허용되지 않은 Device ID 접속 시 차단.
    -   인증 토큰은 사용자가 직접 관리 (설정 파일 또는 환경 변수).
-   **WebSocket 인증**: 연결 시 동일한 헤더로 인증, 연결 끊김 시 자동 재연결 (최대 10회, 5초 간격).

## 2. Core Endpoints (계획 — 실제 경로는 §0)

### Chat & Voice
-   `POST /api/chat/text`: 텍스트 대화 요청.
-   `POST /api/chat/voice`:
    -   **Input**: Opus Encoded Audio Blob.
    -   **Process**: STT (Whisper) -> LLM -> TTS.
    -   **Output**: TTS Audio Stream (Opus/WAV).
-   `WS /ws/chat`: 실시간 대화 및 제어 이벤트 스트리밍.
    -   **재연결**: 연결 끊김 시 자동 재연결 (최대 10회, 5초 간격).
    -   **상태 복구**: 재연결 시 대화 컨텍스트 자동 복원.

### Vision (Dual Context)
-   `POST /api/vision/frame`:
    -   **Body**: `{ "image": "base64...", "source": "webcam" | "screen" }`
    -   **Logic**: 클라이언트(Mac/Win)가 보고 있는 화면을 서버로 전송하여 분석.
-   `POST /api/vision/ghost`: 유령(허공 얼굴 인식) 이벤트 트리거.

## 3. System & Backup (계획)
-   `POST /api/system/shutdown`: 미쿠 재우기 (Server Shutdown).
-   `GET /api/system/stats`: GPU(5080/3060) 로드율 및 메모리 상태.
-   `POST /api/backup/drive`:
    -   **Action**: 현재 학습된 모델(LoRA)을 Google Drive로 즉시 백업.
    -   **Auth**: Server-side Google OAuth Credential 사용.

## 4. Plugin & Extension (계획)
-   `POST /api/plugin/install`: 플러그인 매니페스트 등록.
-   `POST /api/plugin/event`: 플러그인에서 발생한 이벤트(예: 마크라프 채팅)를 미쿠에게 전달.
-   `POST /api/plugin/composer/upload`: 콧노래(Humming) 오디오 업로드 -> 작곡 처리.

## 5. Cinematic Triggers (Frontend Control) (계획)
-   `POST /api/action/play`: 특정 애니메이션(춤, 인사, 발차기) 강제 재생.
-   `POST /api/action/emotion`: 표정 변경 (Joy, Sad, Angry).
-   `POST /api/effect/confetti`: 폭죽 효과 실행.
