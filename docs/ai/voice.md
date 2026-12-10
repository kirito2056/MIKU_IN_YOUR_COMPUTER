# 음성 처리 (Voice Processing)

## 1. 오디오 파이프라인
`Mic Input` -> `Always-on Listen` -> `STT` -> `LLM` -> `TTS` -> `Speaker`

## 2. 호출어 및 제어 (Wake Word & Control)
-   **No Wake Word**: 별도의 호출어("헤이 미쿠") 없이 항상 듣고 있습니다.
-   **Correction (정정)**:
    -   미쿠가 잘못 알아듣거나 의도치 않게 대답했을 때.
    -   사용자: "아니야", "잘못 들었어", "아무것도 아냐".
    -   미쿠: 대화 컨텍스트 삭제 후 대기 모드로 복귀 (Sleep).

## 3. Environmental Sound Detection (환경음 감지)
-   **Target Sounds**: 초인종, 물 끓는 소리, 화재 경보.
-   **Reaction**: 즉시 대화 중단 후 알림.

## 3. Creative Audio (창작)
-   **Humming Composer**: 사용자의 콧노래를 분석해 MIDI/MP3로 변환/저장하는 플러그인.
-   **Auto BGM**: 현재 작업(코딩/게임/휴식)에 맞춰 배경음악 자동 선곡.
-   **Instant Cover**: 유튜브 링크 또는 오디오 입력 -> `yt-dlp` 다운로드 -> 가사/멜로디 분석 -> AI 가창 (즉석 노래 배우기).

## 4. TTS (Text-to-Speech)
-   **Model**: GPT-SoVITS (Miku Finetuned).
-   **Whisper Mode**: 심야 시간 속삭임.
-   **Humming**: 유휴 상태에서 콧노래 흥얼거림.

### 4.1 TTS 스트리밍 테스트

백엔드는 참조 음원과 전사문을 `TTS_REF_WAV_PATH`와 `TTS_PROMPT_TEXT`에서 한 쌍으로 읽는다. 하나만 지정하면 다른 출처의 값과 섞지 않는다. 둘 다 비어 있으면 `voice/datasets/asr/sliced.list`에서 파일이 있고 전사문이 비어 있지 않은 첫 행을 그 행의 언어로 쓴다(`TTS_PROMPT_LANGUAGE`를 지정하면 그 값이 우선). 이렇게 정한 기본 음원이 없으면 `backend/config/emotions.json`의 첫 유효 감정 음원을 쓴다. 목록을 읽거나 UTF-8로 해석하는 데 실패하면 경고를 남긴다. 사용할 참조 음원이 없으면 TTS 상태는 `configured: false`가 되고 텍스트 채팅은 계속 사용할 수 있다.

**1. API 서버 실행**
```powershell
$env:PYTHONIOENCODING="utf-8"   # 없으면 합성 중 중국어 로그 출력에서 cp949 오류로 500
backend\models\GPT-SoVITS-v3\venv\Scripts\python.exe backend\scripts\sovits_v3_api.py
# 옵션: -s <SoVITS 가중치> -g <GPT 가중치> -p 9880 --sample-steps 32
```

`backend/scripts/sovits_v3_api.py`는 `inference_webui`의 v3 추론을 감싸고 `api.py`와 같은 필드(`text`, `text_language`, `refer_wav_path`, `prompt_text`, `prompt_language`)를 받아 OGG를 돌려준다. 백엔드(`tts_service.py`)는 대사와 참조 음원 경로가 서버 접근 로그에 남지 않도록 이 값을 `POST /`의 JSON 본문으로 보낸다. 같은 필드를 쿼리로 받는 `GET /`도 남아 있다. 파라미터 없는 `GET /`은 400이라 백엔드 health 체크에서 "연결됨"으로 잡힌다.

`api.py`와 `run_tts_api.bat`을 쓰지 않는 이유:
- `api.py`는 v1/v2 가중치만 읽는다. `MIKU_e3_s117_l32.pth`는 v3 LoRA 형식(헤더 `03`)이라 로드에 조용히 실패하고, 합성 요청 때 `KeyError: 'default'`가 난다.
- 동봉된 `runtime/`(Python 3.9, torch 2.0.0+cu118)에는 RTX 5080(sm_120) 커널이 없다. attention이 NaN을 내서 T2S 디코딩이 0/1500에서 끝나지 않는다.

**TTS venv 구성** (2026-10-10, Python 3.10)
```powershell
cd backend/models/GPT-SoVITS-v3
py -3.10 -m venv venv
venv\Scripts\python.exe -m pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
runtime\python.exe -m pip freeze > freeze.txt   # torch @ ..., torch-directml 줄은 지운다
venv\Scripts\python.exe -m pip install -r freeze.txt
```
- 추론에 필요 없고 3.10에서 빌드가 안 되는 패키지는 뺀다: `av`, `LangSegment`, `openai-whisper`, `PySimpleGUI`, `umap`, `faster-whisper`, `fairseq`.
- `pyopenjtalk`는 3.10용 wheel이 없어서 `pyopenjtalk-plus`(같은 모듈명)로 대체한다.
- 버전 조정: `numpy==1.26.4`, `numba==0.60.0`, `librosa==0.10.2`, `ffmpy==0.3.2`, `sympy>=1.13.3`, `fast_langdetect>=0.3.1`. freeze 설치가 torch를 내리면 cu128 torch를 `--no-deps`로 다시 깐다.
- GPT_SoVITS 코드가 `fast_langdetect.infer`(0.3 이상)를 쓰고, BigVGAN이 자기 폴더를 `sys.path`에 요구한다. 스크립트에서 BigVGAN 경로를 추가해 둔다.
### 4.2 TTS 학습 (프로세카 미쿠 음성)

데이터는 프로세카 유닛·이벤트 스토리의 미쿠 단독 대사다 (`backend/scripts/pjsk/`). 4,009개 중 1~12초인 3,528개를 쓰고, 유닛 미쿠 6종을 전부 섞는다.

```powershell
backend\models\GPT-SoVITS-v3\venv\Scripts\python.exe backend\scripts\sovits_v3_train.py --manifest voice\datasets\pjsk_miku\story\manifest.list --exp-name miku_pjsk
```
- `--steps`는 기본이 `prep,1a,1b,1c,s2,s1`. 전처리가 끝났으면 `--steps s2,s1`.
- 매니페스트는 `경로|대사` 또는 `경로|대사|유닛`. 세 번째 칸은 무시한다.
- 결과: SoVITS `SoVITS_weights_v3/miku_pjsk_e{1..4}_*.pth`, GPT `GPT_weights_v3/miku_pjsk-e{1..10}.ckpt`. 중간 산출물은 `logs/miku_pjsk/`.
- 소요 (RTX 5080): s2 4에폭 약 15분 (에폭당 883스텝, 4~5it/s), s1 10에폭 약 5분.
- 음소열의 `UNK`는 억양구 경계 `#`가 기호 목록에 없어서 생긴다. 추론도 똑같이 처리하므로 무시한다.

**s1을 DDP 없이 돌리는 이유**: venv의 torch 2.10(Windows, cu128)은 gloo를 libuv 없이 빌드했고 TCP 전송도 없다. `USE_LIBUV=0`이면 `makeDeviceForHostname(): unsupported gloo device`, 켜면 "built without libuv support"로 실패해서 `s1_train.py`의 `DDPStrategy`가 초기화되지 않는다. GPU가 한 장이라 `sovits_v3_s1_single_gpu.py`가 `DDPStrategy`를 `SingleDeviceStrategy`로, `bucket_sampler`가 부르는 `dist.get_world_size`/`get_rank`를 1/0으로 바꿔 끼운 뒤 `s1_train.py`를 실행한다. 원본 코드는 건드리지 않는다.

### 4.2.1 괄호 지문은 읽지 않는다
미쿠 말투에는 `(얼굴이 빨개짐)` 같은 괄호 지문이 들어간다(`docs/ai/miku_persona.md` 지문 컨벤션). 말풍선에는 그대로 두고, TTS 합성과 임베딩 감정·모션 판별에 넘기기 전에 120자 이하 괄호 묶음을 지운다. 처음엔 40자였는데 "(조용히 팔을 벌려 마스터를 안아준다. 아무 말도 하지 않고, 그냥 안아줄 뿐이다.)"(44자)를 소리 내 읽어서 늘렸다 (2026-10-14)(`routers/chat.py`의 `_spoken_text`). 지문을 읽으면 미쿠가 "얼굴이 빨개짐"을 소리 내 말했고, 지문이 감정 임베딩을 끌어당겨 수줍은 대사가 sad로 잡혔다. 지문만 있는 응답은 합성하지 않고 `audio_end`만 보낸다.

### 4.3 감정별 참조 음원

GPT-SoVITS는 참조 음원의 말투를 따라간다. 그래서 응답 감정에 맞는 참조 음원을 골라 합성한다 (`backend/services/expression_service.py`, 설정 `backend/config/emotions.json`).

> 2026-10-14부터 감정은 응답 태거(§4.4)가 먼저 고르고, 아래 임베딩 방식은 태거가 꺼져 있거나 실패했을 때의 폴백이다.

- 흐름: LLM 응답이 끝나면(`stream_end`) 응답 전체를 TTS로 한 번에 합성한다. 그 직전에 응답을 한 번 임베딩해 감정과 말하기 모션(`docs/frontend/character.md`)을 같이 고른다. 실측 약 16ms라 합성 지연에 비하면 무시할 수준.
- 감정은 4종: `neutral`(평소), `excited`(신남), `gentle`(차분·다정), `sad`(시무룩). 감정마다 `cue` 문장을 2~3개 두고, 응답 임베딩과 가장 가까운 `cue`의 유사도를 그 감정의 점수로 쓴다. 1등 감정이 `neutral`보다 `EMOTION_MARGIN = 0.05` 이상 높을 때만 그 감정을 쓴다.
  - 처음엔 감정마다 설명 한 줄(`~한 말투`)이었다. 앱에서 "…고생했어. 다 들어줄게"가 neutral로 잡혀서, 설명 한 줄에 실제 대사 같은 예문 1~2개를 더했다. 위로·서운함처럼 설명만으로는 임베딩이 neutral 쪽에 붙는 감정이 특히 나아졌다.
  - 근거 (2026-10-13, 직접 쓴 미쿠 말투 문장): 학습용 26문장 21→23, 처음 보는 18문장 12→16. 여전히 틀리는 것: "울어도 돼"·"속상했겠다"(gentle→sad), "섭섭해"(sad→gentle), "내일 비 온대. 우산 챙겨"(neutral→gentle), "야호! 주말이다!"(excited→neutral).
  - 2026-10-14: 위 오판과 뜻이 같은 다른 문장을 감정마다 하나씩 `cue`에 더했다 (오판 문장 자체는 넣지 않음). 오판 5문장 2→5, 별도 검증 18문장 15→15. 남은 오판: "네 편이야, 언제나"·"무슨 일 있었어? 얘기해 줄래?"(gentle→neutral), "치, 나랑은 안 놀아 주고"(sad→gentle).
  - 모션의 기준선은 `neutral`의 첫 `cue` 하나만 쓴다. `MOTION_MARGIN`을 그 문장 기준으로 맞췄기 때문이다.
- `neutral`은 `ref`가 `null`이라 기존 `TTS_REF_WAV_PATH`/`TTS_PROMPT_TEXT`(현재 band 대사 "私は、もちろんいいよ。それでみんなの助けになるなら")를 그대로 쓴다. 감정 음원 파일이 없거나 임베딩 서버가 죽어 있어도 이 기본값으로 돌아간다.

| 감정 | 유닛 | 파일 (`voice/datasets/pjsk_miku/story/`) | 대사 | 길이 |
| --- | --- | --- | --- | --- |
| neutral | band | `TTS_REF_WAV_PATH` (`event_69_02__voice_ev_band_10_02_61_21_band.wav`) | 私は、もちろんいいよ。それでみんなの助けになるなら | 4.44s |
| excited | wonder | `event_82_06__voice_ev_wonder_11_06_40_21_wonder.wav` | やったー！　すっごく楽しかったね～っ☆ | 3.67s |
| gentle | band | `event_18_02__voice_ev_shuffle_06_02_37_21_band.wav` | ふふ、どういたしまして。応援してるよ | 3.95s |
| sad | night | `wl_piapro_01_12__voice_ev_wl_piapro_01_12_42_21_night.wav` | 何ができるか、わからないけど…… | 3.93s |

- 고른 기준: 매니페스트 대사와 wav 길이만 봤다(오디오는 듣지 않음). 3~5초, 대사 하나로 끝나고, 『』(전화·회상 연출)나 （）(속마음) 대사는 뺐다. sad는 차분한 night 미쿠의 말끝 흐리는 대사.
- **청취 확인은 하진이 한다.** 잡음·BGM·다른 캐릭터 목소리가 섞였거나 말투가 안 맞으면 `emotions.json`의 `wav`/`text`만 바꾸면 된다. 후보:
  - excited: `event_105_03__voice_ev_shuffle_35_03_55_21_wonder.wav` "わあ、いいね！　やろうやろーう！" (3.61s), `event_173_07__voice_ev_band_21_07_25_21_piapro.wav` "想いをこめて歌うから、今日は楽しんでいってね！" (3.8s, piapro)
  - gentle: `event_83_01__voice_ev_band_12_01_16_21_band.wav` "たくさんの人に聴いてもらえて、よかったね" (3.39s)
  - sad: `wl_piapro_01_12__voice_ev_wl_piapro_01_12_35_21_night.wav` "静かで、誰もいなくて……" (3.66s)

### 4.4 응답 태거 (동작·감정, 2026-10-14)

임베딩 유사도(§4.3)는 "대사에 분명히 드러난 동작"을 못 잡고 감정도 자주 틀렸다. 그래서 응답이 끝난 뒤 **Gemma 4 원본**에게 (마스터 발화, 미쿠 대사)를 주고 `[행동=<동작> 감정=<감정>]` 한 줄을 고르게 한다 (`backend/services/reply_header.py`의 `TAG_PROMPT`·`TAG_GRAMMAR`, 서빙은 `services/tagger_service.py`, 결합은 `services/reaction_service.py`).

- **왜 v6 응답에 헤더를 붙이지 않았나**: v6에 `[행동=.. 감정=..]` 헤더를 문법으로 강제하면 회귀 평가에서 기억 환각이 되살아났다(memory 3/3 → 1/3). 응답 생성과 태깅을 분리했다.
- **왜 v6가 아니라 원본인가**: v6에게 태깅을 시키면 `없음`이 0%, `끄덕`으로 쏠렸다. 원본은 temperature 0·`enable_thinking: false`에서 192개 중 `없음` 90%, 동작은 대사에 분명할 때만 골랐다(나 왔어 → 팔벌리기/기쁨, 칭찬 → 박수/기쁨, 사랑해 참을게 → 시선피하기/수줍음, 우울 → 고개숙임/다정, 역할 강요 거절 → 구석으로/화남).
- **입력**: 지문까지 포함한 응답 원문. TTS·임베딩 폴백은 지문 뺀 대사(§4.2.1)를 쓴다. 처음엔 태거도 지문을 뺐는데, "(팔을 벌린다) …이리 와."가 `없음`으로 잡혔다. 지문을 넣으면 `팔벌리기`, "(고개를 갸웃하며) 무슨 일 있었어?"는 `없음` → `갸웃`이 됐고 감정은 5문장 모두 같았다 (2026-10-14). 마스터 발화가 없는 선제 발화(유휴 L1/L2)는 `마스터:` 줄 대신 트리거 지문을 `상황: (지금은 12:40, 점심시간이다 …)`로 준다. `tts` 메시지처럼 둘 다 없으면 대사만.
- **출력 앞부분 미리 채우기**: assistant 메시지로 `[행동=`을 미리 넣고 문법은 그 뒤(`동작 " 감정=" 감정 "]"`)만 강제한다. 생성 토큰이 13~16개 → 9~12개로 줄어 CPU에서 응답당 약 0.5초 빨라졌고, 8문장 비교에서 결과는 미리 채우지 않을 때와 같았다.
- **동작 → 모션**: `빙글`은 `frontend/src/motions.json`의 `action` 필드로 VRMA(`spin`)에 묶어 `motion`으로 보낸다. 나머지 동작은 `motion: null`(VRMA 없이 쉬는 자세)에 프론트가 뼈를 코드로 움직인다(`docs/frontend/character.md`). `없음`이면 임베딩이 고른 모션 중 `talk` 그룹만 쓴다 — 태거가 `없음`이라 했는데 임베딩이 `special`(turn·squat·spin·stretch)을 고르면 태거와 어긋나는 큰 동작이 나와서다.
- **감정 → 참조 음원**: `backend/config/emotions.json`의 항목마다 `tags`에 태거 감정을 적는다. 태거 감정은 7종, 음원은 4종이라 가까운 쪽에 묶었다.

| 태거 감정 | 음원 | 이유 |
| --- | --- | --- |
| 평소 | neutral | |
| 기쁨 | excited | |
| 놀람 | excited | 높은 텐션 |
| 다정 | gentle | |
| 수줍음 | gentle | 작고 부드러운 말투 |
| 시무룩 | sad | |
| 화남 | sad | 미쿠의 화남은 "흥, 미워. 삐졌어." 같은 삐짐이라 sad의 `cue`와 같은 결 |

- 임베딩 폴백일 때는 거꾸로 음원 감정의 첫 `tags`를 태거 감정으로 보낸다(excited → 기쁨, gentle → 다정, sad → 시무룩). 그래서 프론트 표정은 폴백이어도 동작한다.
- **폴백**: 태거가 꺼져 있거나(`TAGGER_ENABLED=false`) 기동 실패, 요청 실패·타임아웃(`TAGGER_TIMEOUT_S`, 기본 4초)·형식 오류면 §4.3 임베딩 선택으로 간다. 임베딩까지 안 되면 `expression`을 보내지 않고 기본 음원·쉬는 자세로 말한다.
- **로그**: 응답마다 한 줄. `🎭 표현: 행동=박수 감정=기쁨 음원=excited 모션=쉬는 자세 (tagger) · 태거 2.07s · '…'`, 실패면 `태거 실패 2.00s → 임베딩 폴백 (…)`.
- **기동**: 임베딩 서버처럼 백엔드가 보조 llama-server를 띄우고 종료 때 끈다(포트 8092, 로그 `backend/tagger_server.log`). 시작 직후 한 번 태깅해 시스템 프롬프트를 프롬프트 캐시에 올려 둔다(첫 요청이 CPU에서 5초 넘게 걸려 타임아웃 나던 것 방지). env는 `.env.example`의 `TAGGER_*`.

#### VRAM과 CPU 서빙 (2026-10-14 실측, RTX 5080 16GB)

원본(Q4_K_M 7.4GB)까지 GPU에 올리면 들어가지 않는다. 프로세스별 전용 메모리(`\GPU Process Memory(*)\Dedicated Usage`):

| 프로세스 | VRAM |
| --- | --- |
| v6 llama-server (`-c 8192 --parallel 2`) | 7.3~8.5GB |
| GPT-SoVITS (`sovits_v3_api.py`) | 2.6GB (합성 중에도 그대로) |
| 임베딩 llama-server | 0.6~0.7GB |
| Electron 앱 | 0.7GB |
| 데스크톱(dwm·브라우저·배경화면 등) | 약 2~2.5GB |

- 태거를 `-ngl 99`로 올렸을 때: 합계 15.4~15.8GB로 꽉 차서 WDDM이 VRAM을 시스템 메모리로 밀어냈다. **v6의 프롬프트 처리가 초당 11~15토큰으로 무너졌고**(평소 300~600), 태거도 2초 타임아웃을 넘겨 7번 모두 폴백했다. 태거 `-c`를 1024로 줄여도 KV는 원래 작아서 소용없다.
- `-ngl 16`: 태거 3.3GB, 합계 15.2GB(여유 1.1GB), 태깅 평균 1.6초. `-ngl 20`: 1.35초. 데스크톱 사용량이 조금만 늘어도 같은 밀어내기가 나서 기본값으로 쓰지 않는다.
- **기본 `TAGGER_NGL=0`** → `--device none`(CPU 전용, Ryzen 9 7950X3D). 태거 VRAM 0, 앱까지 켠 합계 14.1GB. 태깅 평균 약 1.9~2.4초(미리 채우기 포함, 프롬프트 약 50토큰 60/s + 생성 약 10토큰 8/s). v6 프롬프트 처리는 정상(300~600/s).
- **태거는 기본으로 꺼 둔다** (`TAGGER_ENABLED=false`, 2026-10-14). CPU 전용 태거는 RAM을 12.7GB 차지해서 31GB 중 0.4GB만 남았다. v6와 같은 서버에서 LoRA 배율만 바꿔 태깅하는 방식(아래 대안)은 회귀 평가에서 에피소드 회상이 약해져 기본으로 쓰지 않는다. 그래서 임베딩 선택(§4.3)으로 동작한다.
- 비용: 태깅이 TTS 합성 앞에 직렬로 붙어 응답 음성이 약 2초 늦어진다(TTS 합성 자체는 3~10초). 태거 감정으로 음원을 고르려면 합성 전에 결과가 있어야 해서 병렬로 돌리지 않았다.
- **대안 (LoRA 공유 서빙, 옵션만 있음)**: v6를 병합 GGUF 대신 원본 Q4_K_M + `miku_lora_v6_f16.gguf`(262MB)를 `--lora`로 얹어 서빙하고, 요청마다 LoRA 배율을 채팅 1 / 태거 0으로 바꾸면 모델 하나(약 7.6GB)로 둘 다 GPU에서 돌린다(태깅 약 0.25초, VRAM 약 7GB 절약). 다만 v6 서빙 경로가 "병합 후 양자화"에서 "양자화 원본 + f16 LoRA"로 바뀌므로 회귀 평가를 다시 돌려 memory·pressure가 유지되는지 확인해야 한다.
  - 구현: `LLAMA_LORA_PATH`로 `--lora`를 얹고, 채팅 요청은 `lora: [{id: 0, scale: 1}]`, 태깅 요청은 `TAGGER_LORA_SCALE=0`. 채팅 요청에 배율을 명시하지 않으면 llama-server가 배율 0 요청으로 만든 프롬프트 캐시를 재사용해 미쿠 답이 바뀐다. 태깅은 약 0.2초.
  - 회귀 평가 (2026-10-14, 판정기 켬, 각 6회): LoRA 공유 vs 병합 v6 = long_chat 5/6 vs 3/6, pressure 6/6 vs 4/6, memory 2/6 vs 2/6 (회상 34/42 vs 35/42), **episode 0/6 vs 3/6 (회상 10/18 vs 12/18)**, 정황 덧붙인 회상 12 vs 10, 응답 생성 0.68 vs 0.53초. long_chat·pressure 실패는 양쪽 다 인접 구절 반복·금지어 오탐 같은 사소한 것이고, LoRA 쪽은 하지 않은 캠핑 얘기를 받아 주는 등 에피소드 회상이 약했다. 그래서 **기본 서빙은 병합 v6로 두고 태거는 꺼 둔다.** 리포트는 `backend/evals/results/20261014_*_v6_{lora,merged}*.json`.
