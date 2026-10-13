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

**1. API 서버 실행**
```powershell
backend\models\GPT-SoVITS-v3\venv\Scripts\python.exe backend\scripts\sovits_v3_api.py
# 옵션: -s <SoVITS 가중치> -g <GPT 가중치> -p 9880 --sample-steps 32
```

`backend/scripts/sovits_v3_api.py`는 `inference_webui`의 v3 추론을 감싸고 `api.py`와 같은 쿼리(`text`, `text_language`, `refer_wav_path`, `prompt_text`, `prompt_language`)를 받아 OGG를 돌려준다. 그래서 `tts_service.py`는 바꿀 필요가 없다. 파라미터 없는 `GET /`은 400이라 백엔드 health 체크에서 "연결됨"으로 잡힌다.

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
미쿠 말투에는 `(얼굴이 빨개짐)` 같은 괄호 지문이 들어간다(`docs/ai/miku_persona.md` 지문 컨벤션). 말풍선에는 그대로 두고, TTS 합성과 감정·모션 판별에 넘기기 전에 40자 이하 괄호 묶음을 지운다(`routers/chat.py`의 `_spoken_text`). 지문을 읽으면 미쿠가 "얼굴이 빨개짐"을 소리 내 말했고, 지문이 감정 임베딩을 끌어당겨 수줍은 대사가 sad로 잡혔다. 지문만 있는 응답은 합성하지 않고 `audio_end`만 보낸다.

### 4.3 감정별 참조 음원

GPT-SoVITS는 참조 음원의 말투를 따라간다. 그래서 응답 감정에 맞는 참조 음원을 골라 합성한다 (`backend/services/expression_service.py`, 설정 `backend/config/emotions.json`).

- 흐름: LLM 응답이 끝나면(`stream_end`) 응답 전체를 TTS로 한 번에 합성한다. 그 직전에 응답을 한 번 임베딩해 감정과 말하기 모션(`docs/frontend/character.md`)을 같이 고른다. 실측 약 16ms라 합성 지연에 비하면 무시할 수준.
- 감정은 4종: `neutral`(평소), `excited`(신남), `gentle`(차분·다정), `sad`(시무룩). 감정마다 `cue` 문장을 2~3개 두고, 응답 임베딩과 가장 가까운 `cue`의 유사도를 그 감정의 점수로 쓴다. 1등 감정이 `neutral`보다 `EMOTION_MARGIN = 0.05` 이상 높을 때만 그 감정을 쓴다.
  - 처음엔 감정마다 설명 한 줄(`~한 말투`)이었다. 앱에서 "…고생했어. 다 들어줄게"가 neutral로 잡혀서, 설명 한 줄에 실제 대사 같은 예문 1~2개를 더했다. 위로·서운함처럼 설명만으로는 임베딩이 neutral 쪽에 붙는 감정이 특히 나아졌다.
  - 근거 (2026-10-13, 직접 쓴 미쿠 말투 문장): 학습용 26문장 21→23, 처음 보는 18문장 12→16. 여전히 틀리는 것: "울어도 돼"·"속상했겠다"(gentle→sad), "섭섭해"(sad→gentle), "내일 비 온대. 우산 챙겨"(neutral→gentle), "야호! 주말이다!"(excited→neutral).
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
