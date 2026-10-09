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