# 3D 캐릭터 시스템 및 기술 명세 (Character System Spec)

## 1. 모델 포맷 (VRM 1.0)
표준화된 휴머노이드 아바타 포맷인 **VRM 1.0**을 사용합니다.
-   **Loader**: `@pixiv/three-vrm` (R3F 호환).
-   **Physics**: `VRMSpringBone` (머리카락, 치마, 넥타이 흔들림).
    -   *설정값*: 중력(Gravity), 강성(Stiffness), 항력(DragForce)을 조절하여 자연스러운 물리 구현.
    -   *충돌 처리*: `VRMSpringBoneCollider`를 다리/가슴에 배치하여 치마 뚫림(Clipping) 방지.

## 2. 블렌드쉐이프 및 표정 (Expression)
VRM 표준 블렌드쉐이프(Morph Targets)를 사용하여 감정과 립싱크를 표현합니다.

### A. 립싱크 (Lip Sync)
-   **Vowel**: `aa`, `ih`, `ou`, `ee`, `oh` (AIUEO).
-   **Algorithm**: TTS 오디오 스트림의 진폭/주파수 분석 또는 Phoneme 추출 데이터를 기반으로 실시간 가중치 보간(Lerp).

### B. 감정 표현 (Emotion Presets)
-   **Basic**: `Neutral`, `Happy`, `Angry`, `Sorrow`, `Fun`.
-   **Custom**:
    -   `Sleep` (눈 감고 평온). — 계획. 지금 쓰는 `miku_v1.vrm`에는 없다(표정: Neutral·A·I·U·E·O·Blink·Blink_L·Blink_R·Angry·Fun·Joy·Sorrow·Surprised). 조는 표현은 아래 "졸기"처럼 Blink와 쉬는 자세로 만든다.
    -   `Surprised` (눈 크게, 입 벌림).
    -   `Mence` (죽은 눈 - 얀데레/협박 모드).

## 3. 애니메이션 시스템 (Animation System)
-   **모션 소스**: VRMA 클립(`frontend/public/motions/VRMA_01~07.vrma`)을 `@pixiv/three-vrm-animation`으로 로드해 재생 (구현). Mixamo FBX 런타임 리타겟팅은 쓰지 않는다.
-   **모션 목록**: `frontend/src/motions.json`에 모션마다 이름·동작 설명(`description`)·어울리는 말(`cue`)·그룹(`idle`/`talk`/`special`)·제자리 여부(`inPlace`)를 적는다. 프론트(`motions.ts`가 import)와 백엔드(`expression_service.py`가 직접 읽음)가 이 파일 하나를 같이 쓴다. 새 모션은 여기 한 항목 추가로 끝난다.
    -   그룹·제자리 여부는 VRMA의 hips 이동 폭과 회전량을 재서 정했다. hips가 0.1 미만으로 움직이면 제자리, 몸을 180° 돌리거나(01, 05) 쪼그려 앉거나(02) 무릎을 크게 굽히는(07) 모션은 `special`.
    -   `special`은 무작위 재생에 쓰지 않는다. 아래 응답 모션 선택으로만 재생된다.
-   **재생 흐름**: 모션이 끝나면 쉬는 자세로 돌아가 8~20초 쉰 뒤 다음 `idle` 모션을 튼다. 응답 음성이 시작되면(`audio_start`) 휴식을 끊고 바로 말하기 모션. 말하는 중에 모션이 끝나면 다음 `talk` 모션을 무작위로 잇는다.
-   **응답 모션 선택** (`backend/services/expression_service.py`): TTS 합성 직전에 응답 전체를 EmbeddingGemma로 한 번 임베딩해서 모션 `cue`들과 코사인 유사도를 비교한다. 고른 모션은 `{"type": "expression", "motion": 이름|null, "emotion": ...}`으로 `audio_start`보다 먼저 보낸다. 프론트는 받아 두었다가 `audio_start` 때 그 모션을 튼다(`pickTalkMotion`). 이름이 없거나, 창 위(`perched`)인데 제자리 모션이 아니면 기존처럼 `talk` 무작위.
    -   후보는 `talk`·`special` 그룹이면서 `cue`가 있는 모션. 시작 시 `cue` 임베딩을 한 번 계산해 캐시한다. 응답 임베딩은 TTS 감정 선택(`docs/ai/voice.md` 4.3)과 같이 쓰므로 응답당 임베딩 호출은 한 번(실측 약 16ms).
    -   **동작 설명 대신 `cue`를 쓰는 이유**: 동작 설명("쪼그려 앉았다가 일어난다")으로 비교하면 거의 모든 문장에서 `squat`이 1등이었다(18문장 중 13). 몸 동작 문장과 대사 사이엔 의미 겹침이 없어 점수가 0.45~0.58 사이 잡음뿐이었다. 그래서 "언제 쓰는 모션인지"를 말투로 적은 `cue`를 따로 두었다.
    -   **임계값**: 절대 유사도로는 가를 수 없었다(맞는 모션 0.53~0.80, 평범한 문장의 최고 점수 0.43~0.60으로 겹침). 그래서 기준 문장 "평범하게 대답하거나 정보를 알려주는 담담한 말"(`backend/config/emotions.json`의 `neutral.cue`)과의 유사도를 빼서, 가장 높은 모션이 기준보다 `MOTION_MARGIN = 0.07` 이상 높을 때만 고른다.
    -   근거 (2026-10-13, 실서버 28문장): 평범한 대사 10개는 `special` 점수가 모두 기준보다 낮았다(최고 +0.068은 talk 모션). 맞게 걸린 `special`은 +0.073~+0.217. 놓친 것은 "흥! 마스터 미워"(→ `gesture_right_wide`), "어서 와! 꼭 안아줄게"(→ `gesture_right`) 정도로, 틀려도 talk 모션이라 어색함이 작다. 프리픽스는 `task: classification | query:`가 검색용·문장유사도용보다 감정 분류가 잘 맞았다(13문장 중 12 vs 10~11).
-   **쉬는 자세 (`idleEulers`)**: 매 프레임 사인파로 만든다. 숨쉬기(4초, 가슴·어깨), 상체 좌우 흔들림(7초, 척추·가슴, 목은 반대로 기울여 머리는 세움), 머리 끄덕임·돌림(9·11·13초), 팔꿈치·위팔·손목 흔들림(5~6초, 좌우 박자 엇갈림), 손가락 말림과 꼼지락(3.5초, 손가락마다 박자 엇갈림). 다리와 hips는 건드리지 않아 창 위에서도 발이 고정된다.
    -   값은 VRM 1.0 축 기준으로 적는다. VRM 0.x 모델(`miku_v1.vrm`)은 three-vrm-animation과 같은 방식으로 쿼터니언 x·z 부호를 뒤집는다. 뒤집지 않으면 팔을 내리는 회전이 팔을 머리 위로 올린다.
-   **모션 연결 (`useIdleBlend`)**: three.js 페이드를 쓰지 않는다. mixer가 쓴 모션 자세와 쉬는 자세를 뼈마다 가중치 w로 slerp 한다. w는 모션 시작 때 0→1, 끝날 때 1→0으로 0.8초에 걸쳐 바뀐다(smoothstep). 그래서 모션이 "지금 숨쉬고 있는 자세"에서 시작해서 그 자세로 돌아온다. three.js `fadeOut`은 바인딩 시점에 굳은 자세로 돌아가서 숨쉬기와 이어지는 지점이 끊겼다.
    -   모션→모션 전환(말하기 끼어들기)은 `crossFadeTo` 0.5초.
    -   w가 0이 되면 같은 프레임 안에서 블렌드 전에 액션을 멈추고 uncache 한다. 블렌드 뒤에 멈추면 three.js가 원래 값을 되돌려 써서 한 프레임 튄다.
-   **창 위에 섰을 때**: `inPlace` 모션만 고른다. 창 위로 올라섰는데 발 옮기는 모션이 재생 중이면 제자리 모션으로 바꾼다. 발이 창 모서리 위에서 미끄러져 보이는 것을 막기 위해서다.
-   **시선 (`useLookAtTarget`)**: 말하는 중이면 커서를 무시하고 카메라(사용자)를 본다. 말하지 않을 때는 커서가 2초 안에 움직였으면 커서를, 아니면 카메라를 본다.
    -   창 위에 서 있고, 말하지 않고, 커서도 가만히 있으면 10~25초마다 1.5~2.5초 동안 발밑 창(발 앞 0.25, 좌우 ±0.15)을 내려다본다.
    -   눈 떨림 (`useEyeSaccade`): 1~3초마다 눈 뼈 기준 2~3°만큼 아무 방향으로 눈을 옮긴다(빠르게, 비율 40). 이 모델은 시선 90°를 눈 뼈 10°로 줄여 쓰기 때문에 시선 목표를 3° 흔들면 눈이 0.3°밖에 안 돈다. 그래서 lookAt 목표가 아니라 `VRMLookAtBoneApplier.applyYawPitch`에 들어가는 각도에 (rangeMap 비율로 늘린) 오프셋을 더한다. `vrm.lookAt.yaw/pitch`는 그대로라 머리 따라가기와 눈꺼풀 내리기는 떨림에 반응하지 않는다. 커서는 창 전체에서 받고, 미쿠 앞 `z=0.6` 평면에 투영한다. 예전에는 미쿠와 같은 깊이인 `z=0` 평면에 찍어서 사용자 대신 자기 가슴께나 옆을 봤다.
    -   모델의 눈 뼈는 최대 10°까지만 돈다(`lookAtHorizontal*/Vertical*.yRange = 10`). 눈만으로는 티가 안 나서 머리가 시선 방향의 30%를 따라간다(좌우 최대 15°, 위아래 최대 10°). lookAt의 yaw/pitch는 현재 머리 기준이라, 지금 머리 각도를 더해 전체 방향을 구한 뒤 30%를 목표로 둔다.
    -   아래를 볼 때는 눈 뼈가 7° 넘게 돌아도 화면에서 거의 안 보였다. 모델에 LookDown 표정이 없어서, 아래를 보는 만큼 눈꺼풀을 내린다(Blink 최대 0.3, 5°부터 45°까지).
-   **졸기 (`useDoze`)**: 백엔드가 마스터 자리 비움(`activity: away`)을 알리면 `avatarStore.drowsy`가 켜진다 (`docs/planning/10_idle_behavior.md` §8). 가중치를 2.5초에 걸쳐 올려(깰 때 0.6초) Blink 0.85·깜빡임 멈춤, 고개 0.2·목 0.12·척추 0.05rad 앞으로 숙임, 5초마다 고개가 천천히 떨어졌다 퍼뜩 올라오는 꾸벅임(+0.14rad)을 쉬는 자세(`idleEulers`)에 얹는다. 시선은 커서를 무시하고 발 앞. 조는 동안은 새 `idle` 모션을 시작하지 않는다.
-   **Layered Animation** (계획):
    -   *하체*: 걷기/뛰기.
    -   *상체*: 손 흔들기/가리키기 (하체 동작 유지).
-   **Inverse Kinematics (IK)** (계획):
    -   **Head LookAt**: 사용자의 얼굴/마우스 커서를 응시.
    -   **Hand Reach**: 특정 아이콘이나 창을 가리키는 손 동작 보정.
