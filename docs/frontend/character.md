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
    -   `Sleep` (눈 감고 평온).
    -   `Surprised` (눈 크게, 입 벌림).
    -   `Mence` (죽은 눈 - 얀데레/협박 모드).

## 3. 애니메이션 시스템 (Animation System)
-   **모션 소스**: VRMA 클립(`frontend/public/motions/VRMA_01~07.vrma`)을 `@pixiv/three-vrm-animation`으로 로드해 재생 (구현). Mixamo FBX 런타임 리타겟팅은 쓰지 않는다.
-   **모션 목록**: `frontend/src/motions.ts`에 모션마다 이름·설명·그룹(`idle`/`talk`/`special`)·제자리 여부(`inPlace`)를 적는다. 새 모션은 여기 한 줄 추가로 끝난다.
    -   그룹·제자리 여부는 VRMA의 hips 이동 폭과 회전량을 재서 정했다. hips가 0.1 미만으로 움직이면 제자리, 몸을 180° 돌리거나(01, 05) 쪼그려 앉거나(02) 무릎을 크게 굽히는(07) 모션은 `special`.
    -   `special`은 무작위 재생에 쓰지 않는다. 나중에 응답 문장과 모션 설명을 비교해서 고를 때 쓴다.
-   **재생 흐름**: 모션이 끝나면 쉬는 자세로 돌아가 8~20초 쉰 뒤 다음 `idle` 모션을 튼다. 응답이 오면 휴식을 끊고 바로 `talk` 모션. 말하는 중에 모션이 끝나면 다음 `talk` 모션을 잇는다.
-   **쉬는 자세 (`idleEulers`)**: 매 프레임 사인파로 만든다. 숨쉬기(4초, 가슴·어깨), 상체 좌우 흔들림(7초, 척추·가슴, 목은 반대로 기울여 머리는 세움), 머리 끄덕임·돌림(9·11·13초), 팔꿈치·위팔·손목 흔들림(5~6초, 좌우 박자 엇갈림), 손가락 말림과 꼼지락(3.5초, 손가락마다 박자 엇갈림). 다리와 hips는 건드리지 않아 창 위에서도 발이 고정된다.
    -   값은 VRM 1.0 축 기준으로 적는다. VRM 0.x 모델(`miku_v1.vrm`)은 three-vrm-animation과 같은 방식으로 쿼터니언 x·z 부호를 뒤집는다. 뒤집지 않으면 팔을 내리는 회전이 팔을 머리 위로 올린다.
-   **모션 연결 (`useIdleBlend`)**: three.js 페이드를 쓰지 않는다. mixer가 쓴 모션 자세와 쉬는 자세를 뼈마다 가중치 w로 slerp 한다. w는 모션 시작 때 0→1, 끝날 때 1→0으로 0.8초에 걸쳐 바뀐다(smoothstep). 그래서 모션이 "지금 숨쉬고 있는 자세"에서 시작해서 그 자세로 돌아온다. three.js `fadeOut`은 바인딩 시점에 굳은 자세로 돌아가서 숨쉬기와 이어지는 지점이 끊겼다.
    -   모션→모션 전환(말하기 끼어들기)은 `crossFadeTo` 0.5초.
    -   w가 0이 되면 같은 프레임 안에서 블렌드 전에 액션을 멈추고 uncache 한다. 블렌드 뒤에 멈추면 three.js가 원래 값을 되돌려 써서 한 프레임 튄다.
-   **창 위에 섰을 때**: `inPlace` 모션만 고른다. 창 위로 올라섰는데 발 옮기는 모션이 재생 중이면 제자리 모션으로 바꾼다. 발이 창 모서리 위에서 미끄러져 보이는 것을 막기 위해서다.
-   **Layered Animation** (계획):
    -   *하체*: 걷기/뛰기.
    -   *상체*: 손 흔들기/가리키기 (하체 동작 유지).
-   **Inverse Kinematics (IK)** (계획):
    -   **Head LookAt**: 사용자의 얼굴/마우스 커서를 응시.
    -   **Hand Reach**: 특정 아이콘이나 창을 가리키는 손 동작 보정.
