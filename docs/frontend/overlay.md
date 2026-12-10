# 프론트엔드 오버레이 기술 (Overlay Technology)

## 1. Electron 투명 윈도우 (Transparent Window)
-   **Click-Through**: 평소에는 마우스 이벤트를 통과시켜(Pass-through) 바탕화면 아이콘이나 뒤쪽 창을 클릭할 수 있게 함.
-   **Interactive Area**: 미쿠의 3D 모델이 있는 영역만 마우스 이벤트를 캡처(`setIgnoreMouseEvents` 동적 제어).
-   **모델 영역 크기**: 좌하단 고정, 높이 `min(1440px, 100vh)`에 너비는 높이의 2/3. 1080p에서도 머리가 잘리지 않는다. 캔버스 DPR은 `[1, 1.5]`로 제한한다.
-   **로딩**: 기본은 빌드된 `dist/`를 `app://miku` 스킴(`protocol.handle`)으로 띄우고, dev 서버는 `--miku-dev`/`MIKU_DEV=1`일 때만 쓴다. 단일 인스턴스로 동작한다.

## 2. 물리 엔진 및 상호작용 (Physics & Interaction)
-   **Window Parkour**:
    -   `Win32 API` (`EnumWindows`, `GetWindowRect`)를 통해 현재 열린 모든 창의 좌표 수집.
    -   창의 상단바(Title Bar)를 '바닥(Ground)'으로 인식하여 점프 및 착지.
-   **창에서 내려오기 (구현)**: 미쿠가 서 있는 창이 최소화·최대화되거나 발밑이 가려지면 페이드 대신 아래로 떨어져 기본 자리(좌하단)에 내려선다.
    -   감지는 메인 프로세스의 포그라운드 폴링(150ms, koffi로 user32/dwmapi 호출)에 얹었다. `foregroundWindow` 모듈은 win32 검사 후에만 `require`하여 Windows DLL을 로드한다. 창 위에 올라서기는 Windows 전용이다.
    -   최소화: 서 있던 창이 포그라운드가 아니게 됐는데 `IsWindow`·`IsWindowVisible`·`!IsIconic`·DWM cloaked 검사를 통과하지 못하면 최소화(닫힘·다른 가상 데스크톱 포함)로 본다. 최소화하면 Windows가 곧바로 다른 창을 포그라운드로 올리므로, 그 창으로 페이드해 버리지 않게 1초 동안 "서 있던 창이 막힘" 상태를 붙잡아 렌더러가 떨어지는 쪽을 고르게 한다.
    -   최대화: 포그라운드 창의 `IsZoomed`. 상단이 화면 꼭대기에 붙어 설 자리가 없다. 최대화가 아니어도 위쪽 여유가 머리 높이보다 작으면(창을 위로 끌어올림·스냅) 렌더러의 기존 여유 검사에 걸려 똑같이 떨어진다.
    -   가려짐: 렌더러가 발 구간(모델 상자 중앙 ±20% 너비)을 창 왼쪽 기준 오프셋으로 메인에 알린다(`miku:perch-feet`). 메인은 `GetWindow(GW_HWNDPREV)`로 그 창보다 z-order가 위인 창만 훑어 창 상단 12dip 띠와 겹치는 너비를 합친다. 50% 이상이 300ms 넘게 가려지면 떨어진다. 보이지 않는 창·최소화 창·cloaked 창·`WS_EX_TRANSPARENT`(클릭 통과 오버레이)·자기 창은 뺀다. 포그라운드 창 위에는 항상 위 창만 올 수 있어서 보통 몇 개만 본다. 발 위치를 아직 모르는 처음 올라선 창은 한 번 올라선 뒤에야 가려짐을 안다.
    -   표현: 3D 착지 모션이 없어서 모델 상자의 `left`(linear)와 `top`·`width`·`height`(자유낙하 곡선 `cubic-bezier(0.333, 0, 0.667, 0.333)` = t²)를 CSS transition으로 옮긴다. 시간은 낙차 d에 대해 `sqrt(2d / 4000px/s²)`, 250~800ms. 창 위 크기(0.5배)에서 기본 크기로 커지며 떨어진다.
    -   다시 올라서기: 떨어진 뒤에는 기존 규칙(포그라운드 창 위)으로 올라설 수 있는 상태가 1.2초 연속돼야 페이드로 올라선다. 가려짐·최대화가 풀렸다 걸렸다 하거나 창을 경계 근처에서 끌 때 오르내림이 깜빡이지 않게 하려는 값이다. 다른 창으로 옮겨 가는 경우(떨어진 적 없음)는 예전처럼 바로 페이드한다.
-   **구석으로 가기 (구현, 2026-10-14)**: 응답 태거가 `구석으로`(삐지거나 숨고 싶을 때, `docs/ai/voice.md` §4.4)를 고르면 미쿠가 화면 왼쪽 아래 구석으로 갔다가 돌아온다 (`App.tsx`의 `useCornerRetreat`).
    -   Electron 창은 작업 영역 전체를 덮는 투명 창이라 창 자체를 옮기지 않고, 떨어지기처럼 창 안의 모델 상자를 CSS transition으로 옮긴다.
    -   창 위에 서 있었으면 먼저 "설 자리 없음"으로 보고 기존 떨어지기(자유낙하 곡선)로 기본 자리까지 내려온 다음 구석으로 간다. 떨어지기가 끝나야 구석 이동 transition이 걸린다.
    -   구석 자리는 기본 크기 상자의 `left`를 상자 너비의 -30%로 둔 곳(몸은 화면 안에 남음). 0.9초(`ease-in-out`)에 걸쳐 가고, 5초 머문 뒤 같은 속도로 기본 자리에 돌아온다.
    -   돌아온 뒤에는 떨어진 뒤와 같은 규칙(올라설 수 있는 상태가 1.2초 이어지면 페이드)으로 다시 창 위에 올라선다.
-   **Desktop Icons**:
    -   바탕화면 아이콘의 핸들을 얻어 좌표 추적.
    -   미쿠가 발로 차면 아이콘 위치를 변경(`LVM_SETITEMPOSITION`).

## 3. 렌더링 최적화
-   **Language**: TypeScript (Type Safety & Autocomplete).
-   **Library**: React Three Fiber (R3F), `@pixiv/three-vrm` (Drei는 쓰지 않음).
-   **Performance**:
    -   프레임 제한 (평소 30fps, 상호작용 시 60fps+).
    -   GPU 리소스가 게임에 우선 할당되도록 `Low Priority` 모드 지원.

## 5. Multi-Platform Support (Mac/Mobile/Remote)
-   **Mode**: `Standalone` (Windows) vs `Remote Client` (Mac, iOS, Android, iPad).
-   **Remote Client Logic** (상세: `docs/planning/09_mobile_platform.md`):
    -   **Vision**: 화면 캡처 및 웹캠 프레임을 1fps(평상시) ~ 5fps(대화중)로 캡처하여 PC 서버로 전송.
        -   Mac: `ScreenCaptureKit`
        -   모바일: 플랫폼별 화면/웹캠 API. 웹캠은 **온/오프 토글** 지원 (프라이버시).
    -   **Audio**: 마이크 입력을 `Opus` 코덱으로 실시간 인코딩하여 전송.
    -   **Rendering**: 서버로부터 받은 감정/행동 지시(Action Packet)에 따라 로컬에서 3D 모델 렌더링.
    -   **No Physics**: Remote Client에서는 창 밟기(Parkour) 기능 비활성화 또는 제한적 적용.
