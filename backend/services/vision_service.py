import math
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import ExitStack
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from schemas.vision import (
    EnvironmentInfo,
    EventsInfo,
    Eye1Schema,
    FaceExpression,
    FacesInfo,
    GestureInfo,
    PostureInfo,
    generate_eye1_summary,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = BACKEND_DIR / "models" / "mediapipe"

MODEL_FILES = {
    "face": "face_landmarker.task",
    "gesture": "gesture_recognizer.task",
    "pose": "pose_landmarker_lite.task",
}

OSC_WINDOW_SEC = 1.5
NOD_MIN_AMPLITUDE = 0.015
WAVE_MIN_AMPLITUDE = 0.04
MIN_REVERSALS = 2
GESTURE_COOLDOWN_SEC = 2.0
SCREEN_COVER_AREA = 0.45
POSTURE_HOLD_SEC = 3.0
FACE_DEBOUNCE_SEC = 1.0
CAMERA_OPEN_TIMEOUT_SEC = 2.0

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
MIKU_TEAL_BGR = (187, 197, 57)


def _count_reversals(series: list, min_amplitude: float) -> int:
    reversals = 0
    direction = 0
    low = high = series[0] if series else 0.0
    for v in series[1:]:
        low = min(low, v)
        high = max(high, v)
        if direction != 1 and v - low >= min_amplitude:
            reversals += int(direction == -1)
            direction = 1
            high = v
        elif direction != -1 and high - v >= min_amplitude:
            reversals += int(direction == 1)
            direction = -1
            low = v
    return reversals


def _rotation_to_pitch_deg(matrix: np.ndarray) -> float:
    r = matrix[:3, :3]
    pitch = math.degrees(math.atan2(r[2][1], r[2][2]))
    return pitch


class VisionServiceError(Exception):
    pass


def _open_capture_unbounded(index: int, backend):
    import cv2

    cap = cv2.VideoCapture(index, backend)
    keep = False
    try:
        if not cap.isOpened():
            return None
        deadline = time.monotonic() + CAMERA_OPEN_TIMEOUT_SEC
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                keep = True
                return cap
            time.sleep(0.1)
        return None
    finally:
        if not keep:
            cap.release()


_camera_operations = set()
_camera_operations_lock = threading.Lock()


def _camera_call(key, operation, timeout, cleanup=None):
    result = Future()

    def run():
        try:
            value = operation()
        except BaseException as exc:
            with _camera_operations_lock:
                _camera_operations.discard(key)
                if not result.cancelled():
                    result.set_exception(exc)
            return
        with _camera_operations_lock:
            if not result.cancelled():
                _camera_operations.discard(key)
                result.set_result(value)
                return
        try:
            if value is not None and cleanup is not None:
                cleanup(value)
        finally:
            with _camera_operations_lock:
                _camera_operations.discard(key)

    with _camera_operations_lock:
        if key in _camera_operations:
            return None
        threading.Thread(target=run, daemon=True).start()
        _camera_operations.add(key)
    try:
        return result.result(timeout)
    except FutureTimeoutError:
        with _camera_operations_lock:
            if result.cancel():
                return None
            return result.result()


def _open_capture(index: int):
    import cv2

    backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        cap = _camera_call(
            (index, backend),
            lambda backend=backend: _open_capture_unbounded(index, backend),
            CAMERA_OPEN_TIMEOUT_SEC,
            lambda cap: cap.release(),
        )
        if cap is not None:
            return cap
    return None


def _probe_camera(index):
    import base64
    import cv2

    cap = _open_capture(index)
    if cap is None:
        return None
    try:
        frame = None
        for _ in range(10):
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
            time.sleep(0.05)
        if frame is None:
            return None
        h, w = frame.shape[:2]
        thumb = cv2.resize(frame, (240, max(1, int(240 * h / max(w, 1)))))
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return {
            "index": index,
            "width": w,
            "height": h,
            "brightness": round(float(frame.mean()) / 255.0, 2),
            "thumbnail_b64": base64.b64encode(buf).decode("ascii") if ok else None,
        }
    finally:
        cap.release()


def probe_cameras(max_index: Optional[int] = None) -> list:
    if max_index is not None:
        indices = set(range(max_index))
    else:
        devices = list(Path("/dev").glob("video[0-9]*")) if sys.platform.startswith("linux") else []
        indices = {int(path.name[5:]) for path in devices if path.name[5:].isdigit()}
        if not indices:
            try:
                limit = max(0, int(os.getenv("VISION_CAMERA_MAX_INDEX", "10")))
            except ValueError:
                limit = 10
            indices = set(range(limit + 1))
        try:
            indices.add(max(0, int(os.getenv("VISION_CAMERA_INDEX", "0"))))
        except ValueError:
            pass
        service = _vision_service
        if service is not None:
            indices.add(service.camera_index)
    results = []
    backend_count = 2 if sys.platform == "win32" else 1
    timeout = CAMERA_OPEN_TIMEOUT_SEC * backend_count + 1.0
    for index in sorted(indices):
        result = _camera_call(index, lambda index=index: _probe_camera(index), timeout)
        if result is not None:
            results.append(result)
    return results


class VisionService:
    def __init__(
        self,
        camera_index: Optional[int] = None,
        fps: Optional[float] = None,
        model_dir: Optional[Path] = None,
    ):
        try:
            self.camera_index = camera_index if camera_index is not None else int(
                os.getenv("VISION_CAMERA_INDEX", "0")
            )
        except ValueError:
            self.camera_index = 0
        try:
            self.fps = fps if fps is not None else float(os.getenv("VISION_FPS", "15"))
        except ValueError:
            self.fps = 15.0
        if not math.isfinite(self.fps):
            self.fps = 15.0
        self.model_dir = Path(model_dir or os.getenv("VISION_MODEL_DIR", DEFAULT_MODEL_DIR))

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._control_lock = threading.Lock()
        self._state: Optional[Eye1Schema] = None
        self._state_at: float = 0.0
        self._error: Optional[str] = None

        self._nose_hist: deque = deque()
        self._hand_x_hist: dict = {}
        self._last_gesture: tuple = ("none", 0.0)
        self._posture_issue_since: dict = {}
        self._face_present: bool = False
        self._face_changed_at: Optional[float] = None
        self._prev_gray_small: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._preview_jpeg: Optional[bytes] = None


    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    def start(self, camera_index: Optional[int] = None) -> None:
        with self._control_lock:
            self._start_locked(camera_index)

    def _start_locked(self, camera_index: Optional[int]) -> None:
        index = self.camera_index if camera_index is None else camera_index
        if self.is_running and index == self.camera_index and not self._stop_event.is_set():
            return
        missing = [
            name for name, fname in MODEL_FILES.items()
            if not (self.model_dir / fname).exists()
        ]
        if missing:
            self._error = (
                f"MediaPipe 모델 없음: {missing}. "
                f"`python scripts/download_vision_models.py` 먼저 실행 ({self.model_dir})"
            )
            raise VisionServiceError(self._error)
        started = Future()
        worker = threading.Thread(
            target=self._run, args=(index, started), daemon=True, name="vision-eye1"
        )
        worker.start()
        started.result()

    def stop(self) -> bool:
        with self._control_lock:
            return self._stop_locked()

    def _stop_locked(self) -> bool:
        with self._lock:
            self._stop_event.set()
            self._preview_jpeg = None
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=5)
        if thread.is_alive():
            self._error = "캡처 스레드 종료 대기 시간 초과 (종료 중)"
            return False
        self._thread = None
        return True

    def probe(self) -> Tuple[list, bool]:
        with self._control_lock:
            was_running = self.is_running
            should_resume = was_running and not self._stop_event.is_set()
            if not self._stop_locked():
                raise VisionServiceError(
                    "캡처 스레드가 아직 종료되지 않아 카메라를 훑을 수 없습니다. 잠시 후 다시 시도하세요."
                )
            try:
                cameras = probe_cameras()
            finally:
                if should_resume:
                    try:
                        self._start_locked(None)
                    except VisionServiceError as e:
                        raise VisionServiceError(f"카메라 검색 후 캡처 복구 실패: {e}") from e
            return cameras, was_running

    def get_state(self) -> Optional[Eye1Schema]:
        with self._lock:
            return self._state

    def _has_fresh_state(self, max_age_sec: float) -> bool:
        return (
            self._state is not None
            and self.is_running
            and not self._stop_event.is_set()
            and time.monotonic() - self._state_at <= max_age_sec
        )

    def get_state_and_context(
        self, max_age_sec: float = 5.0
    ) -> Tuple[Optional[Eye1Schema], Optional[str]]:
        with self._lock:
            if not self._has_fresh_state(max_age_sec):
                return self._state, None
            return self._state, f"[시각] 웹캠: {self._state.summary}."

    def get_context_text(self, max_age_sec: float = 5.0) -> Optional[str]:
        return self.get_state_and_context(max_age_sec)[1]

    def face_present(self, max_age_sec: float = 5.0) -> Optional[bool]:
        with self._lock:
            if not self._has_fresh_state(max_age_sec):
                return None
            return self._face_present

    def get_preview_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._preview_jpeg


    def _load_models(self, resources: ExitStack):
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            face_lm = mp_vision.FaceLandmarker.create_from_options(
                mp_vision.FaceLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(self.model_dir / MODEL_FILES["face"])
                    ),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_faces=3,
                    output_face_blendshapes=True,
                    output_facial_transformation_matrixes=True,
                )
            )
            resources.callback(face_lm.close)
            gesture_rec = mp_vision.GestureRecognizer.create_from_options(
                mp_vision.GestureRecognizerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(self.model_dir / MODEL_FILES["gesture"])
                    ),
                    running_mode=mp_vision.RunningMode.VIDEO,
                    num_hands=2,
                )
            )
            resources.callback(gesture_rec.close)
            pose_lm = mp_vision.PoseLandmarker.create_from_options(
                mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(
                        model_asset_path=str(self.model_dir / MODEL_FILES["pose"])
                    ),
                    running_mode=mp_vision.RunningMode.VIDEO,
                )
            )
            resources.callback(pose_lm.close)
        except Exception as e:
            raise VisionServiceError(f"MediaPipe 초기화 실패: {e}") from e
        return cv2, mp, face_lm, gesture_rec, pose_lm

    def _run(self, index: int, started: Future) -> None:
        try:
            with ExitStack() as resources:
                cv2, mp, face_lm, gesture_rec, pose_lm = self._load_models(resources)
                cap = _open_capture(index)
                if cap is None:
                    raise VisionServiceError(
                        f"웹캠 열기 실패 (index={index}). "
                        "다른 앱이 카메라를 쓰고 있거나 인덱스가 바뀌었을 수 있음 — "
                        "모니터 페이지에서 카메라를 다시 선택해봐."
                    )
                resources.callback(cap.release)
                if not self._stop_locked():
                    raise VisionServiceError("이전 캡처 스레드가 아직 종료되지 않았습니다.")
                with self._lock:
                    self._state = None
                    self._posture_issue_since.clear()
                    self._face_present = False
                    self._face_changed_at = None
                    self._nose_hist.clear()
                    self._hand_x_hist.clear()
                    self._last_gesture = ("none", 0.0)
                    self._prev_gray_small = None
                    self._stop_event.clear()
                    self._error = None
                    self.camera_index = index
                    self._thread = threading.current_thread()
                started.set_result(None)
                try:
                    self._capture_frames(cv2, mp, cap, face_lm, gesture_rec, pose_lm)
                finally:
                    with self._lock:
                        self._stop_event.set()
                        self._preview_jpeg = None
        except BaseException as e:
            error = str(e) or type(e).__name__
            self._error = error
            if not started.done():
                started.set_exception(VisionServiceError(error))
            if not isinstance(e, Exception):
                raise

    def _capture_frames(self, cv2, mp, cap, face_lm, gesture_rec, pose_lm) -> None:
        interval = 1.0 / max(self.fps, 0.5)
        t0 = time.monotonic()
        read_failures = 0
        while not self._stop_event.is_set():
            tick = time.monotonic()
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                self._face_changed_at = None
                self._error = "프레임 읽기 실패"
                read_failures += 1
                if read_failures >= 3:
                    return
                self._stop_event.wait(1.0)
                continue
            read_failures = 0

            try:
                ts_ms = int((time.monotonic() - t0) * 1000)
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                face_res = face_lm.detect_for_video(mp_image, ts_ms)
                gesture_res = gesture_rec.recognize_for_video(mp_image, ts_ms)
                pose_res = pose_lm.detect_for_video(mp_image, ts_ms)

                state = self._build_state(frame_bgr, face_res, gesture_res, pose_res)
                preview = self._render_preview(
                    cv2, frame_bgr, face_res, gesture_res, pose_res, state
                )
            except Exception as e:
                self._face_changed_at = None
                self._error = f"프레임 처리 실패: {type(e).__name__}: {e}"
                self._stop_event.wait(1.0)
                continue

            with self._lock:
                if self._stop_event.is_set():
                    return
                self._state = state
                self._state_at = time.monotonic()
                self._preview_jpeg = preview
                self._error = None

            elapsed = time.monotonic() - tick
            if elapsed < interval:
                self._stop_event.wait(interval - elapsed)


    def _render_preview(
        self, cv2, frame_bgr, face_res, gesture_res, pose_res, state
    ) -> Optional[bytes]:
        frame = cv2.flip(frame_bgr, 1)
        h, w = frame.shape[:2]

        def pt(p):
            return int((1.0 - p.x) * w), int(p.y * h)

        for hand in gesture_res.hand_landmarks or []:
            pts = [pt(p) for p in hand]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(frame, (x, y), 4, MIKU_TEAL_BGR, -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 4, (40, 40, 40), 1, cv2.LINE_AA)

        for expr in state.faces.expressions:
            bx, by, bw, bh = expr.bbox
            p1 = (int((1.0 - bx - bw) * w), int(by * h))
            p2 = (int((1.0 - bx) * w), int((by + bh) * h))
            cv2.rectangle(frame, p1, p2, MIKU_TEAL_BGR, 1, cv2.LINE_AA)
            cv2.putText(
                frame, expr.type, (p1[0], max(14, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, MIKU_TEAL_BGR, 1, cv2.LINE_AA,
            )

        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks[0]
            cv2.line(frame, pt(lm[11]), pt(lm[12]), (160, 160, 160), 2, cv2.LINE_AA)

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return bytes(buf) if ok else None


    def _build_state(self, frame_bgr, face_res, gesture_res, pose_res) -> Eye1Schema:
        import cv2

        now = time.monotonic()
        self._frame_id += 1

        faces = self._analyze_faces(face_res)
        environment = self._analyze_environment(frame_bgr, cv2)
        gesture = self._analyze_gesture(face_res, gesture_res, now)
        posture = self._analyze_posture(
            face_res, pose_res, now, frame_bgr.shape[1], frame_bgr.shape[0]
        )
        events = self._analyze_events(faces, environment, now)

        eye1 = Eye1Schema(
            timestamp=time.time(),
            frame_id=self._frame_id,
            faces=faces,
            gesture=gesture,
            posture=posture,
            environment=environment,
            events=events,
            summary="",
        )
        eye1.summary = generate_eye1_summary(eye1)
        return eye1

    def _analyze_faces(self, face_res) -> FacesInfo:
        landmarks_list = face_res.face_landmarks or []
        count = len(landmarks_list)
        expressions = []

        for i, landmarks in enumerate(landmarks_list):
            xs = [p.x for p in landmarks]
            ys = [p.y for p in landmarks]
            bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]

            expr_type, expr_conf = "neutral", 0.5
            if face_res.face_blendshapes and i < len(face_res.face_blendshapes):
                scores = {
                    c.category_name: c.score for c in face_res.face_blendshapes[i]
                }
                expr_type, expr_conf = self._classify_expression(scores)
            expressions.append(
                FaceExpression(type=expr_type, confidence=round(expr_conf, 2), bbox=bbox)
            )

        return FacesInfo(
            count=min(count, 10),
            detected=count > 0,
            recognized_user=None,
            confidence=None,
            expressions=expressions,
        )

    @staticmethod
    def _classify_expression(s: dict) -> tuple:
        smile = (s.get("mouthSmileLeft", 0) + s.get("mouthSmileRight", 0)) / 2
        frown = (s.get("mouthFrownLeft", 0) + s.get("mouthFrownRight", 0)) / 2
        brow_down = (s.get("browDownLeft", 0) + s.get("browDownRight", 0)) / 2
        brow_up = (
            s.get("browInnerUp", 0)
            + s.get("browOuterUpLeft", 0)
            + s.get("browOuterUpRight", 0)
        ) / 3
        jaw_open = s.get("jawOpen", 0)
        eyes_closed = (s.get("eyeBlinkLeft", 0) + s.get("eyeBlinkRight", 0)) / 2

        if jaw_open > 0.4 and brow_up > 0.25:
            return "surprised", min(1.0, (jaw_open + brow_up) / 2 + 0.3)
        if smile > 0.4:
            return "happy", min(1.0, smile + 0.3)
        if brow_down > 0.4:
            return "angry", min(1.0, brow_down + 0.3)
        if frown > 0.3:
            return "sad", min(1.0, frown + 0.4)
        if eyes_closed > 0.7:
            return "tired", min(1.0, eyes_closed)
        return "neutral", 0.6

    def _analyze_gesture(self, face_res, gesture_res, now: float) -> GestureInfo:
        hand_landmarks = gesture_res.hand_landmarks or []
        hand_count = min(len(hand_landmarks), 2)
        top_gestures = [g[0] for g in (gesture_res.gestures or []) if g]

        cutoff = now - OSC_WINDOW_SEC
        if face_res.face_landmarks:
            noses = [landmarks[1] for landmarks in face_res.face_landmarks]
            nose = noses[0]
            if self._nose_hist:
                _, last_x, last_y = self._nose_hist[-1]
                nose = min(
                    noses, key=lambda p: (p.x - last_x) ** 2 + (p.y - last_y) ** 2
                )
                if math.hypot(nose.x - last_x, nose.y - last_y) > 0.15:
                    self._nose_hist.clear()
            self._nose_hist.append((now, nose.x, nose.y))
        else:
            self._nose_hist.clear()
        while self._nose_hist and self._nose_hist[0][0] < cutoff:
            self._nose_hist.popleft()

        hand_labels = [
            categories[0].category_name if categories else None
            for categories in (getattr(gesture_res, "handedness", None) or [])
        ]
        hand_histories = {}
        for i, gestures in enumerate(gesture_res.gestures or []):
            if not gestures or gestures[0].category_name != "Open_Palm":
                continue
            if i >= len(hand_landmarks):
                continue
            label = hand_labels[i] if i < len(hand_labels) else None
            key = label if label and hand_labels.count(label) == 1 else i
            history = self._hand_x_hist.get(key, deque())
            cx = float(np.mean([p.x for p in hand_landmarks[i]]))
            history.append((now, cx))
            while history and history[0][0] < cutoff:
                history.popleft()
            hand_histories[key] = history
        self._hand_x_hist = hand_histories

        detected, conf = "none", 0.0

        for lm in hand_landmarks:
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            if (max(xs) - min(xs)) * (max(ys) - min(ys)) > SCREEN_COVER_AREA:
                detected, conf = "screen_cover", 0.8
                break

        if detected == "none":
            for history in self._hand_x_hist.values():
                xs = [x for _, x in history]
                if len(xs) < 4:
                    continue
                if _count_reversals(xs, WAVE_MIN_AMPLITUDE) >= MIN_REVERSALS:
                    detected, conf = "wave", 0.85
                    break

        if detected == "none":
            for g in top_gestures:
                if g.category_name == "Thumb_Up" and g.score > 0.5:
                    detected, conf = "thumbs_up", g.score
                    break
                if g.category_name == "Pointing_Up" and g.score > 0.5:
                    detected, conf = "point", g.score
                    break

        if detected == "none" and len(self._nose_hist) >= 4:
            xs = [x for _, x, _ in self._nose_hist]
            ys = [y for _, _, y in self._nose_hist]
            nod_rev = _count_reversals(ys, NOD_MIN_AMPLITUDE)
            shake_rev = _count_reversals(xs, NOD_MIN_AMPLITUDE)
            if nod_rev >= MIN_REVERSALS and nod_rev >= shake_rev:
                detected, conf = "nod", 0.75
            elif shake_rev >= MIN_REVERSALS:
                detected, conf = "shake_head", 0.75

        last_type, last_at = self._last_gesture
        if detected != "none":
            if detected == last_type and now - last_at < GESTURE_COOLDOWN_SEC:
                detected, conf = "none", 0.0
            else:
                self._last_gesture = (detected, now)
                if detected in ("nod", "shake_head"):
                    self._nose_hist.clear()
                if detected == "wave":
                    self._hand_x_hist.clear()

        return GestureInfo(type=detected, confidence=round(conf, 2), hand_count=hand_count)

    def _analyze_posture(
        self, face_res, pose_res, now: float, frame_width: int = 1, frame_height: int = 1
    ) -> PostureInfo:
        head_angle = None
        if face_res.facial_transformation_matrixes:
            head_angle = round(
                _rotation_to_pitch_deg(
                    np.array(face_res.facial_transformation_matrixes[0])
                ),
                1,
            )

        pose_landmarks = pose_res.pose_landmarks or []
        if not pose_landmarks:
            self._posture_issue_since.clear()
            return PostureInfo(type="unknown", head_angle=head_angle, confidence=0.0)

        shoulder_alignment = None
        candidate = "normal"
        lm = pose_landmarks[0]
        l_sh, r_sh = lm[11], lm[12]
        l_ear, r_ear = lm[7], lm[8]
        nose = lm[0]

        dx, dy = r_sh.x - l_sh.x, r_sh.y - l_sh.y
        if abs(dx) > 1e-6:
            shoulder_alignment = round(
                math.degrees(math.atan2(dy * frame_height, dx * frame_width)) - 180.0,
                1,
            )
            if shoulder_alignment < -180:
                shoulder_alignment += 360

        shoulder_w = abs(dx)
        shoulder_mid_y = (l_sh.y + r_sh.y) / 2
        ear_z = (l_ear.z + r_ear.z) / 2
        shoulder_z = (l_sh.z + r_sh.z) / 2

        if shoulder_alignment is not None and abs(shoulder_alignment) > 10:
            candidate = "leaning_left" if shoulder_alignment > 0 else "leaning_right"
        elif ear_z - shoulder_z < -0.25 and (head_angle is None or head_angle < -8):
            candidate = "forward_head"
        elif shoulder_w > 1e-6 and (shoulder_mid_y - nose.y) / shoulder_w < 0.45:
            candidate = "slouching"

        if candidate == "normal":
            self._posture_issue_since.clear()
            return PostureInfo(
                type="normal",
                head_angle=head_angle,
                shoulder_alignment=shoulder_alignment,
                confidence=0.8,
            )

        first_seen = self._posture_issue_since.setdefault(candidate, now)
        self._posture_issue_since = {candidate: first_seen}
        confirmed = now - first_seen >= POSTURE_HOLD_SEC
        return PostureInfo(
            type=candidate if confirmed else "normal",
            head_angle=head_angle,
            shoulder_alignment=shoulder_alignment,
            confidence=0.6 if confirmed else 0.4,
        )

    def _analyze_environment(self, frame_bgr, cv2) -> EnvironmentInfo:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 36))
        mean = float(np.mean(small))
        level = round(mean / 255.0, 2)
        if mean > 170:
            light = "bright"
        elif mean > 90:
            light = "normal"
        elif mean > 40:
            light = "dark"
        else:
            light = "very_dark"

        motion = False
        if self._prev_gray_small is not None:
            diff = float(np.mean(np.abs(small.astype(np.int16) - self._prev_gray_small)))
            motion = diff > 8.0
        self._prev_gray_small = small.astype(np.int16)

        return EnvironmentInfo(light=light, light_level=level, motion=motion)

    def _analyze_events(self, faces: FacesInfo, env: EnvironmentInfo, now: float) -> EventsInfo:
        appeared = disappeared = False
        if faces.detected != self._face_present:
            if self._face_changed_at is None:
                self._face_changed_at = now
            elif now - self._face_changed_at > FACE_DEBOUNCE_SEC:
                if faces.detected:
                    appeared = True
                else:
                    disappeared = True
                self._face_present = faces.detected
                self._face_changed_at = None
        else:
            self._face_changed_at = None

        return EventsInfo(
            ghost=faces.detected and env.light == "very_dark",
            multiple_faces=faces.count >= 2,
            face_appeared=appeared,
            face_disappeared=disappeared,
        )


_vision_service: Optional[VisionService] = None


def get_vision_service() -> VisionService:
    global _vision_service
    if _vision_service is None:
        _vision_service = VisionService()
    return _vision_service
