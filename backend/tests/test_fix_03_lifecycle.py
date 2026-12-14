import builtins
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from services import vision_service as vision


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.delenv("VISION_CAMERA_INDEX", raising=False)
    for filename in vision.MODEL_FILES.values():
        (tmp_path / filename).touch()
    instance = vision.VisionService(model_dir=tmp_path)
    yield instance
    instance.stop()


@pytest.fixture
def models(monkeypatch):
    resources = [Mock(), Mock(), Mock()]
    creators = [Mock(return_value=resource) for resource in resources]
    options = lambda **kwargs: SimpleNamespace(**kwargs)
    mp_vision = SimpleNamespace(
        FaceLandmarker=SimpleNamespace(create_from_options=creators[0]),
        GestureRecognizer=SimpleNamespace(create_from_options=creators[1]),
        PoseLandmarker=SimpleNamespace(create_from_options=creators[2]),
        FaceLandmarkerOptions=options,
        GestureRecognizerOptions=options,
        PoseLandmarkerOptions=options,
        RunningMode=SimpleNamespace(VIDEO=1),
    )
    mp_python = SimpleNamespace(BaseOptions=options, vision=mp_vision)
    tasks = SimpleNamespace(python=mp_python)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace(tasks=tasks))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", mp_python)
    return resources, creators


def test_stopped_service_does_not_supply_last_scene(service, monkeypatch):
    monkeypatch.setattr(vision.time, "monotonic", lambda: 100.0)
    service._state = SimpleNamespace(summary="previous scene")
    service._state_at = 100.0
    service._face_present = True
    assert service.get_context_text() is None
    assert service.face_present() is None


def test_scene_expiration_uses_monotonic_clock(service, monkeypatch):
    monkeypatch.setattr(vision.VisionService, "is_running", property(lambda self: True))
    monkeypatch.setattr(vision.time, "monotonic", lambda: 106.0)
    monkeypatch.setattr(vision.time, "time", lambda: 1.0)
    service._state = SimpleNamespace(summary="expired scene")
    service._state_at = 100.0
    service._face_present = True
    assert service.get_context_text() is None
    assert service.face_present() is None


def test_failed_library_import_is_reported_by_start(service, monkeypatch):
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "cv2":
            raise ImportError("opencv unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(vision.VisionServiceError, match="opencv unavailable"):
        service.start()
    assert "opencv unavailable" in service.last_error
    assert not service.is_running


def test_partial_model_initialization_closes_created_models(service, models):
    resources, creators = models
    creators[2].side_effect = RuntimeError("pose unavailable")
    with pytest.raises(vision.VisionServiceError, match="pose unavailable"):
        service.start()
    resources[0].close.assert_called_once()
    resources[1].close.assert_called_once()
    assert not service.is_running


def test_failed_camera_start_raises_and_preserves_selection(service, models, monkeypatch):
    resources, _ = models
    monkeypatch.setattr(vision, "_open_capture", lambda index: None)
    with pytest.raises(vision.VisionServiceError):
        service.start(camera_index=8)
    assert service.camera_index == 0
    assert not service.is_running
    assert service.last_error
    for resource in resources:
        resource.close.assert_called_once()


def test_failed_switch_preserves_existing_worker(service, models, monkeypatch):
    worker_stop = threading.Event()
    worker = threading.Thread(target=worker_stop.wait, daemon=True)
    worker.start()
    service._thread = worker
    monkeypatch.setattr(vision, "_open_capture", lambda index: None)
    try:
        with pytest.raises(vision.VisionServiceError):
            service.start(camera_index=8)
        assert service.camera_index == 0
        assert service._thread is worker
        assert worker.is_alive()
        assert not service._stop_event.is_set()
    finally:
        worker_stop.set()
        worker.join(timeout=1)


def test_stop_clears_preview(service):
    service._preview_jpeg = b"previous-camera"
    service.stop()
    assert service.get_preview_jpeg() is None


def test_start_discards_previous_preview_and_posture_duration(service, models, monkeypatch):
    capture = Mock()
    monkeypatch.setattr(vision, "_open_capture", lambda index: capture)
    monkeypatch.setattr(service, "_capture_frames", lambda *args: service._stop_event.wait())
    service._preview_jpeg = b"previous-camera"
    service._posture_issue_since = {"slouching": 1.0}
    service.start()
    assert service.is_running
    assert service.get_preview_jpeg() is None
    assert service._posture_issue_since == {}


@pytest.mark.parametrize("value", ["invalid", "nan", "inf", "-inf"])
def test_invalid_fps_environment_uses_valid_default(monkeypatch, value):
    monkeypatch.setenv("VISION_FPS", value)
    service = vision.VisionService()
    assert service.fps == 15.0


def test_invalid_camera_environment_uses_default(monkeypatch):
    monkeypatch.setenv("VISION_CAMERA_INDEX", "invalid")
    assert vision.VisionService().camera_index == 0


def test_repeated_frame_failure_stops_worker_and_allows_same_camera_restart(
    service, models, monkeypatch
):
    capture = Mock()
    capture.read.return_value = (False, None)
    monkeypatch.setattr(vision, "_open_capture", lambda index: capture)
    monkeypatch.setattr(service._stop_event, "wait", lambda timeout=None: False)
    try:
        service.start()
    except vision.VisionServiceError:
        pass
    if service._thread is not None:
        service._thread.join(timeout=2)
    assert not service.is_running
    assert capture.read.call_count == 3
    assert service.last_error
    capture.release.assert_called_once()

    running = threading.Event()
    finish = threading.Event()

    def capture_frames(*args):
        running.set()
        finish.wait(timeout=2)

    monkeypatch.setattr(service, "_capture_frames", capture_frames)
    try:
        service.start(camera_index=service.camera_index)
        assert running.wait(timeout=1)
        assert service.is_running
    finally:
        finish.set()


def test_valid_frame_after_read_failure_resets_retry_count_and_face_debounce(
    service, models, monkeypatch
):
    resources, _ = models
    capture = Mock()
    frame = object()
    capture.read.side_effect = [
        (False, None), (True, frame), (False, None), (False, None), (False, None)
    ]
    cv2 = SimpleNamespace(COLOR_BGR2RGB=1, cvtColor=lambda image, mode: image)
    mp = SimpleNamespace(Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB=1))
    service._face_present = True
    service._face_changed_at = 1.0
    observed_debounce = []

    def build_state(*args):
        observed_debounce.append(service._face_changed_at)
        return SimpleNamespace(summary="recovered")

    monkeypatch.setattr(service._stop_event, "wait", lambda timeout=None: False)
    monkeypatch.setattr(service, "_build_state", build_state)
    monkeypatch.setattr(service, "_render_preview", lambda *args: b"recovered")
    service._capture_frames(cv2, mp, capture, *resources)
    assert capture.read.call_count == 5
    assert observed_debounce == [None]
    assert service._state.summary == "recovered"
