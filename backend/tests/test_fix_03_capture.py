import threading
from types import SimpleNamespace

import pytest

from services import vision_service as vision


def test_blocked_camera_call_times_out_and_does_not_spawn_duplicates():
    unblock = threading.Event()
    cleaned = threading.Event()
    entered = threading.Event()

    def operation():
        entered.set()
        unblock.wait(timeout=3)
        return object()

    try:
        assert vision._camera_call(903, operation, 0.01, lambda result: cleaned.set()) is None
        assert entered.wait(1)
        assert vision._camera_call(903, lambda: "duplicate", 1) is None
    finally:
        unblock.set()
    assert cleaned.wait(1)


def test_open_capture_releases_late_driver_result(monkeypatch):
    unblock = threading.Event()
    released = threading.Event()

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            unblock.wait(timeout=3)
            return True, object()

        def release(self):
            released.set()

    cv2 = SimpleNamespace(CAP_ANY=0, VideoCapture=lambda index, backend: Capture())
    monkeypatch.setitem(vision.sys.modules, "cv2", cv2)
    monkeypatch.setattr(vision.sys, "platform", "linux")
    monkeypatch.setattr(vision, "CAMERA_OPEN_TIMEOUT_SEC", 0.1)
    try:
        assert vision._open_capture(904) is None
    finally:
        unblock.set()
    assert released.wait(1)


def test_probe_discovers_linux_camera_above_four(monkeypatch):
    monkeypatch.setattr(vision.sys, "platform", "linux")
    monkeypatch.setattr(vision.Path, "glob", lambda self, pattern: [vision.Path("/dev/video5")])
    monkeypatch.setattr(vision, "_probe_camera", lambda index: {"index": index} if index == 5 else None)
    assert vision.probe_cameras() == [{"index": 5}]


def test_probe_fallback_includes_configured_camera(monkeypatch):
    monkeypatch.setattr(vision.sys, "platform", "win32")
    monkeypatch.setenv("VISION_CAMERA_MAX_INDEX", "2")
    monkeypatch.setenv("VISION_CAMERA_INDEX", "7")
    monkeypatch.setattr(vision, "_probe_camera", lambda index: {"index": index})
    assert vision.probe_cameras() == [{"index": 0}, {"index": 1}, {"index": 2}, {"index": 7}]


def test_probe_includes_currently_selected_camera(monkeypatch):
    monkeypatch.setattr(vision.sys, "platform", "linux")
    monkeypatch.setattr(vision.Path, "glob", lambda self, pattern: [vision.Path("/dev/video0")])
    monkeypatch.setattr(vision, "_vision_service", SimpleNamespace(camera_index=12))
    monkeypatch.setattr(vision, "_probe_camera", lambda index: {"index": index})
    monkeypatch.setenv("VISION_CAMERA_INDEX", "0")
    assert vision.probe_cameras() == [{"index": 0}, {"index": 12}]


def test_open_capture_releases_on_driver_error(monkeypatch):
    released = threading.Event()

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            raise RuntimeError("driver failed")

        def release(self):
            released.set()

    cv2 = SimpleNamespace(VideoCapture=lambda index, backend: Capture())
    monkeypatch.setitem(vision.sys.modules, "cv2", cv2)
    with pytest.raises(RuntimeError, match="driver failed"):
        vision._open_capture_unbounded(0, 0)
    assert released.is_set()


def test_windows_falls_back_when_first_backend_read_blocks(monkeypatch):
    unblock = threading.Event()
    released = threading.Event()

    class Capture:
        def __init__(self, backend):
            self.backend = backend

        def isOpened(self):
            return True

        def read(self):
            if self.backend == 1:
                unblock.wait(timeout=3)
            return True, object()

        def release(self):
            released.set()

    monkeypatch.setattr(vision.sys, "platform", "win32")
    cv2 = SimpleNamespace(
        CAP_MSMF=1, CAP_DSHOW=2, VideoCapture=lambda index, backend: Capture(backend)
    )
    monkeypatch.setitem(vision.sys.modules, "cv2", cv2)
    monkeypatch.setattr(vision, "CAMERA_OPEN_TIMEOUT_SEC", 0.1)
    try:
        capture = vision._open_capture(905)
        assert capture.backend == 2
    finally:
        unblock.set()
    assert released.wait(1)


def test_probe_returns_when_thumbnail_read_blocks(monkeypatch):
    unblock = threading.Event()
    released = threading.Event()

    class Capture:
        def read(self):
            unblock.wait(timeout=3)
            raise RuntimeError("disconnected")

        def release(self):
            released.set()

    monkeypatch.setitem(vision.sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setattr(vision, "_open_capture", lambda index: Capture())
    monkeypatch.setattr(vision, "CAMERA_OPEN_TIMEOUT_SEC", 0.1)
    try:
        assert vision.probe_cameras(max_index=1) == []
    finally:
        unblock.set()
    assert released.wait(1)
