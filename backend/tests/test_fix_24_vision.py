import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import vision
from schemas.vision import Eye1Schema
from services import vision_service
from services.vision_service import VisionService

TOKEN = "test-vision-secret"


def make_client():
    app = FastAPI()
    app.include_router(vision.page_router)
    app.include_router(vision.router)
    client = TestClient(app)
    client.auth = ("miku", TOKEN)
    return client


def make_state():
    return Eye1Schema(
        timestamp=time.time(),
        frame_id=1,
        faces={"count": 0, "detected": False},
        gesture={"type": "none", "confidence": 0, "hand_count": 0},
        posture={"type": "normal", "confidence": 0},
        environment={"light": "normal", "light_level": 0.5, "motion": False},
        events={},
        summary="얼굴 없음",
    )


def running():
    return mock.patch.object(
        VisionService, "is_running", new_callable=mock.PropertyMock, return_value=True
    )


class VisionRouterFixTest(unittest.TestCase):
    def setUp(self):
        token = mock.patch.dict("os.environ", {"VISION_API_TOKEN": TOKEN})
        token.start()
        self.addCleanup(token.stop)

    def test_monitor_prevents_framing(self):
        with make_client() as client:
            response = client.get("/vision")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])

    def test_stop_timeout_returns_service_error(self):
        service = mock.Mock(is_running=True, camera_index=0)
        service.stop.return_value = False
        with mock.patch.object(vision, "get_vision_service", return_value=service):
            with make_client() as client:
                response = client.post("/api/vision/stop", headers={"X-Miku-Client": "1"})
        self.assertEqual(response.status_code, 503)

    def test_stop_success_returns_stopped_status(self):
        service = mock.Mock(is_running=False, camera_index=0)
        service.stop.return_value = True
        with mock.patch.object(vision, "get_vision_service", return_value=service):
            with make_client() as client:
                response = client.post("/api/vision/stop", headers={"X-Miku-Client": "1"})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["running"])

    def test_camera_restore_failure_reaches_client(self):
        with tempfile.TemporaryDirectory() as model_dir:
            service = VisionService(camera_index=0, fps=15, model_dir=Path(model_dir))
            worker = threading.Thread(target=service._stop_event.wait, daemon=True)
            worker.start()
            service._thread = worker
            with mock.patch.object(service, "_start_locked", wraps=service._start_locked) as restart:
                with mock.patch.object(vision_service, "probe_cameras", return_value=[]):
                    with mock.patch.object(vision, "get_vision_service", return_value=service):
                        with make_client() as client:
                            response = client.post(
                                "/api/vision/cameras", headers={"X-Miku-Client": "1"}
                            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("MediaPipe 모델 없음", response.json()["detail"])
        restart.assert_called_once_with(None)
        self.assertFalse(service.is_running)
        self.assertIn("MediaPipe 모델 없음", service.last_error)

    def test_state_context_uses_the_returned_frame(self):
        service = VisionService()
        service._state = make_state()
        service._state_at = time.monotonic()
        with running(), mock.patch.object(service, "get_context_text", return_value="다른 프레임"):
            with mock.patch.object(vision, "get_vision_service", return_value=service):
                with make_client() as client:
                    response = client.get("/api/vision/state")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["context_text"], f"[시각] 웹캠: {result['eye1']['summary']}.")

    def test_stale_state_has_no_context(self):
        service = VisionService()
        service._state = make_state()
        service._state_at = time.monotonic() - 10
        with running(), mock.patch.object(vision, "get_vision_service", return_value=service):
            with make_client() as client:
                response = client.get("/api/vision/state")
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["context_text"])
        self.assertEqual(response.json()["eye1"]["frame_id"], 1)
