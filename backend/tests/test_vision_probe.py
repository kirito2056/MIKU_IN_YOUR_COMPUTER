import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import vision
from services import vision_service
from services.vision_service import MODEL_FILES, VisionService, VisionServiceError

HEADERS = {"X-Miku-Client": "1"}


class VisionProbeTest(unittest.TestCase):
    def setUp(self):
        model_dir = tempfile.TemporaryDirectory()
        self.addCleanup(model_dir.cleanup)
        for name in MODEL_FILES.values():
            (Path(model_dir.name) / name).touch()
        self.service = VisionService(camera_index=0, fps=15, model_dir=Path(model_dir.name))
        self.addCleanup(self.service.stop)
        self.probing = threading.Event()
        self.release = threading.Event()
        self.release.set()
        patches = [
            mock.patch.dict("os.environ", {"VISION_API_TOKEN": "test-vision-secret"}),
            mock.patch.object(VisionService, "_load_models", lambda service, resources: (None,) * 5),
            mock.patch.object(vision_service, "_open_capture", lambda index: mock.Mock()),
            mock.patch.object(
                VisionService, "_capture_frames", lambda service, *args: service._stop_event.wait()
            ),
            mock.patch.object(vision_service, "probe_cameras", self.fake_probe),
            mock.patch.object(vision, "get_vision_service", lambda: self.service),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def fake_probe(self):
        self.probing.set()
        self.release.wait(5)
        return []

    def client(self):
        app = FastAPI()
        app.include_router(vision.router)
        app.include_router(vision.page_router)
        client = TestClient(app)
        client.auth = ("miku", "test-vision-secret")
        return client

    def test_all_vision_routes_require_secret(self):
        client = self.client()
        for method, path in (
            ("post", "/api/vision/start"),
            ("post", "/api/vision/stop"),
            ("post", "/api/vision/cameras"),
            ("get", "/api/vision/preview"),
            ("get", "/api/vision/state"),
            ("get", "/vision"),
        ):
            with self.subTest(path=path):
                response = getattr(client, method)(path, headers=HEADERS, auth=None)
                self.assertEqual(response.status_code, 401)
                response = getattr(client, method)(
                    path, headers=HEADERS, auth=("miku", "incorrect-secret")
                )
                self.assertEqual(response.status_code, 401)
        self.assertFalse(self.service.is_running)

    def test_unconfigured_secret_disables_vision_routes(self):
        with mock.patch.dict("os.environ", {"VISION_API_TOKEN": ""}):
            response = self.client().post("/api/vision/start", headers=HEADERS)
        self.assertEqual(response.status_code, 503)
        self.assertFalse(self.service.is_running)

    def test_authenticated_controls_still_require_client_header(self):
        response = self.client().post("/api/vision/start")
        self.assertEqual(response.status_code, 403)
        self.assertFalse(self.service.is_running)

    def test_authenticated_monitor_and_state_are_available(self):
        client = self.client()
        self.assertEqual(client.get("/vision").status_code, 200)
        self.assertEqual(client.get("/api/vision/state").status_code, 200)

    def test_probe_resumes_capture_that_was_running(self):
        self.service.start()
        res = self.client().post("/api/vision/cameras", headers=HEADERS)
        self.assertEqual(res.json(), {"cameras": [], "was_running": True, "current_index": 0})
        self.assertTrue(self.service.is_running)

    def test_probe_leaves_stopped_capture_stopped(self):
        res = self.client().post("/api/vision/cameras", headers=HEADERS)
        self.assertEqual(res.json()["was_running"], False)
        self.assertFalse(self.service.is_running)

    def test_stop_during_probe_is_not_undone_by_resume(self):
        self.service.start()
        self.release.clear()
        probe = threading.Thread(target=self.service.probe)
        probe.start()
        self.assertTrue(self.probing.wait(5))
        stop = threading.Thread(target=self.service.stop)
        stop.start()
        stop.join(0.3)
        self.assertTrue(stop.is_alive())
        self.release.set()
        probe.join(5)
        stop.join(5)
        self.assertFalse(self.service.is_running)

    def test_probe_reports_capture_thread_that_will_not_stop(self):
        with mock.patch.object(VisionService, "_stop_locked", return_value=False):
            with self.assertRaises(VisionServiceError):
                self.service.probe()
            res = self.client().post("/api/vision/cameras", headers=HEADERS)
        self.assertEqual(res.status_code, 503)

    def test_stop_timeout_is_reported_and_probe_preserves_stop_request(self):
        thread = mock.Mock()
        thread.is_alive.return_value = True
        self.service._thread = thread
        response = self.client().post("/api/vision/stop", headers=HEADERS)
        self.assertEqual(response.status_code, 503)
        self.assertTrue(self.service._stop_event.is_set())
        thread.is_alive.side_effect = [True, False]
        with mock.patch.object(self.service, "_start_locked") as restart:
            cameras, was_running = self.service.probe()
        self.assertEqual(cameras, [])
        self.assertTrue(was_running)
        self.assertFalse(self.service.is_running)
        restart.assert_not_called()


if __name__ == "__main__":
    unittest.main()
