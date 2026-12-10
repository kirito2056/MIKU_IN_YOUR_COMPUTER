import os
import unittest
from contextlib import ExitStack
from unittest import mock

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import main
from services import vision_service
from services.llamacpp_service import LlamaCppService


class MainChatRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch.dict(os.environ, {
            "VISION_AUTOSTART": "false",
            "IDLE_ENABLED": "false",
            "IDLE_ACTIVITY": "false",
        }))
        self.health_ok = self.stack.enter_context(mock.patch(
            "services.llamacpp_service.health_ok", return_value=False
        ))
        self.stack.enter_context(mock.patch.object(main, "health_ok", self.health_ok))
        self.llm = LlamaCppService(server_url="http://llm.invalid", autostart=False)
        self.llm.chat = mock.Mock(return_value="안녕")
        self.stack.enter_context(mock.patch.object(main, "get_llamacpp_service", return_value=self.llm))
        tts = mock.Mock()
        tts.health_status.return_value = {"ready": False, "configured": False}
        self.stack.enter_context(mock.patch.object(main, "get_tts_service", return_value=tts))
        self.stack.enter_context(mock.patch.object(vision_service, "_vision_service", None))
        for name in (
            "get_memory_service", "get_expression_service", "get_tagger_service",
            "build_reaction_service", "close_memory_service", "unload_tagger_service",
        ):
            self.stack.enter_context(mock.patch.object(main, name, return_value=None))

    def send_chat(self, client):
        return client.post("/api/chat", json={
            "message": "안녕", "use_memory": False, "use_vision": False,
        })

    def test_rest_chat_recovers_when_external_server_becomes_ready(self):
        with TestClient(main.app) as client:
            self.assertEqual(self.send_chat(client).status_code, 503)
            self.health_ok.return_value = True
            response = self.send_chat(client)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"response": "안녕", "model_loaded": True})
            self.llm.chat.assert_called_once()

    def test_first_websocket_recovers_without_an_http_health_check(self):
        with TestClient(main.app) as client:
            self.health_ok.return_value = True
            with client.websocket_connect(
                "/ws/chat", headers={"origin": main.ALLOWED_ORIGINS[0]}
            ) as websocket:
                websocket.send_json({
                    "type": "chat", "message": "안녕", "use_memory": False,
                    "use_vision": False, "with_tts": False, "stream": False,
                })
                self.assertEqual(websocket.receive_json(), {"type": "response", "message": "안녕"})

    def test_rejected_websocket_origin_does_not_trigger_recovery(self):
        with TestClient(main.app) as client:
            self.health_ok.reset_mock()
            self.health_ok.return_value = True
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws/chat", headers={"origin": "https://other.invalid"}):
                    self.fail("untrusted origin connected")
            self.health_ok.assert_not_called()

    def test_root_and_health_follow_server_failure(self):
        self.health_ok.return_value = True
        self.llm._is_loaded = True
        with TestClient(main.app) as client:
            self.assertTrue(client.get("/").json()["model_loaded"])
            self.assertTrue(client.get("/health").json()["model_loaded"])
            self.health_ok.return_value = False
            self.assertFalse(client.get("/").json()["model_loaded"])
            self.assertFalse(client.get("/health").json()["model_loaded"])
            self.assertEqual(self.send_chat(client).status_code, 503)

    def test_vision_page_restricts_framing(self):
        self.stack.enter_context(mock.patch.dict(os.environ, {"VISION_API_TOKEN": "test-vision-secret"}))
        with TestClient(main.app) as client:
            self.assertEqual(client.get("/vision").status_code, 401)
            response = client.get("/vision", auth=("miku", "test-vision-secret"))
            self.assertEqual(response.status_code, 200)
            self.assertIn(response.headers["x-frame-options"].upper(), {"DENY", "SAMEORIGIN"})
            self.assertRegex(
                response.headers["content-security-policy"],
                r"frame-ancestors\s+'(?:self|none)'(?:\s*;|\s*$)",
            )

    def test_disconnected_startup_log_names_actual_rest_route(self):
        with mock.patch("builtins.print") as output:
            with TestClient(main.app):
                pass
        logs = "\n".join(str(call.args[0]) for call in output.call_args_list if call.args)
        self.assertIn("/api/chat", logs)
        self.assertNotIn(" /chat", logs)
