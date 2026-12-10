import json
import os
import unittest
from datetime import datetime
from unittest import mock

import anyio
from fastapi import FastAPI, WebSocketDisconnect
from fastapi.testclient import TestClient

from routers import chat, idle
from services.idle_service import PROACTIVE_HEADER, ActivitySample, IdlePolicy

ORIGIN = "http://localhost:5173"


class FakeLlm:
    _is_loaded = True

    def __init__(self):
        self.calls = []

    def is_available(self):
        return True

    def chat_stream(self, message, **kwargs):
        self.calls.append([{"role": "user", "content": message}])
        yield from ("응", "답")

    def chat_messages_stream(self, messages, **kwargs):
        self.calls.append(messages)
        yield from ("마스터, ", "밥은 먹었어?")


def make_client(llm: FakeLlm) -> TestClient:
    app = FastAPI()
    app.state.llm_service = llm
    app.state.tts_service = None
    app.state.allowed_origins = [ORIGIN]
    app.include_router(chat.router)
    app.include_router(idle.router)
    return TestClient(app)


def receive_until(ws, last_type, timeout=5.0, stop_on_error=True):
    async def collect():
        received = []
        with anyio.fail_after(timeout):
            while True:
                frame = await ws._send_rx.receive()
                ws._raise_on_close(frame)
                msg = json.loads(frame["text"])
                received.append(msg)
                if msg["type"] == last_type:
                    return received
                if stop_on_error and msg["type"] == "error":
                    raise AssertionError(f"Waiting for {last_type}, received {msg}")

    try:
        return ws.portal.call(collect)
    except TimeoutError as exc:
        raise AssertionError(f"Timed out waiting for {last_type}") from exc


class IdleWebSocketTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"IDLE_ENABLED": "true", "IDLE_ACTIVITY": "false"})
        env.start()
        self.addCleanup(env.stop)

    def test_receive_until_stops_on_chat_error(self):
        with make_client(FakeLlm()) as client:
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                ws.send_json({"type": "chat", "message": ""})
                with self.assertRaisesRegex(AssertionError, "메시지가 비어있습니다"):
                    receive_until(ws, "stream_end")

    def test_receive_until_times_out_on_silent_connection(self):
        with make_client(FakeLlm()) as client:
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                with self.assertRaisesRegex(AssertionError, "Timed out waiting for pong"):
                    receive_until(ws, "pong", timeout=0.05)
                ws.send_json({"type": "ping"})
                self.assertEqual(receive_until(ws, "pong"), [{"type": "pong"}])

    def test_missing_or_disallowed_origin_rejected(self):
        with make_client(FakeLlm()) as client:
            for headers in ({}, {"origin": "https://untrusted.example"}):
                with self.subTest(headers=headers):
                    with self.assertRaises(WebSocketDisconnect) as refused:
                        with client.websocket_connect("/ws/chat", headers=headers):
                            self.fail("WebSocket accepted with an unauthorized origin")
                    self.assertEqual(refused.exception.code, 1008)

    def test_trigger_requires_client_header(self):
        with make_client(FakeLlm()) as client:
            self.assertEqual(client.post("/api/idle/trigger", params={"trigger": "lunch"}).status_code, 403)
            res = client.post(
                "/api/idle/trigger", params={"trigger": "nope"}, headers={"X-Miku-Client": "1"}
            )
            self.assertEqual(res.status_code, 404)

    def test_request_markers_include_errors_after_text_response(self):
        with mock.patch.object(chat, "_react_without_tts", side_effect=RuntimeError("reaction failed")):
            with make_client(FakeLlm()) as client:
                with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                    for request_id in (1, 2, 3):
                        ws.send_json({
                            "type": "chat", "message": "안녕", "with_tts": False,
                            "use_memory": False, "request_id": request_id,
                        })
                    for request_id in (1, 2, 3):
                        received = receive_until(ws, "request_end", stop_on_error=False)
                        self.assertEqual(received[0], {"type": "request_start", "request_id": request_id})
                        self.assertEqual(received[-1], {"type": "request_end", "request_id": request_id})
                        self.assertEqual([msg["type"] for msg in received][-3:], [
                            "stream_end", "error", "request_end",
                        ])

    def test_request_markers_include_unexpected_handler_errors(self):
        with mock.patch.object(chat, "_handle_chat", side_effect=RuntimeError("unexpected failure")):
            with make_client(FakeLlm()) as client:
                with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                    ws.send_json({"type": "chat", "message": "안녕", "request_id": 1})
                    self.assertEqual(receive_until(ws, "request_end", stop_on_error=False), [
                        {"type": "request_start", "request_id": 1},
                        {"type": "error", "message": "unexpected failure", "request_id": 1},
                        {"type": "request_end", "request_id": 1},
                    ])
                    ws.send_json({"type": "ping"})
                    self.assertEqual(ws.receive_json(), {"type": "pong"})

    def test_proactive_flow(self):
        llm = FakeLlm()
        with make_client(llm) as client:
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                ws.send_json({"type": "chat", "message": "안녕", "with_tts": False, "use_memory": False})
                receive_until(ws, "stream_end")

                state = client.get("/api/idle/state").json()
                self.assertEqual(len(state["sessions"]), 1)
                self.assertEqual(state["sessions"][0]["blocked"], "recent_activity")

                res = client.post(
                    "/api/idle/trigger", params={"trigger": "lunch"}, headers={"X-Miku-Client": "1"}
                )
                self.assertEqual(res.json()["fired"], 1)

                received = receive_until(ws, "proactive_end")
                types = [m["type"] for m in received]
                self.assertEqual(types[0], "proactive_start")
                self.assertEqual(received[0]["trigger"], "lunch")
                self.assertIn("stream_end", types)
                self.assertEqual(
                    next(m for m in received if m["type"] == "stream_end")["message"],
                    "마스터, 밥은 먹었어?",
                )

                messages = llm.calls[-1]
                self.assertEqual(messages[0]["role"], "system")
                self.assertIn(PROACTIVE_HEADER, messages[0]["content"])
                self.assertEqual(messages[-1]["role"], "user")
                self.assertIn("점심시간", messages[-1]["content"])

                state = client.get("/api/idle/state").json()["sessions"][0]
                self.assertEqual(state["unanswered"], 1)
                self.assertEqual(state["history"][0]["trigger"], "lunch")

                ws.send_json({"type": "chat", "message": "먹었어", "with_tts": False, "use_memory": False})
                received = receive_until(ws, "stream_end")
                self.assertEqual(received[0]["type"], "stream_start")
                state = client.get("/api/idle/state").json()["sessions"][0]
                self.assertEqual(state["unanswered"], 0)

            self.assertEqual(client.get("/api/idle/state").json()["sessions"], [])

    def test_idle_loop_sends_lunch_greeting(self):
        policy = IdlePolicy(tick_s=0.02, activity_enabled=False)
        clock = mock.Mock()
        clock.now.return_value = datetime(2026, 1, 1, 11, 44)
        with (
            mock.patch.object(chat, "load_policy", return_value=policy),
            mock.patch.object(chat, "get_idle_clock", return_value=clock),
            make_client(FakeLlm()) as client,
            client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws,
        ):
            ws.send_json({
                "type": "chat", "message": "안녕", "with_tts": False, "use_memory": False, "request_id": 1,
            })
            self.assertIn("stream_end", [msg["type"] for msg in receive_until(ws, "request_end")])
            clock.now.return_value = datetime(2026, 1, 1, 12, 0)

            received = receive_until(ws, "proactive_end")
            self.assertEqual(received[0], {"type": "proactive_start", "trigger": "lunch"})
            self.assertEqual(
                [msg["message"] for msg in received if msg["type"] == "stream_end"],
                ["마스터, 밥은 먹었어?"],
            )


class ActivityWebSocketTest(unittest.TestCase):
    def setUp(self):
        self.input_idle = 1000.0
        policy = IdlePolicy(activity_tick_s=0.02)
        patches = [
            mock.patch.object(chat, "load_policy", lambda: policy),
            mock.patch.object(idle, "load_policy", lambda: policy),
            mock.patch.object(chat, "_memory_service_for", mock.AsyncMock(return_value=None)),
            mock.patch.object(
                chat, "_activity_sample", lambda now: ActivitySample(now, self.input_idle, None)
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_away_then_return_greeting(self):
        llm = FakeLlm()
        with make_client(llm) as client:
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                self.assertEqual(receive_until(ws, "activity"), [{"type": "activity", "state": "away"}])
                state = client.get("/api/idle/state").json()["sessions"][0]
                self.assertEqual(state["activity"]["mode"], "away")
                self.assertEqual(state["blocked"], "away")

                self.input_idle = 0.0
                self.assertEqual(receive_until(ws, "activity"), [{"type": "activity", "state": "active"}])
                received = receive_until(ws, "proactive_end")
                self.assertEqual(received[0], {"type": "proactive_start", "trigger": "return"})
                self.assertIn("16분 동안 자리를 비웠다가", llm.calls[-1][-1]["content"])

                state = client.get("/api/idle/state").json()["sessions"][0]
                self.assertEqual(state["history"][0]["trigger"], "return")
                self.assertEqual(state["activity"]["return_blocked"], "return_gap")

    def test_force_activity_endpoint(self):
        self.input_idle = 0.0
        with make_client(FakeLlm()) as client:
            self.assertEqual(client.post("/api/idle/activity", params={"state": "away"}).status_code, 403)
            headers = {"X-Miku-Client": "1"}
            res = client.post("/api/idle/activity", params={"state": "nap"}, headers=headers)
            self.assertEqual(res.status_code, 400)
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                self.assertEqual(receive_until(ws, "activity"), [{"type": "activity", "state": "active"}])
                res = client.post(
                    "/api/idle/activity", params={"state": "away", "minutes": "-inf"}, headers=headers
                )
                self.assertIn(res.status_code, (400, 422))
                res = client.post("/api/idle/activity", params={"state": "away"}, headers=headers)
                self.assertEqual(res.json(), {"state": "away", "minutes": 30.0, "sessions": 1})
                self.assertEqual(receive_until(ws, "activity"), [{"type": "activity", "state": "away"}])


if __name__ == "__main__":
    unittest.main()
