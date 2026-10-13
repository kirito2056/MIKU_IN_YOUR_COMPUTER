import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import chat, idle
from services.idle_service import PROACTIVE_HEADER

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


def receive_until(ws, last_type):
    received = []
    while True:
        msg = ws.receive_json()
        received.append(msg)
        if msg["type"] == last_type:
            return received


class IdleWebSocketTest(unittest.TestCase):
    def test_trigger_requires_client_header(self):
        with make_client(FakeLlm()) as client:
            self.assertEqual(client.post("/api/idle/trigger", params={"trigger": "lunch"}).status_code, 403)
            res = client.post(
                "/api/idle/trigger", params={"trigger": "nope"}, headers={"X-Miku-Client": "1"}
            )
            self.assertEqual(res.status_code, 404)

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


if __name__ == "__main__":
    unittest.main()
