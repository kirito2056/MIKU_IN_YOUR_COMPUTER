import asyncio
import os
import unittest
from unittest import mock

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from routers import chat

ORIGIN = "http://localhost:5173"
PLAIN_REPLY = "기억 없이 답"
MEMORY_REPLY = "기억으로 답"


class FakeLlm:
    _is_loaded = True

    def __init__(self):
        self.calls = 0

    def is_available(self):
        return True

    def chat(self, message, **kwargs):
        self.calls += 1
        return PLAIN_REPLY

    def chat_messages(self, messages, **kwargs):
        self.calls += 1
        return MEMORY_REPLY

    def chat_stream(self, message, **kwargs):
        self.calls += 1
        yield from ("기억 없이 ", "답")

    def chat_messages_stream(self, messages, **kwargs):
        self.calls += 1
        yield from ("기억으로 ", "답")


class FakeConversation:
    def __init__(self, error=None):
        self.error = error
        self.exchanges = []

    def prepare(self, user_message, llm_service, prompt_message=None):
        if self.error is not None:
            raise self.error
        return None, [
            {"role": "system", "content": "기억"},
            {"role": "user", "content": prompt_message},
        ]

    def after_exchange(self, user_message, miku_response, llm_service=None, emotion=None):
        self.exchanges.append((user_message, miku_response))

    def close(self, llm_service=None):
        pass


class FakeMemoryService:
    def __init__(self, conversation=None, error=None):
        self.conversation = conversation
        self.error = error

    def _open(self):
        if self.error is not None:
            raise self.error
        return self.conversation

    default_conversation = _open
    open_conversation = _open


def make_client(llm):
    app = FastAPI()
    app.state.llm_service = llm
    app.state.tts_service = None
    app.state.allowed_origins = [ORIGIN]
    app.include_router(chat.router)
    return TestClient(app)


def receive_until(ws, last_type):
    while True:
        msg = ws.receive_json()
        if msg["type"] == last_type:
            return msg
        if msg["type"] == "error":
            raise AssertionError(msg["message"])


class MemoryFallbackTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"IDLE_ENABLED": "false", "IDLE_ACTIVITY": "false"})
        env.start()
        self.addCleanup(env.stop)

    def use_memory(self, memory_service):
        patcher = mock.patch.object(
            chat, "_memory_service_for", mock.AsyncMock(return_value=memory_service)
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def rest_chat(self):
        with make_client(FakeLlm()) as client:
            return client.post("/api/chat", json={"message": "안녕", "use_vision": False})

    def ws_chat(self):
        with make_client(FakeLlm()) as client:
            with client.websocket_connect("/ws/chat", headers={"origin": ORIGIN}) as ws:
                ws.send_json({"type": "chat", "message": "안녕", "use_vision": False})
                reply = receive_until(ws, "stream_end")["message"]
                ws.send_json({"type": "ping"})
                receive_until(ws, "pong")
                return reply

    def test_rest_exposes_actionable_context_limit_error(self):
        llm = FakeLlm()
        message = "이번 발화가 모델의 컨텍스트 한도를 초과합니다. 발화를 줄여 주세요."
        with (
            mock.patch.object(chat, "_memory_service_for", mock.AsyncMock(return_value=None)),
            mock.patch.object(llm, "chat", side_effect=chat.ContextLimitError(message)),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(chat.chat_endpoint(chat.ChatRequest(message="안녕", use_vision=False), llm))
        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.detail, message)

    def test_rest_uses_memory_when_prepare_works(self):
        conversation = FakeConversation()
        self.use_memory(FakeMemoryService(conversation))
        res = self.rest_chat()
        self.assertEqual(res.json()["response"], MEMORY_REPLY)
        self.assertEqual(conversation.exchanges, [("안녕", MEMORY_REPLY)])

    def test_rest_answers_without_memory_when_prepare_fails(self):
        conversation = FakeConversation(error=RuntimeError("임베딩 서버 다운"))
        self.use_memory(FakeMemoryService(conversation))
        with self.assertLogs("routers.chat", level="ERROR"):
            res = self.rest_chat()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["response"], PLAIN_REPLY)
        self.assertEqual(conversation.exchanges, [("안녕", PLAIN_REPLY)])

    def test_rest_answers_without_memory_when_conversation_cannot_open(self):
        self.use_memory(FakeMemoryService(error=RuntimeError("DB 다운")))
        with self.assertLogs("routers.chat", level="ERROR"):
            res = self.rest_chat()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["response"], PLAIN_REPLY)

    def test_ws_answers_without_memory_when_prepare_fails(self):
        conversation = FakeConversation(error=RuntimeError("임베딩 서버 다운"))
        self.use_memory(FakeMemoryService(conversation))
        with self.assertLogs("routers.chat", level="ERROR"):
            reply = self.ws_chat()
        self.assertEqual(reply, PLAIN_REPLY)
        self.assertEqual(conversation.exchanges, [("안녕", PLAIN_REPLY)])

    def test_ws_answers_without_memory_when_conversation_cannot_open(self):
        self.use_memory(FakeMemoryService(error=RuntimeError("DB 다운")))
        with self.assertLogs("routers.chat", level="ERROR"):
            reply = self.ws_chat()
        self.assertEqual(reply, PLAIN_REPLY)


class RestOriginTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(chat, "_memory_service_for", mock.AsyncMock(return_value=None))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.llm = FakeLlm()

    def post(self, origin=None):
        headers = {} if origin is None else {"Origin": origin}
        with make_client(self.llm) as client:
            return client.post(
                "/api/chat", json={"message": "안녕", "use_vision": False}, headers=headers
            )

    def test_rejects_other_origins_before_running_inference(self):
        with mock.patch.object(self.llm, "is_available", side_effect=AssertionError("모델 접근")):
            for origin in (
                "http://evil.example", "http://localhost:9999", "https://testserver", "null"
            ):
                self.assertEqual(self.post(origin).status_code, 403, origin)
        self.assertEqual(self.llm.calls, 0)

    def test_rejects_simple_post_before_accessing_model(self):
        with make_client(self.llm) as client:
            with mock.patch.object(self.llm, "is_available", side_effect=AssertionError("모델 접근")):
                response = client.post(
                    "/api/chat",
                    content='{"message":"안녕","use_vision":false}',
                    headers={"Origin": "http://localhost:9999"},
                )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.llm.calls, 0)

    def test_allows_listed_same_and_missing_origin(self):
        for origin in (ORIGIN, "http://testserver", None):
            self.assertEqual(self.post(origin).status_code, 200, origin)
        self.assertEqual(self.llm.calls, 3)


if __name__ == "__main__":
    unittest.main()
