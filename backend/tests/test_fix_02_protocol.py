import asyncio
import json
import unittest
from threading import Event
from types import SimpleNamespace
from unittest import mock

from routers import chat
from services.idle_service import IdlePolicy


ORIGIN = "http://localhost:5173"


class QueueWebSocket:
    def __init__(self, llm=None):
        self.headers = {"origin": ORIGIN}
        self.app = SimpleNamespace(state=SimpleNamespace(
            allowed_origins=[ORIGIN],
            llm_service=llm,
            tts_service=None,
            reaction_service=None,
        ))
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.accepted = asyncio.Event()
        self.closed = False

    async def accept(self):
        self.accepted.set()

    async def close(self, code=1000):
        self.closed = True

    async def receive(self):
        return await self.incoming.get()

    async def send_json(self, message):
        await self.outgoing.put(message)

    def send(self, message):
        self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    def disconnect(self):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})

    async def until(self, message_type):
        messages = []

        async def collect():
            while True:
                message = await self.outgoing.get()
                messages.append(message)
                if message["type"] == message_type:
                    return messages

        return await asyncio.wait_for(collect(), 2)


class FakeLlm:
    _is_loaded = True

    def is_available(self):
        return True

    def chat_stream(self, message, **kwargs):
        yield message


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sessions = []
        patches = [
            mock.patch.object(chat, "load_policy", return_value=IdlePolicy(
                enabled=False, activity_enabled=False,
            )),
            mock.patch.object(chat, "register_session", side_effect=self.sessions.append),
            mock.patch.object(chat, "unregister_session"),
            mock.patch.object(chat, "_memory_service_for", mock.AsyncMock(return_value=None)),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    async def start(self, llm=None):
        websocket = QueueWebSocket(llm)
        task = asyncio.create_task(chat.websocket_endpoint(websocket))
        self.addAsyncCleanup(self.finish, websocket, task)
        await asyncio.wait_for(websocket.accepted.wait(), 2)
        return websocket, task

    async def finish(self, websocket, task):
        websocket.disconnect()
        try:
            await asyncio.wait_for(task, 2)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_chat_request_ids_cover_stream_and_audio_frames(self):
        async def audio(websocket, text, **kwargs):
            await websocket.send_json({"type": "expression", "audio": True})
            await websocket.send_json({"type": "audio_start", "format": "ogg"})
            await websocket.send_json({"type": "audio_chunk", "data": "b2dn"})
            await websocket.send_json({"type": "audio_end"})

        with mock.patch.object(chat, "_stream_tts_over_ws", side_effect=audio):
            websocket, _ = await self.start(FakeLlm())
            for request_id in ("first", "second", "third"):
                websocket.send({
                    "type": "chat", "message": request_id, "request_id": request_id,
                    "with_tts": True, "use_vision": False,
                })
            for request_id in ("first", "second", "third"):
                received = await websocket.until("audio_end")
                self.assertEqual([m["type"] for m in received], [
                    "stream_start", "stream_chunk", "stream_end", "expression",
                    "audio_start", "audio_chunk", "audio_end",
                ])
                self.assertTrue(all(m.get("request_id") == request_id for m in received))

    async def test_tts_works_without_loaded_llm_and_echoes_request_id(self):
        async def audio(websocket, text, **kwargs):
            self.assertEqual(text, "하루 두 번(아침과 저녁) 복용해")
            self.assertFalse(kwargs["strip_stage_directions"])
            await websocket.send_json({"type": "audio_end"})

        with mock.patch.object(chat, "_stream_tts_over_ws", side_effect=audio):
            websocket, _ = await self.start()
            websocket.send({
                "type": "tts", "text": "하루 두 번(아침과 저녁) 복용해", "request_id": "voice",
            })
            self.assertEqual(await websocket.until("audio_end"), [{
                "type": "audio_end", "request_id": "voice",
            }])
            websocket.send({"type": "chat", "message": "안녕", "request_id": "chat"})
            received = await websocket.until("error")
            self.assertEqual(received[-1]["request_id"], "chat")
            self.assertFalse(websocket.closed)
            websocket.send({"type": "ping"})
            self.assertEqual(await websocket.until("pong"), [{"type": "pong"}])

    async def test_tts_text_over_limit_is_rejected_before_synthesis(self):
        async def audio(websocket, text, **kwargs):
            await websocket.send_json({"type": "audio_end"})

        with mock.patch.object(chat, "_stream_tts_over_ws", side_effect=audio) as synthesize:
            websocket, _ = await self.start()
            websocket.send({"type": "tts", "text": "가" * 2001, "request_id": "long"})
            error = (await websocket.until("error"))[-1]
            self.assertEqual(error["request_id"], "long")
            self.assertIn("잘못된 요청 파라미터", error["message"])
            websocket.send({"type": "tts", "text": "가" * 2000, "request_id": "limit"})
            self.assertEqual(await websocket.until("audio_end"), [{"type": "audio_end", "request_id": "limit"}])
        synthesize.assert_awaited_once()
        self.assertEqual(synthesize.await_args.args[1], "가" * 2000)

    async def test_legacy_chat_frames_keep_existing_shape(self):
        websocket, _ = await self.start(FakeLlm())
        websocket.send({"type": "chat", "message": "안녕", "use_vision": False})
        received = await websocket.until("stream_end")
        self.assertTrue(all("request_id" not in message for message in received))
        self.assertEqual(received[-1], {"type": "stream_end", "message": "안녕"})

    async def test_unloaded_model_keeps_connection_available_for_retry(self):
        llm = SimpleNamespace(_is_loaded=False, is_available=lambda: False)
        websocket, _ = await self.start(llm)
        websocket.send({"type": "chat", "message": "안녕"})
        self.assertEqual((await websocket.until("error"))[-1]["type"], "error")
        websocket.send({"type": "ping"})
        self.assertEqual(await websocket.until("pong"), [{"type": "pong"}])
        self.assertFalse(websocket.closed)

    async def test_invalid_frames_report_error_and_keep_connection(self):
        websocket, _ = await self.start(FakeLlm())
        websocket.incoming.put_nowait({"type": "websocket.receive", "bytes": b"hello"})
        self.assertEqual((await websocket.until("error"))[-1]["type"], "error")
        websocket.send({"type": "unknown", "request_id": "bad-type"})
        self.assertEqual((await websocket.until("error"))[-1]["request_id"], "bad-type")
        websocket.send({"type": "ping"})
        self.assertEqual(await websocket.until("pong"), [{"type": "pong"}])
        self.assertFalse(websocket.closed)

    async def test_full_queue_rejects_only_the_excess_request(self):
        websocket = QueueWebSocket()
        session = SimpleNamespace(websocket=websocket)
        requests = asyncio.Queue(maxsize=1)
        for request_id in ("first", "extra"):
            websocket.send({"type": "chat", "request_id": request_id})
        websocket.send({"type": "ping"})
        websocket.disconnect()
        await asyncio.wait_for(chat._receive_requests(session, requests), 2)
        self.assertEqual(requests.get_nowait()["request_id"], "first")
        error, pong = await websocket.until("pong")
        self.assertEqual((error["type"], error["request_id"]), ("error", "extra"))
        self.assertEqual(pong, {"type": "pong"})

    async def test_disconnect_cancels_chat_and_releases_session_lock(self):
        entered, release, closed = Event(), Event(), Event()

        class WaitingLlm(FakeLlm):
            def chat_stream(self, message, **kwargs):
                try:
                    entered.set()
                    release.wait(5)
                    yield "늦은 답변"
                finally:
                    closed.set()

        websocket, task = await self.start(WaitingLlm())
        try:
            websocket.send({"type": "chat", "message": "안녕", "use_vision": False})
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            self.assertTrue(self.sessions[0].busy)
            self.assertEqual(await websocket.until("stream_start"), [{"type": "stream_start"}])
            websocket.send({"type": "ping"})
            self.assertEqual(await websocket.until("pong"), [{"type": "pong"}])
            websocket.disconnect()
            await asyncio.wait_for(task, 2)
            self.assertFalse(self.sessions[0].busy)
        finally:
            release.set()
        self.assertTrue(await asyncio.to_thread(closed.wait, 2))
        self.assertTrue(websocket.outgoing.empty())

    async def test_settings_apply_while_chat_is_waiting(self):
        entered = asyncio.Event()

        async def wait_for_response(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        with mock.patch.object(chat, "_stream_llm_over_ws", side_effect=wait_for_response):
            websocket, _ = await self.start(FakeLlm())
            websocket.send({
                "type": "chat", "message": "안녕", "with_tts": True, "use_vision": False,
            })
            await asyncio.wait_for(entered.wait(), 2)
            websocket.send({"type": "settings", "with_tts": False})
            websocket.send({"type": "ping"})
            self.assertEqual(await websocket.until("pong"), [{"type": "pong"}])
            session = self.sessions[0]
            self.assertFalse(session.tts_setting)

    async def test_disconnect_cancels_memory_and_tts_waits(self):
        for stage in ("_session_conversation", "_stream_tts_over_ws"):
            with self.subTest(stage=stage):
                entered = asyncio.Event()
                cancelled = asyncio.Event()

                async def wait_for_stage(*args, **kwargs):
                    entered.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        cancelled.set()

                with mock.patch.object(chat, stage, side_effect=wait_for_stage):
                    websocket, task = await self.start(FakeLlm())
                    websocket.send({
                        "type": "chat", "message": "안녕", "with_tts": True,
                        "use_vision": False,
                    })
                    await asyncio.wait_for(entered.wait(), 2)
                    session = self.sessions[-1]
                    self.assertTrue(session.busy)
                    websocket.disconnect()
                    await asyncio.wait_for(task, 2)
                    self.assertTrue(cancelled.is_set())
                    self.assertFalse(session.busy)
