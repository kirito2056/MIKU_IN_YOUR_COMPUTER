import asyncio
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

from routers import chat, idle
from services.idle_service import IdlePolicy, IdleState, active_sessions


class FakeWebSocket:
    def __init__(self, llm):
        self.headers = {"origin": "http://localhost:5173"}
        self.app = SimpleNamespace(state=SimpleNamespace(
            allowed_origins=[self.headers["origin"]], llm_service=llm,
        ))
        self.incoming = asyncio.Queue()
        self.messages = []
        self.disconnected = False

    async def accept(self):
        return None

    async def receive(self):
        await self.incoming.get()
        self.disconnected = True
        return {"type": "websocket.disconnect", "code": 1000}

    async def send_json(self, message):
        if self.disconnected:
            raise RuntimeError("WebSocket disconnected")
        self.messages.append(message)


async def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("operation did not finish")
        await asyncio.sleep(0.005)


def run_scenario(scenario):
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(scenario)
    finally:
        loop.close()


def make_session(available=True):
    llm = SimpleNamespace(_is_loaded=True, is_available=lambda: available)
    return chat.WsSession(
        FakeWebSocket(llm), llm, IdleState(connected_at=datetime.now()),
        use_memory=False, with_tts=False,
    )


def test_disconnect_closes_conversation_opened_after_websocket_teardown():
    async def scenario():
        opening = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        conversation = mock.Mock()
        conversation.prepare_proactive.return_value = [{"role": "user", "content": "hello"}]
        conversation.close.side_effect = lambda llm: closed.set()

        def open_conversation():
            opening.set()
            if not release.wait(3):
                raise RuntimeError("conversation opening was not released")
            return conversation

        memory = SimpleNamespace(open_conversation=open_conversation)
        llm = SimpleNamespace(_is_loaded=True, is_available=lambda: True)
        websocket = FakeWebSocket(llm)
        policy = IdlePolicy(enabled=False, activity_enabled=False)
        with mock.patch.object(chat, "load_policy", return_value=policy), mock.patch.object(
            chat, "_memory_service_for", mock.AsyncMock(return_value=memory)
        ):
            connection = asyncio.create_task(chat.websocket_endpoint(websocket))
            request = None
            try:
                await wait_until(lambda: any(s.websocket is websocket for s in active_sessions()))
                connected = next(s for s in active_sessions() if s.websocket is websocket)
                request = asyncio.create_task(idle.idle_trigger("lunch"))
                await wait_until(opening.is_set)
                websocket.incoming.put_nowait("disconnect")
                await wait_until(connection.done)
                connection.result()
                assert connected.conversation is None
                release.set()
                await wait_until(closed.is_set)
                await wait_until(request.done)
                assert request.result()["fired"] == 0
                await wait_until(lambda: not connected.tasks)
                conversation.close.assert_called_once_with(llm)
                assert websocket.messages == []
            finally:
                release.set()
                if not connection.done():
                    connection.cancel()
                await asyncio.gather(connection, return_exceptions=True)
                if request is not None:
                    await wait_until(request.done)
                    request.result()

    run_scenario(scenario())


def test_trigger_does_not_count_unavailable_llm():
    async def scenario():
        session = make_session(available=False)
        with mock.patch.object(idle, "active_sessions", return_value=[session]):
            request = asyncio.create_task(idle.idle_trigger("lunch"))
            await wait_until(request.done)
            assert request.result() == {"trigger": "lunch", "fired": 0, "skipped_busy": 0}
        assert session.websocket.messages == []
        assert not session.tasks

    run_scenario(scenario())


def test_trigger_counts_session_that_becomes_busy_after_scheduling_as_skipped():
    async def scenario():
        session = make_session()
        with mock.patch.object(idle, "active_sessions", return_value=[session]):
            request = asyncio.create_task(idle.idle_trigger("lunch"))
            lock = asyncio.create_task(session.lock.acquire())
            result = await request
            await lock
        assert result == {"trigger": "lunch", "fired": 0, "skipped_busy": 1}
        assert session.websocket.messages == []
        session.lock.release()

    run_scenario(scenario())


def test_trigger_returns_actual_start_before_stream_finishes():
    async def scenario():
        session = make_session()
        streaming = asyncio.Event()
        release = asyncio.Event()

        async def stream(*args, **kwargs):
            streaming.set()
            await release.wait()
            return ""

        with mock.patch.object(idle, "active_sessions", return_value=[session]), mock.patch.object(
            chat, "_memory_service_for", mock.AsyncMock(return_value=None)
        ), mock.patch.object(chat, "_stream_llm_over_ws", side_effect=stream):
            request = asyncio.create_task(idle.idle_trigger("lunch"))
            try:
                await wait_until(request.done)
                assert request.result() == {"trigger": "lunch", "fired": 1, "skipped_busy": 0}
                assert streaming.is_set()
                assert len(session.tasks) == 1
                assert session.websocket.messages == [{"type": "proactive_start", "trigger": "lunch"}]
            finally:
                release.set()
                await wait_until(lambda: not session.tasks)
        assert session.websocket.messages[-1] == {"type": "proactive_end"}

    run_scenario(scenario())
