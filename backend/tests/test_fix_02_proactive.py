import asyncio
from datetime import datetime
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from routers import chat
from services.idle_service import IdlePolicy, IdleState, TRIGGERS


class ProactiveFixTests(unittest.IsolatedAsyncioTestCase):
    def make_session(self):
        return chat.WsSession(
            SimpleNamespace(send_json=AsyncMock()),
            Mock(is_available=Mock(return_value=True)),
            IdleState(connected_at=datetime.now()),
            with_tts=False,
        )

    async def test_cancelled_open_closes_eventual_conversation(self):
        started = Event()
        release = Event()
        closed = Event()
        memory = Mock(close=Mock(side_effect=lambda *_: closed.set()))

        def open_conversation():
            started.set()
            release.wait(2)
            return memory

        service = Mock(open_conversation=open_conversation)
        session = self.make_session()
        with patch.object(chat, '_memory_service_for', AsyncMock(return_value=service)):
            task = asyncio.create_task(chat._session_conversation(session))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.set()
            self.assertTrue(await asyncio.to_thread(closed.wait, 1))
        self.assertIsNone(session.conversation)
        memory.close.assert_called_once_with(session.llm_service)

    async def test_failed_retrieval_preserves_conversation_and_respects_mute(self):
        session = self.make_session()
        session.with_tts = True
        session.tts_setting = False
        memory = Mock(prepare_proactive=Mock(side_effect=RuntimeError('embedding')))
        with (
            patch.object(chat, '_session_conversation', AsyncMock(return_value=memory)),
            patch.object(chat, '_stream_llm_over_ws', AsyncMock(return_value='안녕')) as stream,
            patch.object(chat, '_react_without_tts', AsyncMock()) as react,
            patch.object(chat, '_stream_tts_over_ws', AsyncMock()) as tts,
        ):
            self.assertTrue(await chat.speak_proactively(session, TRIGGERS[1], IdlePolicy()))
        self.assertEqual(stream.await_args.kwargs['messages'][-1]['role'], 'user')
        memory.after_proactive.assert_called_once_with('안녕', TRIGGERS[1].id, session.llm_service)
        react.assert_awaited_once()
        tts.assert_not_awaited()

    async def test_failed_and_empty_stream_do_not_record_proactive(self):
        for result in ('', '   ', RuntimeError('generation')):
            session = self.make_session()
            memory = Mock()
            stream = AsyncMock(side_effect=result) if isinstance(result, Exception) else AsyncMock(return_value=result)
            with (
                patch.object(chat, '_proactive_messages', AsyncMock(return_value=(memory, [{'content': 'cue'}]))),
                patch.object(chat, '_stream_llm_over_ws', stream),
            ):
                if isinstance(result, Exception):
                    with self.assertRaises(RuntimeError):
                        await chat.speak_proactively(session, TRIGGERS[1], IdlePolicy())
                else:
                    self.assertFalse(await chat.speak_proactively(session, TRIGGERS[1], IdlePolicy()))
            self.assertEqual(session.idle.unanswered, 0)
            self.assertEqual(len(session.idle.history), 0)
            memory.after_proactive.assert_not_called()

    async def test_successful_proactive_records_memory(self):
        session = self.make_session()
        memory = Mock()
        with (
            patch.object(chat, '_proactive_messages', AsyncMock(return_value=(memory, [{'content': 'cue'}]))),
            patch.object(chat, '_stream_llm_over_ws', AsyncMock(return_value='hello')),
            patch.object(chat, '_react_without_tts', AsyncMock()),
        ):
            self.assertTrue(await chat.speak_proactively(session, TRIGGERS[1], IdlePolicy()))
        self.assertEqual(session.idle.unanswered, 1)
        memory.after_proactive.assert_called_once_with('hello', TRIGGERS[1].id, session.llm_service)
