import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from routers import chat
from services.idle_service import IdleState


class ChatValidationTest(unittest.IsolatedAsyncioTestCase):
    def make_session(self, llm=None):
        websocket = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()), send_json=AsyncMock())
        session = chat.WsSession(websocket, llm, IdleState(connected_at=datetime.now()))
        session.idle.unanswered = 1
        return session

    async def test_invalid_messages_preserve_unanswered_state(self):
        llm = Mock()
        for message in (' ', '\n\t', 'a' * 2001):
            session = self.make_session(llm)
            await chat._handle_chat(session, {'message': message})
            self.assertEqual(session.idle.unanswered, 1)
            self.assertEqual(session.websocket.send_json.call_args.args[0]['type'], 'error')
        llm.is_available.assert_not_called()

    async def test_missing_llm_is_reported_for_chat(self):
        session = self.make_session()
        await chat._handle_chat(session, {'message': 'hello'})
        self.assertEqual(session.websocket.send_json.call_args.args[0]['type'], 'error')
        self.assertEqual(session.idle.unanswered, 1)

    async def test_empty_stream_reports_failure_without_success(self):
        session = self.make_session()
        llm = SimpleNamespace(chat_stream=lambda *args, **kwargs: iter([' ', '\n']))
        with self.assertRaisesRegex(RuntimeError, '비어'):
            await chat._stream_llm_over_ws(session.websocket, llm, 'hello')
        types = [call.args[0]['type'] for call in session.websocket.send_json.call_args_list]
        self.assertEqual(types, ['stream_start'])

    async def test_empty_nonstream_response_is_not_saved(self):
        for stream in (False, True):
            llm = Mock()
            llm.is_available.return_value = True
            llm.chat_messages.return_value = '  '
            llm.chat_messages_stream.return_value = iter([])
            session = self.make_session(llm)
            memory = Mock()
            memory.prepare.return_value = (None, [{'role': 'user', 'content': 'hello'}])
            with patch.object(chat, '_session_conversation', AsyncMock(return_value=memory)):
                await chat._handle_chat(session, {'message': 'hello', 'use_vision': False, 'stream': stream})
            memory.after_exchange.assert_not_called()
            messages = [call.args[0] for call in session.websocket.send_json.call_args_list]
            self.assertEqual(messages[-1]['type'], 'error')
            self.assertFalse(any(message['type'] in ('response', 'stream_end') for message in messages))
