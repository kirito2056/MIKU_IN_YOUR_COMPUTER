import asyncio
import gc
from threading import Event
from types import SimpleNamespace
import unittest
from unittest import mock

from routers import chat
from services.tts_service import VoiceRef


class AudioWebSocket:
    def __init__(self, service):
        self.messages = []
        self.chunk_received = asyncio.Event()
        self.app = SimpleNamespace(state=SimpleNamespace(tts_service=service))

    async def send_json(self, data):
        self.messages.append(data)
        if data['type'] == 'audio_chunk':
            self.chunk_received.set()


class AudioFixTest(unittest.IsolatedAsyncioTestCase):
    async def test_stream_sends_first_chunk_before_synthesis_completes(self):
        release = Event()

        class Tts:
            def is_configured(self):
                return True

            def synthesize_stream(self, text, ref):
                yield b'first'
                release.wait(2)
                yield b'last'

        ws = AudioWebSocket(Tts())
        task = asyncio.create_task(chat._stream_tts_over_ws(ws, 'hello'))
        try:
            await asyncio.wait_for(ws.chunk_received.wait(), 1)
            self.assertFalse(task.done())
            self.assertEqual([m['type'] for m in ws.messages], ['audio_start', 'audio_chunk'])
        finally:
            release.set()
            await task
        self.assertEqual(ws.messages[-1]['type'], 'audio_end')

    async def test_cancel_during_synthesis_stops_audio_delivery(self):
        entered, release, closed = Event(), Event(), Event()

        class Tts:
            def is_configured(self):
                return True

            def synthesize_stream(self, text, ref):
                try:
                    entered.set()
                    release.wait(5)
                    yield b'late'
                finally:
                    closed.set()

        ws = AudioWebSocket(Tts())
        task = asyncio.create_task(chat._stream_tts_over_ws(ws, 'hello'))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        finally:
            release.set()
            task = None
        for _ in range(20):
            gc.collect()
            if await asyncio.to_thread(closed.wait, 0.1):
                break
        self.assertTrue(closed.is_set())
        self.assertFalse(ws.messages)

    async def test_selected_voice_works_without_default_voice(self):
        service = mock.Mock()
        service.is_configured.return_value = False
        service.synthesize_stream.return_value = iter([b'ogg'])
        ws = AudioWebSocket(service)
        ref = VoiceRef('excited.wav', 'hello', 'en')
        reaction = mock.Mock()
        reaction.message.return_value = {"type": "expression"}
        ws.app.state.reaction_service = mock.Mock()
        ws.app.state.reaction_service.react.return_value = reaction
        ws.app.state.reaction_service.ref_for.return_value = ref
        await chat._stream_tts_over_ws(ws, 'hello')
        ws.app.state.reaction_service.ref_for.assert_called_once_with(reaction)
        service.synthesize_stream.assert_called_once_with('hello', ref)
        service.is_configured.assert_not_called()
        self.assertEqual(ws.messages[-1]['type'], 'audio_end')

    async def test_standalone_text_preserves_parenthetical_content(self):
        service = mock.Mock()
        service.is_configured.return_value = True
        service.synthesize_stream.return_value = iter([b'ogg'])
        ws = AudioWebSocket(service)
        text = '하루 두 번(아침과 저녁) 복용해'
        await chat._stream_tts_over_ws(ws, text, strip_stage_directions=False)
        service.synthesize_stream.assert_called_once_with(text, None)
        self.assertEqual(chat._spoken_text(text), text)
        self.assertEqual(chat._spoken_text('두 번 (아침과 저녁) 복용해'), '두 번 (아침과 저녁) 복용해')
        self.assertEqual(chat._spoken_text('(박수) 좋아!'), '좋아!')
