import threading
import unittest
from concurrent.futures import Future
from unittest import mock

from services.memory_service import Conversation, MemoryService


def bare_service():
    service = MemoryService.__new__(MemoryService)
    service.user_id = "user-1"
    service._db_lock = threading.Lock()
    service._conv_lock = threading.Lock()
    service._conversations = set()
    service._close_future = None
    service._closing = False
    service._shutdown = False
    service._conn = mock.Mock()
    service._pool = mock.Mock()
    return service


class StoreTurnsTest(unittest.TestCase):
    def stored_params(self, embedder):
        service = bare_service()
        service._embedder = embedder
        cursor = mock.Mock()
        service._insert_turns = lambda conv, work: work(cursor)
        with mock.patch("builtins.print"):
            service.store_turns(mock.Mock(session_id="session-1"), "안녕", "응", None)
        return cursor.execute.call_args.args[1]

    def test_stores_embedding_when_available(self):
        embedder = mock.Mock()
        embedder.embed_document.return_value = [0.5, 0.25]
        params = self.stored_params(embedder)
        self.assertEqual(params[3], "[0.5000000,0.2500000]")

    def test_stores_turns_without_embedding_when_embedding_fails(self):
        embedder = mock.Mock()
        embedder.embed_document.side_effect = RuntimeError("임베딩 서버 다운")
        params = self.stored_params(embedder)
        self.assertEqual((params[2], params[3], params[8]), ("안녕", None, "응"))


class CloseTest(unittest.TestCase):
    def closing_service(self):
        service = bare_service()
        conversation = mock.Mock(session_id="session-1")
        conversation._begin_close.return_value = Future()
        service._conversations.add(conversation)
        return service, conversation

    def test_closes_db_after_every_conversation_closed(self):
        service, conversation = self.closing_service()
        conversation._begin_close.return_value.set_result(True)
        self.assertTrue(service.close(timeout=5))
        service._conn.close.assert_called_once()
        self.assertTrue(service._shutdown)

    def test_waits_for_timed_out_conversation_before_closing_db(self):
        service, conversation = self.closing_service()
        with mock.patch("builtins.print"):
            self.assertFalse(service.close(timeout=0))
        self.assertFalse(service._close_future.done())
        service._conn.close.assert_not_called()
        self.assertFalse(service._shutdown)
        conversation._begin_close.return_value.set_result(True)
        self.assertTrue(service._close_future.result(timeout=5))
        conversation._begin_close.assert_called_once_with(None)
        service._conn.close.assert_called_once()
        self.assertTrue(service._shutdown)
        service._pool.shutdown.assert_called_once_with(wait=True)

    def test_shutdown_drains_queued_turns_and_summary_after_disconnect_timeout(self):
        service = bare_service()
        service._start_session = mock.Mock(return_value="session-1")
        service._end_session = mock.Mock()
        service.store_turns = mock.Mock()
        service.summarize_and_store = mock.Mock()
        extracting = threading.Event()
        release = threading.Event()
        disconnecting = threading.Event()

        def extract(*args):
            extracting.set()
            release.wait(5)

        service.extract_and_store_facts = extract
        conversation = Conversation(service, 10)
        service._conversations.add(conversation)
        llm_service = object()
        conversation.after_exchange("첫 발화", "첫 답변", llm_service)
        conversation.after_exchange("다음 발화", "다음 답변", llm_service)
        self.assertTrue(extracting.wait(1))

        begin_close = conversation._begin_close

        def disconnect(*args):
            closing = begin_close(*args)
            disconnecting.set()
            return closing

        conversation._begin_close = disconnect
        disconnect_thread = threading.Thread(target=conversation.close, args=(llm_service,))
        disconnect_thread.start()
        self.assertTrue(disconnecting.wait(1))
        try:
            self.assertFalse(service.close(llm_service, 0))
            self.assertFalse(service._close_future.done())
            service._conn.close.assert_not_called()
        finally:
            release.set()
            disconnect_thread.join(2)
        self.assertTrue(service._close_future.result(timeout=2))
        self.assertEqual(service.store_turns.call_count, 2)
        service.summarize_and_store.assert_called_once()
        service._conn.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
