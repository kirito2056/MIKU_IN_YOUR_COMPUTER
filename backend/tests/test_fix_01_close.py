import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

from services import memory_service
from services.memory_service import MemoryService


def make_service():
    service = MemoryService.__new__(MemoryService)
    service._conv_lock = threading.Lock()
    service._db_lock = threading.Lock()
    service._closing = False
    service._shutdown = False
    service._close_future = None
    service._conversations = set()
    service._conn = Mock()
    service._pool = ThreadPoolExecutor(max_workers=1)
    service._start_session = Mock(return_value="session")
    service._end_session = Mock()
    service.l1_max_turns = 10
    return service


def test_first_and_subsequent_close_share_queued_finalization():
    service = make_service()
    conv = service.open_conversation()
    release = threading.Event()
    service.store_turns = Mock(side_effect=lambda *args: release.wait(5))
    conv.after_exchange("대화", "응답")
    try:
        assert not conv.close(timeout=0.01)
        assert not conv.close(timeout=0)
        assert conv in service._conversations
        service._end_session.assert_not_called()
    finally:
        release.set()
        assert conv.close(timeout=5)
        assert service.close()
    assert conv not in service._conversations
    service._end_session.assert_called_once_with("session")


def test_failed_session_end_retries_without_repeating_summary():
    service = make_service()
    service._end_session.side_effect = [RuntimeError("unavailable"), None]
    service.store_turns = Mock()
    service.summarize_and_store = Mock()
    conv = service.open_conversation()
    conv.after_exchange("사과 좋아해", "그렇구나")
    conv.after_exchange("배도 좋아해", "응")
    assert not conv.close(llm_service=object())
    assert conv in service._conversations
    assert conv.close(llm_service=object())
    assert conv.close()
    assert service.close()
    assert conv not in service._conversations
    assert service._end_session.call_count == 2
    service.summarize_and_store.assert_called_once()


def test_service_timeout_preserves_resources_for_unfinished_conversations():
    service = make_service()
    first = service.open_conversation()
    second = service.open_conversation()
    release = threading.Event()
    service.extract_and_store_facts = Mock(side_effect=lambda *args: release.wait(5))
    service.store_turns = Mock()
    first.after_exchange("오늘 운동했어", "수고했어", object())
    second.after_exchange("내일 시험이야", "응원해", object())
    try:
        assert not service.close(timeout=0.01)
        assert not service._shutdown
        service._conn.close.assert_not_called()
    finally:
        release.set()
        assert service.close(timeout=5)
    assert service._shutdown
    assert service._end_session.call_count == 2
    service._conn.close.assert_called_once()


def test_service_keeps_failed_session_available_for_next_close():
    service = make_service()
    conv = service.open_conversation()
    service._end_session.side_effect = [RuntimeError("unavailable"), None]
    assert not service.close()
    assert conv in service._conversations
    service._conn.close.assert_not_called()
    assert service.close()
    assert not service._conversations
    assert service._shutdown


def test_app_shutdown_releases_embedding_after_last_write(monkeypatch):
    service = make_service()
    release = threading.Event()
    service.store_turns = Mock(side_effect=lambda *args: release.wait(5))
    service.open_conversation().after_exchange("대화", "응답")
    unload = Mock()
    monkeypatch.setattr(memory_service, "_memory_service", service)
    monkeypatch.setattr(memory_service, "_memory_closed", False)
    monkeypatch.setattr(memory_service, "CLOSE_WAIT_TIMEOUT_S", 0.01)
    monkeypatch.setattr(memory_service, "unload_embedding_service", unload)
    try:
        memory_service.close_memory_service()
        assert memory_service._memory_service is service
        unload.assert_not_called()
    finally:
        monkeypatch.setattr(memory_service, "CLOSE_WAIT_TIMEOUT_S", 5)
        release.set()
        memory_service.close_memory_service()
    assert memory_service._memory_service is None
    assert service._shutdown
    assert unload.called


def test_process_can_exit_after_timed_out_fact_extraction():
    script = dedent("""
        import runpy
        import sys
        from threading import Event

        service = runpy.run_path(sys.argv[1])["make_service"]()
        started = Event()
        blocked = Event()

        def extract(*args):
            started.set()
            blocked.wait()

        service.extract_and_store_facts = extract
        service.store_turns = lambda *args: None
        conv = service.open_conversation()
        conv.after_exchange("대화", "응답", object())
        assert started.wait(3)
        assert not service.close(timeout=0.01)
    """)
    subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve())],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=5,
    )
