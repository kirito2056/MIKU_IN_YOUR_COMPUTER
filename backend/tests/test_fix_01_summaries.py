import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from services import memory_service
from services.memory_service import Conversation, MemoryService


def make_conversation():
    service = SimpleNamespace(
        _start_session=lambda: "session",
        _end_session=Mock(),
        _conv_lock=threading.Lock(),
        _conversations=set(),
        store_turns=Mock(),
        store_miku_turn=Mock(),
        extract_and_store_facts=Mock(side_effect=RuntimeError("extraction failed")),
        summarize_and_store=Mock(),
    )
    return Conversation(service, 10)


def test_proactive_messages_do_not_trigger_early_summary():
    conv = make_conversation()
    try:
        for _ in range(9):
            assert conv.record_exchange("대화", "응답") is None
        conv.after_proactive("선제 발화", "idle")
        conv.after_proactive("또 선제 발화", "idle")
        pending = conv.record_exchange("열 번째", "응답")
        assert sum(m["role"] == "user" for m in pending["messages"]) == 10
        assert len(pending["messages"]) == 22
        assert all("created_at" not in m for m in conv.l1)
    finally:
        conv.close()


def test_extraction_failure_still_summarizes_chunk(monkeypatch):
    conv = make_conversation()
    monkeypatch.setattr(memory_service, "SUMMARY_EVERY_TURNS", 1)
    llm = object()
    conv.after_exchange("대화", "응답", llm)
    conv.close()
    conv.service.extract_and_store_facts.assert_called_once()
    conv.service.summarize_and_store.assert_called_once()
    session, chunk, start, used_llm = conv.service.summarize_and_store.call_args.args
    assert session == "session" and used_llm is llm
    assert [m["content"] for m in chunk] == ["대화", "응답"]
    assert start == chunk[0]["created_at"]


def test_delayed_store_uses_received_time_and_summary_bounds():
    service = MemoryService.__new__(MemoryService)
    service.user_id = "user"
    service._start_session = lambda: "session"
    service._end_session = Mock()
    service._conv_lock = threading.Lock()
    service._conversations = set()
    service.known_predicates = Mock(return_value=[])
    service._embedder = SimpleNamespace(
        embed_document=lambda text: [0.1],
        embed_documents=lambda texts: [[0.1] for _ in texts],
    )
    statements = []
    cursor = SimpleNamespace(execute=lambda sql, args: statements.append((sql, args)), fetchone=lambda: (1,))
    service._db = lambda work: work(cursor)
    start = datetime(2026, 12, 8, 23, 50, tzinfo=timezone.utc)
    end = datetime(2026, 12, 8, 23, 55, tzinfo=timezone.utc)
    llm = Mock()
    llm.chat_messages.side_effect = [
        '[{"subject":"마스터","predicate":"여행 계획","object":"내일 여행","mode":"replace"}]',
        "마스터는 여행을 계획했다.",
    ]
    conv = Conversation(service, 10)
    release = threading.Event()

    def insert_turns(conv, work):
        assert release.wait(5)
        work(cursor)

    service._insert_turns = insert_turns
    try:
        with patch.object(memory_service, "datetime") as clock:
            clock.now.side_effect = [start, start, end, end]
            conv.after_exchange("내일 여행 갈 거야", "기대된다", llm)
            conv.after_exchange("옷도 샀어", "잘했어")
            conv.after_proactive("준비 잘 돼?", "idle")
            conv.after_proactive("짐 챙겼어?", "idle")
    finally:
        release.set()
        assert conv.close(llm, timeout=5)
    turns = [args for sql, args in statements if "INSERT INTO conversation_turns" in sql]
    assert [args[-1] for args in turns] == [start, start, end, end]
    assert turns[0][5] == start
    facts = [args for sql, args in statements if "INSERT INTO knowledge_facts" in sql]
    assert facts[0][-1] == start
    summaries = [args for sql, args in statements if "INSERT INTO conversation_summaries" in sql]
    assert [args[-3:] for args in summaries] == [(start, end, 2)]
