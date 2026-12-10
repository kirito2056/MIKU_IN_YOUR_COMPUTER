from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from unittest.mock import Mock

import pytest

from services.memory_service import Conversation, MemoryService


def test_analysis_fact_lookup_failure_falls_back():
    service = MemoryService.__new__(MemoryService)
    service.retrieve_facts = Mock(side_effect=RuntimeError("db unavailable"))
    assert service.analyze_dialogue("dialogue", "message", Mock()) is None


@pytest.mark.parametrize("limit", [0, 1, 6])
def test_prepare_shares_fact_lookup(limit):
    service = MemoryService.__new__(MemoryService)
    service.fact_top_k = limit
    service.query_vector = Mock(return_value="[0]")
    all_facts = [
        {"content": f"사실 {i}", "heard_day": date.today()}
        for i in range(max(limit, 3))
    ]
    service.retrieve_facts = Mock(return_value=all_facts)
    service.retrieve_episodes = Mock(return_value=[])
    llm = Mock()
    llm.chat_messages.return_value = "감정: 기쁨\n반응: 공감"
    conv = Conversation.__new__(Conversation)
    conv.service = service
    conv._l1 = []
    conv.session_id = "session"
    with ThreadPoolExecutor(max_workers=2) as pool:
        service._pool = pool
        insight, messages = conv.prepare("내 프로젝트가 끝났어", llm)
    service.retrieve_facts.assert_called_once_with(
        "내 프로젝트가 끝났어", top_k=max(3, limit), qvec="[0]"
    )
    assert insight == {"숨은_감정": "기쁨", "반응": "공감"}
    analysis_prompt = llm.chat_messages.call_args.args[0][0]["content"]
    assert "사실 2" in analysis_prompt
    assert ("사실 0" in messages[0]["content"]) == (limit > 0)
    assert ("사실 3" in messages[0]["content"]) == (limit > 3)


def test_zero_fact_limit_returns_empty_without_lookup():
    service = MemoryService.__new__(MemoryService)
    service.fact_top_k = 6
    service.query_vector = Mock()
    service._db = Mock()
    assert service.retrieve_facts("query", top_k=0) == []
    service.query_vector.assert_not_called()
    service._db.assert_not_called()


def test_raw_recall_continues_after_question_batch():
    service = MemoryService.__new__(MemoryService)
    service.user_id = "user"
    service.episode_top_k = 3
    service.min_turn_similarity = .4
    service.min_summary_similarity = .3
    at = datetime.now(timezone.utc)
    cur = Mock()
    cur.fetchall.side_effect = [
        [],
        [(f"질문 {i}?", at, .9) for i in range(15)],
        [("지난주 프로젝트를 마쳤어", at, .8)],
    ]
    service._db = lambda work: work(cur)
    episodes = service.retrieve_episodes("query", "session", "[0]")
    assert len(episodes) == 1
    assert "프로젝트를 마쳤어" in episodes[0]["text"]
    raw_calls = [c for c in cur.execute.call_args_list if "DECLARE memory_raw_recall" in c.args[0]]
    assert len(raw_calls) == 1
    fetch_calls = [c for c in cur.execute.call_args_list if "FETCH FORWARD" in c.args[0]]
    assert [c.args[1] for c in fetch_calls] == [(15,), (15,)]
    assert any("strict_order" in c.args[0] for c in cur.execute.call_args_list)
