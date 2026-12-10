from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

from evals import run_eval


def food_facts():
    return [
        {"predicate": "제일 좋아하는 음식", "object": "라멘", "active": False},
        {"predicate": "제일 좋아하는 음식", "object": "초밥", "active": True},
        {"predicate": "좋아하는 음식", "object": "떡볶이", "active": True},
    ]


def test_food_facts_require_preference_and_replacement_history():
    facts = food_facts()
    assert run_eval.food_facts_ok(facts)
    assert not run_eval.food_facts_ok(facts[1:])
    facts[1]["predicate"] = "싫어하는 음식"
    assert not run_eval.food_facts_ok(facts)
    facts = food_facts()
    facts[0]["active"] = True
    assert not run_eval.food_facts_ok(facts)
    facts = food_facts()
    facts[2]["subject"] = "여동생"
    assert not run_eval.food_facts_ok(facts)
    facts = food_facts()
    facts[1]["predicate"] = "선호 음식"
    assert not run_eval.food_facts_ok(facts)


@pytest.mark.parametrize("scenario", list(run_eval.SCENARIOS.values()))
def test_service_closed_when_conversation_fails(monkeypatch, scenario):
    service = MagicMock()
    monkeypatch.setattr(run_eval, "MemoryService", lambda **kwargs: service)
    monkeypatch.setattr(run_eval, "converse", MagicMock(side_effect=RuntimeError("generation failed")))
    llm = object()
    with pytest.raises(RuntimeError, match="generation failed"):
        scenario(llm, "eval-test")
    service.close.assert_called_once_with(llm)


@pytest.mark.parametrize("scenario", [run_eval.eval_memory, run_eval.eval_episode])
def test_recall_service_closed_when_grading_fails(monkeypatch, scenario):
    teacher, recall = MagicMock(), MagicMock()
    services = iter([teacher, recall])
    recall._db_lock = nullcontext()
    recall._conn.cursor.return_value.__enter__.return_value.fetchall.return_value = [("summary",)]
    monkeypatch.setattr(run_eval, "MemoryService", lambda **kwargs: next(services))
    monkeypatch.setattr(run_eval, "active_facts", lambda svc: food_facts())
    monkeypatch.setattr(run_eval, "converse", lambda *args, **kwargs: [{"miku": "reply"}])
    monkeypatch.setattr(run_eval, "check_reply", MagicMock(side_effect=RuntimeError("judge failed")))
    llm = object()
    with pytest.raises(RuntimeError, match="judge failed"):
        scenario(llm, "eval-test")
    teacher.close.assert_called_once_with(llm)
    recall.close.assert_called_once_with(llm)


@pytest.mark.parametrize("summaries, expected", [([], False), (["", "  "], False), (["발표 요약"], True)])
def test_episode_requires_saved_summary(monkeypatch, summaries, expected):
    teacher, recall = MagicMock(), MagicMock()
    services = iter([teacher, recall])
    recall._db_lock = nullcontext()
    recall._conn.cursor.return_value.__enter__.return_value.fetchall.return_value = [(s,) for s in summaries]
    monkeypatch.setattr(run_eval, "MemoryService", lambda **kwargs: next(services))
    monkeypatch.setattr(run_eval, "converse", lambda *args, **kwargs: [{"miku": "reply"}])
    monkeypatch.setattr(run_eval, "check_reply", lambda *args: {"passed": True})
    assert run_eval.eval_episode(object(), "eval-test")["passed"] is expected


def test_cleanup_closes_service_on_delete_failure(monkeypatch):
    service = MagicMock()
    service._conn.cursor.return_value.__enter__.return_value.execute.side_effect = RuntimeError("db failed")
    monkeypatch.setattr(run_eval, "MemoryService", lambda **kwargs: service)
    with pytest.raises(RuntimeError, match="db failed"):
        run_eval.cleanup("eval-test")
    service.close.assert_called_once_with()
