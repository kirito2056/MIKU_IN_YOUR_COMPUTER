from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evals import run_eval


def test_turn_queues_memory_with_real_llm_and_emotion():
    llm = SimpleNamespace(chat_messages=Mock(return_value="응"))
    conv = SimpleNamespace(
        prepare=Mock(return_value=({"숨은_감정": "기쁨"}, [])),
        after_exchange=Mock(),
    )
    svc = SimpleNamespace(is_small_talk=lambda message: False)

    turn = run_eval.run_turn(llm, svc, conv, "기억해줘")

    conv.after_exchange.assert_called_once_with("기억해줘", "응", llm, emotion="기쁨")
    assert turn["stored_facts"] is None


def test_analysis_duration_excludes_prepare_retrieval_wait(monkeypatch):
    ticks = iter([0, 10, 12, 30, 33])
    monkeypatch.setattr(run_eval.time, "perf_counter", lambda: next(ticks))
    llm = SimpleNamespace(chat_messages=Mock(return_value="응"))

    def prepare(message, analysis_llm):
        analysis_llm.chat_messages([])
        return {"숨은_감정": "기쁨"}, []

    conv = SimpleNamespace(prepare=prepare, after_exchange=Mock())
    svc = SimpleNamespace(is_small_talk=lambda message: False)

    turn = run_eval.run_turn(llm, svc, conv, "기억해줘")

    assert turn["analysis_s"] == 2
    assert turn["prepare_s"] == 30
    assert turn["reply_s"] == 3


def test_analysis_failure_duration_is_recorded(monkeypatch):
    ticks = iter([10, 12])
    monkeypatch.setattr(run_eval.time, "perf_counter", lambda: next(ticks))
    llm = SimpleNamespace(chat_messages=Mock(side_effect=RuntimeError("failed")))
    timed = run_eval.TimedAnalysisLLM(llm)

    with pytest.raises(RuntimeError, match="failed"):
        timed.chat_messages([])

    assert timed.elapsed == 2
