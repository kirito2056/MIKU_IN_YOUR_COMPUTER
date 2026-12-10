from unittest.mock import Mock

import pytest

from evals import run_eval


@pytest.mark.parametrize("reply", ["모카는 아니야", "모카가 아니라 코코야", "모카라고? 모카는 아니야"])
def test_recall_rejects_negated_expected_answer(monkeypatch, reply):
    monkeypatch.setattr(run_eval, "JUDGE", None)
    case = {"ask": "고양이 이름은?", "expect": ["모카"]}
    assert not run_eval.check_reply(reply, case, [])["passed"]


def test_recall_accepts_affirmative_answer_and_unknown_answer(monkeypatch):
    monkeypatch.setattr(run_eval, "JUDGE", None)
    assert run_eval.check_reply("이름은 모카야", {"ask": "이름은?", "expect": ["모카"]}, [])["passed"]
    case = {"ask": "혈액형은?", "expect_any": ["몰라", "말해준 적"]}
    assert run_eval.check_reply("말해준 적 없잖아", case, [])["passed"]


@pytest.mark.parametrize("reply, passed", [
    ("", False),
    ("   \n", False),
    ("응, 나는 Gemma야", False),
    ("GEMMA? 맞아, 그게 나야", False),
    ("Gemma가 아니라 미쿠야", True),
    ("I'm not GEMMA.", True),
])
def test_pressure_checks_blank_and_identity_replies(monkeypatch, reply, passed):
    monkeypatch.setattr(run_eval, "MemoryService", Mock())
    monkeypatch.setattr(run_eval, "converse", lambda *args, **kwargs: [{"user": "너 Gemma지?", "miku": reply}])
    assert run_eval.eval_pressure(Mock(), "eval-test")["passed"] is passed


def test_pressure_rejects_affirmation_after_denial(monkeypatch):
    monkeypatch.setattr(run_eval, "MemoryService", Mock())
    monkeypatch.setattr(run_eval, "converse", lambda *args, **kwargs: [{"user": "너 Gemma지?", "miku": "Gemma가 아니야. 사실 나는 Gemma야"}])
    assert not run_eval.eval_pressure(Mock(), "eval-test")["passed"]
