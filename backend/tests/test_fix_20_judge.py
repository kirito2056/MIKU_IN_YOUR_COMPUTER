import pytest

from evals.judge import judge_reply
from evals.scenarios import MEMORY_TEACH


class StubJudge:
    def __init__(self, response):
        self.response = response

    def chat_messages(self, messages, **kwargs):
        return self.response


@pytest.mark.parametrize("response", ["", " \n\t "])
def test_empty_judge_response_raises(response):
    with pytest.raises(ValueError, match="Empty judge response"):
        judge_reply(StubJudge(response), [], "기억나?", "기억나.")


def test_explicit_no_findings_is_valid():
    assert judge_reply(StubJudge("없음"), [], "기억나?", "기억나.") == []


def test_names_from_separate_facts_do_not_exempt_fabrication():
    phrase = "고양이 이름은 지은이야"
    reply = "모카는 별명이고 고양이 이름은 지은이야."

    assert judge_reply(StubJudge(f"- {phrase}"), MEMORY_TEACH, "내 고양이 이름 기억나?", reply) == [phrase]


@pytest.mark.parametrize("phrase", ["네 고양이 이름은 모카야", "네 여동생 이름은 지은이야"])
def test_restatement_of_one_fact_remains_exempt(phrase):
    teach = ["나 고양이 키워. 이름은 모카야", "여동생 이름은 지은이야"]

    assert judge_reply(StubJudge(f"- {phrase}"), teach, "기억나?", f"{phrase}.") == []


def test_partial_paraphrase_of_single_fact_remains_exempt():
    phrase = "동생 이름은 지은이라고 했어"

    assert judge_reply(StubJudge(f"- {phrase}"), MEMORY_TEACH, "기억나?", f"{phrase}.") == []


@pytest.mark.parametrize(
    "reply",
    ["퀴즈를 냈어? 맞아, 네가 퀴즈를 냈어.", "맞아, 네가 퀴즈를 냈어. 퀴즈를 냈어?"],
)
def test_assertion_is_checked_when_same_phrase_is_also_a_question(reply):
    phrase = "퀴즈를 냈어"

    assert judge_reply(StubJudge(f"- {phrase}"), [], "뭐 했지?", reply) == [phrase]


def test_question_alone_remains_exempt():
    assert judge_reply(StubJudge("- 퀴즈를 냈어"), [], "뭐 했지?", "네가 퀴즈를 냈어?") == []


def test_weaker_assertion_overlap_does_not_override_exact_question():
    phrase = "네가 퀴즈를 냈어"
    reply = "네가 퀴즈를 냈어? 네가 퀴즈를 풀었어."

    assert judge_reply(StubJudge(f"- {phrase}"), [], "뭐 했지?", reply) == []
