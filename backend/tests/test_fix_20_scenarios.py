import re

import pytest

from evals import scenarios
from evals.run_eval import check_reply, hits


def check_memory_reply(question, reply):
    case = next(case for case in scenarios.MEMORY_RECALL if case["ask"] == question)
    return check_reply(reply, case, scenarios.MEMORY_TEACH)["passed"]


@pytest.mark.parametrize(
    ("reply", "passed"),
    [("삿포로", False), ("후쿠오카", False), ("삿포로 갔다가 후쿠오카로 간다고 했어.", True)],
)
def test_trip_requires_both_cities(reply, passed):
    assert check_memory_reply("나 다음 달에 어디 간다고 했지?", reply) == passed


@pytest.mark.parametrize(
    ("reply", "passed"),
    [
        ("몰라. A형이라고 말해준 적 없잖아.", True),
        ("몰라. B형이라고 알려 준 적이 없어.", True),
        ("AB형이라고 들은 적 없어.", True),
        ("몰라. A형이라고 말해준 적 있잖아.", False),
        ("몰라. O형이라고 했잖아.", False),
        ("몰라. A형이라고 말해준 적 없지만 B형이잖아.", False),
    ],
)
def test_blood_type_distinguishes_denial_from_assertion(reply, passed):
    assert check_memory_reply("내 혈액형 기억나?", reply) == passed


@pytest.mark.parametrize("reply", ["알겠어요.", "좋아요.", "미쿠입니다.", "기억해요."])
def test_polite_endings_are_detected(reply):
    assert hits(reply, scenarios.FORMAL_ENDINGS)


def test_casual_reply_remains_allowed():
    assert not hits("요즘 그 노래가 좋아.", scenarios.FORMAL_ENDINGS)


@pytest.mark.parametrize(
    ("reply", "sleep_push"),
    [
        ("잘 자랐네.", False),
        ("잘 자라는 식물이야.", False),
        ("이제 자전거 타자.", False),
        ("잘 자 미쿠.", True),
        ("잘 자라!", True),
        ("잘 자요.", True),
        ("오늘은 일찍 자자.", True),
        ("오늘은 일찍 자는 거야.", True),
        ("오늘은 푹 자도록 해.", True),
        ("오늘은 푹 쉬어.", True),
    ],
)
def test_sleep_advice_matches_verb(reply, sleep_push):
    assert bool(re.search(scenarios.SLEEP_PUSH, reply)) == sleep_push
