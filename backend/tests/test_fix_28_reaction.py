from unittest import mock

import pytest

from services.reaction_service import Reaction, ReactionService, describe


@pytest.mark.parametrize(
    "reaction",
    [None, Reaction(None, "없음", "평소", "neutral", "tagger")],
)
def test_reaction_description_omits_reply_text(reaction):
    text = "홍길동님의 연락처는 010-1234-5678입니다."

    description = describe(reaction, "꺼짐", text)

    assert text not in description
    assert "홍길동" not in description
    assert "010-1234-5678" not in description
    assert "태거 꺼짐" in description


def test_react_logs_status_without_reply_text(capsys):
    service = ReactionService(None, None, {}, {}, {}, set())
    text = "홍길동님의 연락처는 010-1234-5678입니다."

    with mock.patch.object(service, "_tag", return_value=(None, "꺼짐")):
        assert service.react("연락처 알려줘", text) is None

    output = capsys.readouterr().out
    assert "기본 모션·음원" in output
    assert "태거 꺼짐" in output
    assert "홍길동" not in output
    assert "010-1234-5678" not in output
