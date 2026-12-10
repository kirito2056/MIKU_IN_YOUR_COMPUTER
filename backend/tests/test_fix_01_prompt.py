from datetime import date

import pytest

from services.memory_service import MemoryService, is_recall_question, render_system_prompt


@pytest.mark.parametrize("message", ["내일 비가 언제 그칠까?", "바나나 언제 먹을까?", "우리나라에 언제 왔어?"])
def test_unrelated_words_do_not_make_personal_recall(message):
    assert not is_recall_question(message)


@pytest.mark.parametrize("message", [
    "내가 고른 숫자 기억해?", "내 생일 언제야?", "나는 뭐라고 했지?", "우리 언제 만났지?",
    "나에게 언제 줬지?", "나한테는 뭐라고 했지?", "나의 생일 기억해?", "우리한테 언제 줬지?",
    "내게는 뭐라고 했지?", "우리들에게 언제 줬지?",
])
def test_personal_recall_with_particles(message):
    assert is_recall_question(message)


@pytest.mark.parametrize("message", [
    "드디어 긴 프로젝트가 끝났구나", "내가 제일 좋아하는 과일은 바나나",
    "내 별명은 하모니", "오늘 저녁은 라자냐", "내 별명은 모니카",
])
def test_statements_ending_in_na_are_recall_candidates(message):
    assert not MemoryService._is_question(message)


@pytest.mark.parametrize("message", [
    "끝났니", "끝났냐", "끝났나", "끝났을까", "기억해?", "뭐 먹을까", "언제 갈까", "알았니",
])
def test_question_endings_remain_questions(message):
    assert MemoryService._is_question(message)


def test_greeting_period_skips_analysis():
    assert MemoryService.is_small_talk("안녕.")
    assert MemoryService.is_small_talk("안녕!")
    assert not MemoryService.is_small_talk("안녕..")


def test_empty_search_preserves_current_dialogue_evidence():
    prompt = render_system_prompt(date(2026, 12, 10), "내가 고른 숫자 기억해?", [], [])
    assert "현재 대화 이력에서 먼저 답을 찾아" in prompt
    assert "어느 쪽에서도 확인할 수 없는 사실" in prompt
    assert "이 질문에 대한 기억: 없음" not in prompt


def test_exact_dates_allow_relative_plan_and_recency_comparisons():
    prompt = render_system_prompt(
        date(2026, 12, 10),
        "내 시험 언제야?",
        [
            {"content": "내일 시험", "heard_day": date(2026, 12, 2)},
            {"content": "내일 시험", "heard_day": date(2026, 11, 27)},
        ],
        [{"text": "부산으로 이사했어", "day": date(2026, 12, 5)}],
    )
    assert "2026-12-02" in prompt
    assert "2026-11-27" in prompt
    assert "2026-12-05" in prompt
    assert "날짜와 발화 내용을 비교" in prompt
    assert "위 목록이 최신" not in prompt
