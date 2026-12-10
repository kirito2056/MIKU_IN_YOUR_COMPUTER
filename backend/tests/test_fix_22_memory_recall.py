import json
from datetime import timedelta

from finetuning import generate_memory_recall_data as generator
from services.memory_service import render_system_prompt


def test_prompt_changes_preserve_history_and_use_current_question():
    turns = [
        ("내 신발 사이즈 알아?", "아직 못 들었어."),
        ("오늘은 산책 가자", "좋아."),
        ("내 취미 기억나?", "알려주면 기억할게."),
    ]
    records = generator.build_records({"facts": [], "turns": turns}, 0)

    assert len(records) == 3
    for index, record in enumerate(records):
        messages = record["messages"]
        assert messages[0] == {
            "role": "system",
            "content": render_system_prompt(generator.TODAY, turns[index][0], [], []),
        }
        assert messages[1:] == [
            {"role": role, "content": content}
            for turn in turns[:index + 1]
            for role, content in zip(("user", "assistant"), turn)
        ]


def test_unchanged_prompts_keep_one_multiturn_record():
    spec = generator.RECORDS[0]
    records = generator.build_records(spec, 2)
    today = generator.TODAY - timedelta(days=34)
    facts = [
        {"content": content, "heard_day": today - timedelta(days=days)}
        for content, days in spec["facts"]
    ]

    assert len(records) == 1
    assert len(records[0]["messages"]) == 1 + 2 * len(spec["turns"])
    assert records[0]["messages"][0]["content"] == render_system_prompt(
        today, spec["turns"][-1][0], facts, []
    )


def test_consecutive_unchanged_prompts_are_grouped_after_a_change():
    spec = {
        "facts": [],
        "turns": [("내 취미 알아?", "몰라."), ("산책 가자", "좋아."), ("공원으로 가자", "응.")],
    }

    records = generator.build_records(spec, 0)

    assert len(records) == 2
    assert len(records[0]["messages"]) == 3
    assert len(records[1]["messages"]) == 7
    assert records[1]["messages"][0]["content"] == render_system_prompt(
        generator.TODAY, spec["turns"][-1][0], [], []
    )


def test_main_writes_all_prompt_groups(tmp_path, monkeypatch):
    spec = {"facts": [], "turns": [("내 취미 알아?", "몰라."), ("산책 가자", "좋아.")]}
    output = tmp_path / "recall.json"
    monkeypatch.setattr(generator, "RECORDS", [spec])
    monkeypatch.setattr(generator, "OUT_PATH", output)

    generator.main()

    assert json.loads(output.read_text(encoding="utf-8")) == generator.build_records(spec, 0)
