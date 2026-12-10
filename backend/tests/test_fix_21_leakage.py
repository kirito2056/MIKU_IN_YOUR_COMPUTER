import json

import pytest

from finetuning import check_eval_leakage
from finetuning import model_utils


def write_records(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps([{"messages": [{"role": "user", "content": content}]}]),
        encoding="utf-8",
    )


def test_checks_selected_external_training_file(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "external" / "training.json"
    write_records(selected, "오늘 저녁에는 산책을 갈까?")
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: ["오늘 저녁에는 산책을 갈까?"])

    assert check_eval_leakage.main(["--dataset_path", str(selected)]) == 1
    assert f"[exact] {selected}#0" in capsys.readouterr().out


def test_directory_scope_matches_training_loader(tmp_path, monkeypatch):
    selected = tmp_path / "selected"
    write_records(selected / "nested" / "chat.json", "새로운 하루")
    write_records(tmp_path / "old_merged.json", "오늘 저녁에는 산책을 갈까?")
    (selected / "_manifest.json").write_text('{"count": 1}', encoding="utf-8")
    monkeypatch.setattr(model_utils, "BACKEND_DIR", tmp_path)
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: ["오늘 저녁에는 산책을 갈까?"])

    assert len(check_eval_leakage.training_records("selected")) == 1
    assert check_eval_leakage.main(["--dataset_path", "selected"]) == 0


def test_default_scope_is_training_directory(tmp_path, monkeypatch):
    selected = tmp_path / "miku_chat"
    write_records(selected / "chat.json", "새로운 하루")
    write_records(tmp_path / "old_merged.json", "오늘 저녁에는 산책을 갈까?")
    monkeypatch.setattr(check_eval_leakage, "DATASETS_DIR", selected)
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: ["오늘 저녁에는 산책을 갈까?"])

    assert check_eval_leakage.main([]) == 0


@pytest.mark.parametrize("kind", ["missing", "directory", "array", "skipped"])
def test_unchecked_dataset_fails(tmp_path, monkeypatch, capsys, kind):
    selected = tmp_path / "training"
    if kind == "directory":
        selected.mkdir()
    elif kind == "array":
        selected.write_text("[]", encoding="utf-8")
    elif kind == "skipped":
        selected.write_text('[{"other": "value"}]', encoding="utf-8")
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: [])

    assert check_eval_leakage.main(["--dataset_path", str(selected)]) == 1
    assert "데이터셋 검사 실패" in capsys.readouterr().out


def test_substring_uses_exact_match_normalization(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "training.json"
    write_records(selected, "질문 하나 있어. 오늘저녁에는, 산책을갈까!")
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: ["오늘 저녁에는 산책을 갈까?"])

    assert check_eval_leakage.main(["--dataset_path", str(selected)]) == 1
    output = capsys.readouterr().out
    assert "[substring]" in output
    assert "[exact]" not in output


def test_normalized_exact_match_is_reported_once(tmp_path, monkeypatch, capsys):
    selected = tmp_path / "training.json"
    write_records(selected, "오늘저녁에는, 산책을갈까!")
    monkeypatch.setattr(check_eval_leakage, "eval_prompts", lambda: ["오늘 저녁에는 산책을 갈까?"])

    assert check_eval_leakage.main(["--dataset_path", str(selected)]) == 1
    output = capsys.readouterr().out
    assert "[exact]" in output
    assert "[substring]" not in output
