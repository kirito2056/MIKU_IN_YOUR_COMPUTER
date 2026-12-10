import json
import shlex
import sys

import pytest

from finetuning import merge_datasets


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def run_merge(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["merge_datasets.py", *map(str, arguments)])
    return merge_datasets.main()


@pytest.mark.parametrize("custom_data", [[], [{"messages": [{"role": "user", "content": "new"}]}]])
def test_into_preserves_existing_entries_without_messages(tmp_path, monkeypatch, custom_data):
    existing = [{"metadata": "keep"}, None, 7, {"messages": []}]
    target = write_json(tmp_path / "existing.json", existing)
    custom = write_json(tmp_path / "custom.json", custom_data)

    assert run_merge(monkeypatch, "--into", target, "--custom", custom) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == existing + custom_data


@pytest.mark.parametrize("mode", ["into", "out"])
def test_missing_custom_file_fails_without_changing_destination(tmp_path, monkeypatch, mode):
    target = write_json(tmp_path / "existing.json", [{"messages": []}])
    original = target.read_bytes()
    custom = write_json(tmp_path / "custom.json", [{"messages": []}])
    missing = tmp_path / "missing.json"
    arguments = ["--into", target] if mode == "into" else ["--base", custom, "--out", target]

    assert run_merge(monkeypatch, *arguments, "--custom", custom, missing) != 0
    assert target.read_bytes() == original


def test_missing_custom_file_does_not_create_output(tmp_path, monkeypatch):
    base = write_json(tmp_path / "base.json", [{"messages": []}])
    target = tmp_path / "merged.json"

    assert run_merge(monkeypatch, "--base", base, "--out", target, "--custom", tmp_path / "missing.json") != 0
    assert not target.exists()


def test_into_write_failure_preserves_original_file(tmp_path, monkeypatch):
    target = write_json(tmp_path / "existing.json", [{"messages": []}])
    original = target.read_bytes()
    custom = write_json(tmp_path / "custom.json", [{"messages": []}])
    original_files = set(tmp_path.iterdir())

    def fail_dump(data, stream, **kwargs):
        stream.write("[")
        raise OSError("disk full")

    monkeypatch.setattr(merge_datasets.json, "dump", fail_dump)
    with pytest.raises(OSError, match="disk full"):
        run_merge(monkeypatch, "--into", target, "--custom", custom)

    assert target.read_bytes() == original
    assert set(tmp_path.iterdir()) == original_files


def test_training_guidance_uses_requested_output_path(tmp_path, monkeypatch, capsys):
    base = write_json(tmp_path / "base.json", [{"messages": []}])
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "renamed file.json"

    assert run_merge(monkeypatch, "--base", base, "--out", target.name) == 0

    guidance = [line for line in capsys.readouterr().out.splitlines() if "--dataset_path" in line]
    assert len(guidance) == 1
    assert shlex.split(guidance[0].split("--dataset_path", 1)[1]) == [str(target)]
