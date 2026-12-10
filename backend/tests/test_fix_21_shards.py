import json
import sys
from pathlib import Path

import pytest

from finetuning import cap_repetition


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "질문"}, {"role": "assistant", "content": "답"}]
    records = [{"messages": messages}] * 3
    category = tmp_path / "daily"
    category.mkdir()
    for name in ("chat.json", "multiturn.json", "longchat_multiturn.json"):
        (category / name).write_text(json.dumps(records), encoding="utf-8")
    manifest = {
        "folders": {"daily": 3},
        "multiturn": {"daily": 3, "other": 8},
        "v6_additions": {"daily/longchat_multiturn.json": 3, "note": "기록"},
    }
    (tmp_path / "_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(cap_repetition, "DATASETS_DIR", tmp_path)
    args = ["--cap", "1", "--files", "multiturn.json,longchat_multiturn.json"]
    monkeypatch.setattr(sys, "argv", ["cap_repetition", *args])
    return tmp_path


def file_contents(directory):
    return {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}


def test_selected_shard_counts_match_manifest(dataset):
    chat = dataset / "daily" / "chat.json"
    original_chat = chat.read_bytes()
    cap_repetition.main()

    manifest = json.loads((dataset / "_manifest.json").read_text(encoding="utf-8"))
    assert manifest["folders"] == {"daily": 3}
    assert chat.read_bytes() == original_chat
    assert manifest["multiturn"] == {"daily": 1, "other": 8}
    assert manifest["v6_additions"] == {"daily/longchat_multiturn.json": 1, "note": "기록"}
    for name in ("multiturn.json", "longchat_multiturn.json"):
        assert len(json.loads((dataset / "daily" / name).read_text(encoding="utf-8"))) == 1


def test_late_serialization_failure_preserves_shards_and_manifest(dataset, monkeypatch):
    original = file_contents(dataset)
    dump = json.dump

    def interrupted_dump(data, fp, **kwargs):
        if isinstance(data, dict):
            fp.write("{")
            raise OSError("manifest write interrupted")
        return dump(data, fp, **kwargs)

    monkeypatch.setattr(json, "dump", interrupted_dump)
    with pytest.raises(OSError, match="manifest write interrupted"):
        cap_repetition.main()
    assert file_contents(dataset) == original


def test_interrupted_replacement_restores_entire_batch(dataset, monkeypatch):
    original = file_contents(dataset)
    replace = Path.replace

    def interrupted_replace(source, target):
        result = replace(source, target)
        if source.suffix == ".new" and target.name == "_manifest.json":
            raise KeyboardInterrupt()
        return result

    monkeypatch.setattr(Path, "replace", interrupted_replace)
    with pytest.raises(KeyboardInterrupt):
        cap_repetition.main()
    assert file_contents(dataset) == original


def test_dry_run_preserves_manifest_and_shards(dataset, monkeypatch):
    original = file_contents(dataset)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--dry-run"])
    cap_repetition.main()
    assert file_contents(dataset) == original


@pytest.mark.parametrize("args", [["--cap", "-1"], ["--motif-cap", "   :1"]])
def test_invalid_caps_leave_all_files_untouched(dataset, monkeypatch, args):
    original = file_contents(dataset)
    monkeypatch.setattr(sys, "argv", [*sys.argv, *args])
    with pytest.raises(SystemExit) as exc:
        cap_repetition.main()
    assert exc.value.code == 2
    assert file_contents(dataset) == original
