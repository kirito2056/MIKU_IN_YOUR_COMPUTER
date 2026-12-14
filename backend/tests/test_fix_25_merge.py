import runpy
import sys
from unittest.mock import Mock

import pytest

from finetuning import model_utils
from scripts import merge_lora as merge_module
from scripts.merge_lora import merge_lora


@pytest.mark.parametrize("alias", ["same", "parent", "symlink"])
def test_merge_rejects_base_model_output(tmp_path, alias):
    base = tmp_path / "base"
    base.mkdir()
    original = base / "weights"
    original.write_bytes(b"original")
    output = base
    if alias == "parent":
        output = base / ".." / "base"
    elif alias == "symlink":
        output = tmp_path / "alias"
        try:
            output.symlink_to(base, target_is_directory=True)
        except OSError:
            pytest.skip("Requires symlink privilege")

    with pytest.raises(ValueError, match="출력 경로"):
        merge_lora(str(base), str(tmp_path / "adapter"), str(output))

    assert original.read_bytes() == b"original"


@pytest.mark.parametrize("explicit", [False, True])
def test_merge_cli_chooses_adapter(tmp_path, monkeypatch, explicit):
    monkeypatch.setattr(model_utils, "BACKEND_DIR", tmp_path)
    (tmp_path / "models/Gemma4_12B").mkdir(parents=True)
    outputs = tmp_path / "models/outputs"
    for version in (6, 9, 10):
        adapter = outputs / f"miku_gemma4_v{version}"
        adapter.mkdir(parents=True)
        for filename in ("adapter_config.json", "adapter_model.safetensors"):
            (adapter / filename).write_text("data")

    args = ["--lora", "models/outputs/miku_gemma4_v9"] if explicit else []
    monkeypatch.setattr(sys, "argv", [merge_module.__file__, *args])
    peft = Mock()
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(sys.modules, "transformers", Mock())
    runpy.run_path(merge_module.__file__, run_name="__main__")

    expected = outputs / ("miku_gemma4_v9" if explicit else "miku_gemma4_v10")
    assert peft.PeftModel.from_pretrained.call_args.args[1] == str(expected)


def test_latest_incomplete_adapter_does_not_fall_back(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_module, "resolve_backend_path", lambda path: tmp_path)
    adapter = tmp_path / "miku_gemma4_v6"
    adapter.mkdir()
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / filename).write_text("data")
    (tmp_path / "miku_gemma4_v7").mkdir()

    with pytest.raises(FileNotFoundError, match="불완전"):
        merge_module.latest_lora_path()


def test_missing_latest_adapter_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_module, "resolve_backend_path", lambda path: tmp_path)

    with pytest.raises(FileNotFoundError, match="--lora"):
        merge_module.latest_lora_path()
