import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import pytest


def load_downloader(monkeypatch, tmp_path, snapshot_download):
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_gemma4_12b.py"
    spec = importlib.util.spec_from_file_location("fix_25_gemma_downloader", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LOCAL_DIR = tmp_path / "model"
    return module


def test_download_failure_exits_unsuccessfully(monkeypatch, tmp_path, capsys):
    def fail_download(**kwargs):
        raise RuntimeError("authentication failed")

    module = load_downloader(monkeypatch, tmp_path, fail_download)

    with pytest.raises(SystemExit) as error:
        module.download_model()

    assert error.value.code == 1
    assert "authentication failed" in capsys.readouterr().out


def test_download_success_returns_normally(monkeypatch, tmp_path, capsys):
    calls = []
    module = load_downloader(monkeypatch, tmp_path, lambda **kwargs: calls.append(kwargs))

    module.download_model()

    assert calls[0]["repo_id"] == module.MODEL_ID
    assert calls[0]["local_dir"] == str(module.LOCAL_DIR)
    assert module.LOCAL_DIR.is_dir()
    assert "Download completed successfully!" in capsys.readouterr().out
