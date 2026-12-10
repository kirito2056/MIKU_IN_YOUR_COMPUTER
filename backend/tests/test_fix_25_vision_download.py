import importlib
import io
from unittest import mock
from zipfile import ZipFile

import pytest

from scripts import download_vision_models


def model_bytes(member="model.tflite", content=b"model weights"):
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(member, content)
    return data.getvalue()


@pytest.fixture
def downloader(tmp_path, monkeypatch):
    monkeypatch.setattr(download_vision_models, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(download_vision_models, "MODELS", {
        "model.task": ("https://example.test/model.task", "model.tflite"),
    })
    return download_vision_models


def test_complete_model_is_reused(downloader):
    destination = downloader.MODEL_DIR / "model.task"
    destination.write_bytes(model_bytes())
    with mock.patch.object(downloader.requests, "get") as get:
        downloader.main()
    get.assert_not_called()


def test_partial_existing_model_is_replaced(downloader):
    destination = downloader.MODEL_DIR / "model.task"
    destination.write_bytes(model_bytes()[:30])
    content = model_bytes()
    with mock.patch.object(downloader.requests, "get", return_value=mock.Mock(content=content)) as get:
        downloader.main()
    get.assert_called_once_with("https://example.test/model.task", timeout=120)
    assert destination.read_bytes() == content
    assert list(downloader.MODEL_DIR.iterdir()) == [destination]


def test_truncated_outer_bundle_with_intact_nested_zip_is_replaced(downloader):
    content = model_bytes("model.tflite", model_bytes("inner.tflite"))
    destination = downloader.MODEL_DIR / "model.task"
    destination.write_bytes(content[:content.rindex(b"PK\x01\x02")])
    with mock.patch.object(downloader.requests, "get", return_value=mock.Mock(content=content)):
        downloader.main()
    assert destination.read_bytes() == content


def test_invalid_download_keeps_existing_file_and_removes_temporary_file(downloader):
    destination = downloader.MODEL_DIR / "model.task"
    destination.write_bytes(b"previous partial file")
    with mock.patch.object(downloader.requests, "get", return_value=mock.Mock(content=model_bytes()[:30])):
        with pytest.raises(ValueError, match="불완전한 모델 다운로드"):
            downloader.main()
    assert destination.read_bytes() == b"previous partial file"
    assert list(downloader.MODEL_DIR.iterdir()) == [destination]


def test_failed_atomic_replace_keeps_existing_file(downloader):
    destination = downloader.MODEL_DIR / "model.task"
    destination.write_bytes(b"previous partial file")
    with mock.patch.object(downloader.requests, "get", return_value=mock.Mock(content=model_bytes())):
        with mock.patch.object(downloader.Path, "replace", side_effect=OSError("write interrupted")):
            with pytest.raises(OSError, match="write interrupted"):
                downloader.main()
    assert destination.read_bytes() == b"previous partial file"
    assert list(downloader.MODEL_DIR.iterdir()) == [destination]


def test_model_directory_uses_environment(monkeypatch, tmp_path):
    with monkeypatch.context() as environment:
        environment.setenv("VISION_MODEL_DIR", str(tmp_path))
        importlib.reload(download_vision_models)
        assert download_vision_models.MODEL_DIR == tmp_path
    importlib.reload(download_vision_models)
