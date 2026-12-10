from unittest.mock import Mock

import pytest

from services import embedding_service


@pytest.mark.parametrize("configured_exe", [None, "", "custom-llama-server"])
def test_embedding_startup_respects_configured_executable(monkeypatch, tmp_path, configured_exe):
    if configured_exe:
        executable = tmp_path / configured_exe
        executable.touch()
        configured_exe = str(executable)
    if configured_exe is None:
        monkeypatch.delenv("LLAMA_SERVER_EXE", raising=False)
    else:
        monkeypatch.setenv("LLAMA_SERVER_EXE", configured_exe)
    model = tmp_path / "embedding.gguf"
    model.touch()
    discovered_exe = tmp_path / "discovered-llama-server"
    discovered_exe.touch()
    discover = Mock(return_value=discovered_exe)
    server = Mock()
    monkeypatch.setattr(embedding_service, "find_server_exe", discover)
    monkeypatch.setattr(embedding_service, "ManagedServer", Mock(return_value=server))
    monkeypatch.setattr(embedding_service, "health_ok", Mock(return_value=False))
    monkeypatch.setattr(embedding_service.EmbeddingService, "_embed_raw", Mock(return_value=[]))

    embedding_service.EmbeddingService(gguf_path=str(model))

    cmd = server.start.call_args.args[0]
    assert cmd[0] == (configured_exe or str(discovered_exe))
    if configured_exe:
        discover.assert_not_called()
    else:
        discover.assert_called_once_with()


def test_embedding_startup_rejects_missing_configured_executable(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_SERVER_EXE", str(tmp_path / "missing-llama-server"))
    discover = Mock()
    server = Mock()
    monkeypatch.setattr(embedding_service, "find_server_exe", discover)
    monkeypatch.setattr(embedding_service, "ManagedServer", Mock(return_value=server))
    monkeypatch.setattr(embedding_service, "health_ok", Mock(return_value=False))

    with pytest.raises(embedding_service.EmbeddingServiceError, match="실행파일"):
        embedding_service.EmbeddingService()

    server.start.assert_not_called()
    discover.assert_not_called()
