from pathlib import Path
from unittest import mock

import pytest
import requests

from services import tagger_service


def config(**values):
    return tagger_service.load_tagger_config({"TAGGER_ENABLED": "true", **values})


@pytest.mark.parametrize("autostart", ["true", "false"])
def test_loading_server_becomes_ready_without_starting(autostart):
    with mock.patch.object(tagger_service.requests, "get", side_effect=[
        mock.Mock(status_code=503), mock.Mock(status_code=200)
    ]), mock.patch.object(tagger_service.ManagedServer, "start") as start:
        service = tagger_service.TaggerService(config(TAGGER_AUTOSTART=autostart))
    assert service.server_url == "http://127.0.0.1:8092"
    start.assert_not_called()


@pytest.mark.parametrize("autostart", ["true", "false"])
def test_loading_server_timeout_does_not_start_another_server(autostart):
    with mock.patch.object(tagger_service.requests, "get", return_value=mock.Mock(status_code=503)), \
            mock.patch.object(tagger_service.ManagedServer, "start") as start:
        with pytest.raises(tagger_service.TaggerServiceError):
            tagger_service.TaggerService(config(TAGGER_AUTOSTART=autostart), startup_timeout=0)
    start.assert_not_called()


def test_absent_server_uses_configured_executable(tmp_path):
    executable = tmp_path / "custom-llama-server"
    executable.touch()
    model = tmp_path / "model.gguf"
    model.touch()
    settings = config(LLAMA_SERVER_EXE=str(executable), TAGGER_GGUF_PATH=str(model))
    with mock.patch.object(tagger_service.requests, "get", side_effect=requests.ConnectionError), \
            mock.patch.object(tagger_service, "find_server_exe") as discover, \
            mock.patch.object(tagger_service.ManagedServer, "start") as start:
        tagger_service.TaggerService(settings)
    discover.assert_not_called()
    assert start.call_args.args[0][0] == str(executable)


def test_absent_server_discovers_executable_when_unset(tmp_path):
    executable = tmp_path / "llama-server"
    executable.touch()
    model = tmp_path / "model.gguf"
    model.touch()
    with mock.patch.object(tagger_service.requests, "get", side_effect=requests.ConnectionError), \
            mock.patch.object(tagger_service, "find_server_exe", return_value=executable) as discover, \
            mock.patch.object(tagger_service.ManagedServer, "start") as start:
        tagger_service.TaggerService(config(TAGGER_GGUF_PATH=str(model)))
    discover.assert_called_once_with()
    assert start.call_args.args[0][0] == str(executable)


@pytest.mark.parametrize("layers", [0, -1, -2, 24])
def test_gpu_layer_values_only_force_cpu_for_zero(layers):
    command = tagger_service.server_command(
        Path("llama-server"), Path("model.gguf"), config(TAGGER_NGL=str(layers))
    )
    assert command[command.index("-ngl") + 1] == str(layers)
    assert ("--device" in command) == (layers == 0)
    if layers == 0:
        assert command[command.index("--device") + 1] == "none"
