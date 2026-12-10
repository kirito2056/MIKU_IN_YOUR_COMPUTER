from pathlib import Path
from unittest.mock import Mock

import pytest

from services import llamacpp_service


@pytest.mark.parametrize("relative", [True, False])
def test_server_command_uses_absolute_checked_executable(tmp_path, monkeypatch, relative):
    backend_dir = tmp_path / "backend"
    backend_dir.mkdir()
    executable = backend_dir / "bin" / "llama-server"
    executable.parent.mkdir()
    executable.touch()
    model = backend_dir / "model.gguf"
    model.touch()
    monkeypatch.chdir(backend_dir)
    monkeypatch.setattr(llamacpp_service, "health_ok", lambda url: False)
    start = Mock()
    monkeypatch.setattr(llamacpp_service.ManagedServer, "start", start)
    server_exe = "bin/llama-server" if relative else str(executable)

    service = llamacpp_service.LlamaCppService(
        server_exe=server_exe,
        gguf_path=str(model),
    )

    command = start.call_args.args[0]
    assert Path(command[0]).is_absolute()
    assert Path(command[0]) == executable
    assert service.server_exe == executable
