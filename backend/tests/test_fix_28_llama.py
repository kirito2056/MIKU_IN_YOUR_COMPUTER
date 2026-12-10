import subprocess
from unittest import mock

import pytest

from services import llama_server


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost", "80"),
        ("https://localhost", "443"),
        ("http://127.0.0.1:8091/", "8091"),
        ("http://[::1]:8092", "8092"),
    ],
)
def test_port_of_valid_urls(url, expected):
    assert llama_server.port_of(url) == expected


def test_stop_waits_after_forced_termination():
    process = mock.Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("llama-server", 10), 0]
    server = llama_server.ManagedServer("http://127.0.0.1:8091")
    server._proc = process

    assert server.stop() is True

    assert process.method_calls == [
        mock.call.poll(),
        mock.call.terminate(),
        mock.call.wait(timeout=10),
        mock.call.kill(),
        mock.call.wait(),
    ]
    assert server._proc is None


def test_loading_server_is_reused_without_spawning(tmp_path):
    server = llama_server.ManagedServer("http://127.0.0.1:8091")
    responses = [mock.Mock(status_code=503), mock.Mock(status_code=200)]
    with (
        mock.patch.object(llama_server.requests, "get", side_effect=responses),
        mock.patch.object(llama_server.subprocess, "Popen") as popen,
        mock.patch.object(llama_server.time, "sleep"),
    ):
        server.start(
            ["llama-server", "--host", "127.0.0.1", "--port", "8091"],
            tmp_path / "server.log",
            5,
            lambda code: RuntimeError(str(code)),
            lambda: RuntimeError("timeout"),
        )

    popen.assert_not_called()
    assert server._proc is None


def test_remote_unavailable_server_does_not_spawn_local_process(tmp_path):
    server = llama_server.ManagedServer("http://remote.example:8091")
    with (
        mock.patch.object(
            llama_server.requests, "get", side_effect=llama_server.requests.ConnectionError()
        ),
        mock.patch.object(llama_server.subprocess, "Popen") as popen,
        pytest.raises(ValueError),
    ):
        server.start(
            ["llama-server", "--host", "127.0.0.1", "--port", "8091"],
            tmp_path / "server.log",
            0,
            lambda code: RuntimeError(str(code)),
            lambda: RuntimeError("timeout"),
        )

    popen.assert_not_called()
    assert server._proc is None


def test_start_timeout_uses_monotonic_clock(tmp_path):
    server = llama_server.ManagedServer("http://127.0.0.1:8091")
    process = mock.Mock()
    process.poll.return_value = None
    with (
        mock.patch.object(
            llama_server.requests, "get", side_effect=llama_server.requests.ConnectionError()
        ),
        mock.patch.object(llama_server.subprocess, "Popen", return_value=process),
        mock.patch.object(llama_server.time, "monotonic", side_effect=[100, 100, 102]),
        mock.patch.object(llama_server.time, "time", side_effect=AssertionError("wall clock")),
        mock.patch.object(llama_server.time, "sleep"),
        pytest.raises(RuntimeError, match="timeout"),
    ):
        server.start(
            ["llama-server", "--host", "127.0.0.1", "--port", "8091"],
            tmp_path / "server.log",
            1,
            lambda code: RuntimeError(str(code)),
            lambda: RuntimeError("timeout"),
        )

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=10)
    assert server._proc is None
