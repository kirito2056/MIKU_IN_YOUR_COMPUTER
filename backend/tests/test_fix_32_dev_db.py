import importlib.util
import json
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
from dotenv import dotenv_values


@pytest.fixture
def dev_db():
    path = Path(__file__).resolve().parents[2] / "scripts" / "dev_db.py"
    spec = importlib.util.spec_from_file_location("fix_32_dev_db", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def bootstrap(dev_db, monkeypatch, tmp_path):
    backend = tmp_path / "backend"
    backend.mkdir()
    template = "DATABASE_URL=postgresql://miku:miku@localhost:5433/miku\nLLAMA_AUTOSTART=false\n"
    (backend / ".env.example").write_text(template, encoding="utf-8")
    monkeypatch.setattr(dev_db, "ROOT", tmp_path)
    monkeypatch.setattr(dev_db, "BACKEND", backend)
    monkeypatch.setattr(dev_db.shutil, "which", lambda name: "/fake/docker")
    monkeypatch.setattr(dev_db.sys, "argv", ["dev_db.py"])
    container = {
        "State": {"Health": {"Status": "healthy"}},
        "Config": {
            "Env": ["POSTGRES_USER=miku", "POSTGRES_PASSWORD=miku", "POSTGRES_DB=miku"]
        },
        "NetworkSettings": {"Ports": {"5432/tcp": [{"HostPort": "5433"}]}},
    }
    config = {"volumes": {"miku_pgdata": {"name": "custom_project_miku_pgdata"}}}
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if cmd == ["docker", "compose", "ps", "-q", "postgres"]:
            return subprocess.CompletedProcess(cmd, 0, "c0ffee\n", "")
        if cmd == ["docker", "inspect", "c0ffee"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps([container]), "")
        if cmd[:3] == ["docker", "compose", "config"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(config), "")
        if cmd[:3] == ["docker", "compose", "port"]:
            host_port = container["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"]
            return subprocess.CompletedProcess(cmd, 0, f"127.0.0.1:{host_port}\n", "")
        if cmd[:5] == ["docker", "compose", "exec", "-T", "postgres"]:
            return subprocess.CompletedProcess(cmd, 0, "12345\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dev_db.subprocess, "run", fake_run)
    monkeypatch.setattr(dev_db, "migration_dsn", lambda: dotenv_values(backend / ".env")["DATABASE_URL"])
    return backend, container, config, commands


@pytest.mark.parametrize(
    ("port", "password"),
    [("5433", "miku"), ("15433", "custom-secret"), ("25433", "p@ss:# /%$'${VALUE}=한글")],
)
def test_new_env_uses_running_postgres_settings(dev_db, bootstrap, port, password):
    backend, container, _, commands = bootstrap
    container["Config"]["Env"][1] = f"POSTGRES_PASSWORD={password}"
    container["NetworkSettings"]["Ports"]["5432/tcp"][0]["HostPort"] = port

    assert dev_db.main() == 0

    lines = (backend / ".env").read_text(encoding="utf-8").splitlines()
    url = urlsplit(lines[0].split("=", 1)[1].strip("\"'"))
    assert url.scheme == "postgresql"
    assert url.username == "miku"
    assert unquote(url.password) == password
    assert url.hostname == "localhost"
    assert url.port == int(port)
    assert url.path == "/miku"
    assert lines[1] == "LLAMA_AUTOSTART=false"
    assert commands[-1] == [
        dev_db.sys.executable, "db/apply_schema.py", "--expected-system-identifier", "12345",
    ]


def test_existing_env_is_preserved(dev_db, bootstrap):
    backend, _, _, _ = bootstrap
    original = "DATABASE_URL=postgresql://existing@localhost:5433/miku\n"
    (backend / ".env").write_text(original, encoding="utf-8")

    assert dev_db.main() == 0

    assert (backend / ".env").read_text(encoding="utf-8") == original


@pytest.mark.parametrize("external", [False, True])
def test_reset_removes_only_postgres_and_its_managed_volume(dev_db, bootstrap, monkeypatch, external):
    _, _, config, commands = bootstrap
    config["volumes"]["miku_pgdata"]["external"] = external
    monkeypatch.setattr(dev_db.sys, "argv", ["dev_db.py", "--reset"])

    assert dev_db.main() == 0

    expected = [
        ["docker", "compose", "config", "--format", "json"],
        ["docker", "compose", "rm", "--stop", "--force", "postgres"],
    ]
    if not external:
        expected.append(["docker", "volume", "rm", "--force", "custom_project_miku_pgdata"])
    expected.append(["docker", "compose", "up", "-d", "postgres"])
    expected.append(["docker", "compose", "ps", "-q", "postgres"])
    expected.append(["docker", "compose", "port", "postgres", "5432"])
    expected.append([
        "docker", "compose", "exec", "-T", "postgres", "psql", "-U", "miku", "-d", "miku",
        "-Atc", "SELECT system_identifier FROM pg_control_system()",
    ])
    assert [cmd for cmd in commands if cmd[0] == "docker" and cmd[1] != "inspect"] == expected


def test_inspect_hang_obeys_healthcheck_deadline(dev_db, monkeypatch):
    clock = [100.0]
    observed = []
    monkeypatch.setattr(dev_db.time, "monotonic", lambda: clock[0])

    def inspect_timeout(cmd, **kwargs):
        observed.append(kwargs["timeout"])
        if cmd[:2] == ["docker", "compose"]:
            clock[0] += 1.0
            return subprocess.CompletedProcess(cmd, 0, "c0ffee\n", "")
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(dev_db.subprocess, "run", inspect_timeout)

    with pytest.raises(RuntimeError, match="healthcheck timeout"):
        dev_db.wait_postgres_healthy(timeout_sec=3)

    assert observed == [3.0, 2.0]


def test_compose_lookup_hang_obeys_healthcheck_deadline(dev_db, monkeypatch):
    observed = []
    monkeypatch.setattr(dev_db.time, "monotonic", lambda: 100.0)

    def lookup_timeout(cmd, **kwargs):
        observed.append(cmd)
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(dev_db.subprocess, "run", lookup_timeout)

    with pytest.raises(RuntimeError, match="healthcheck timeout"):
        dev_db.wait_postgres_healthy(timeout_sec=3)

    assert observed == [["docker", "compose", "ps", "-q", "postgres"]]


def test_healthcheck_finds_postgres_through_compose(dev_db, monkeypatch):
    clock = [100.0]
    commands = []
    listed = iter(["", "c0ffee\n"])
    container = {"State": {"Health": {"Status": "healthy"}}}
    monkeypatch.setattr(dev_db.time, "monotonic", lambda: clock[0])

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if cmd[:2] == ["docker", "compose"]:
            return subprocess.CompletedProcess(cmd, 0, next(listed), "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps([container]), "")

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(dev_db.subprocess, "run", fake_run)
    monkeypatch.setattr(dev_db.time, "sleep", sleep)

    assert dev_db.wait_postgres_healthy() == container
    assert commands == [
        ["docker", "compose", "ps", "-q", "postgres"],
        ["docker", "compose", "ps", "-q", "postgres"],
        ["docker", "inspect", "c0ffee"],
    ]
    assert clock[0] == 102.0


def test_poll_sleep_stays_within_healthcheck_deadline(dev_db, monkeypatch):
    clock = [100.0]
    sleeps = []
    monkeypatch.setattr(dev_db.time, "monotonic", lambda: clock[0])

    def pending_inspect(cmd, **kwargs):
        if cmd[:2] == ["docker", "compose"]:
            return subprocess.CompletedProcess(cmd, 0, "c0ffee\n", "")
        clock[0] += 0.75
        container = {"State": {"Health": {"Status": "starting"}}}
        return subprocess.CompletedProcess(cmd, 0, json.dumps([container]), "")

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(dev_db.subprocess, "run", pending_inspect)
    monkeypatch.setattr(dev_db.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="healthcheck timeout"):
        dev_db.wait_postgres_healthy(timeout_sec=1)

    assert sleeps == [0.25]
    assert clock[0] == 101.0
