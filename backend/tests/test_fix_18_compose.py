import os
import shutil
import subprocess
from pathlib import Path

import pytest
from psycopg2.extensions import parse_dsn


@pytest.fixture(scope="module")
def services():
    yaml = pytest.importorskip("yaml")
    compose = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    return yaml.safe_load(compose.read_text(encoding="utf-8"))["services"]


def test_postgres_password_is_supplied_separately(services):
    database = services["postgres"]["environment"]
    backend = services["backend"]["environment"]
    assert backend["PGPASSWORD"] == database["POSTGRES_PASSWORD"]
    assert parse_dsn(backend["DATABASE_URL"]) == {
        "dbname": database["POSTGRES_DB"],
        "user": database["POSTGRES_USER"],
        "host": "postgres",
        "port": "5432",
    }


def test_backend_uses_host_voice_directory_and_settings(services):
    backend = services["backend"]
    project_root = backend["build"]["args"]["PROJECT_ROOT"]
    assert "./voice:" + project_root + "/voice:ro" in backend["volumes"]
    assert {"path": "./backend/.env", "required": False} in backend["env_file"]
    assert "host.docker.internal:host-gateway" in backend["extra_hosts"]
    assert not any(name.startswith("TTS_") for name in backend["environment"])


@pytest.mark.skipif(os.name == "nt" or shutil.which("sh") is None, reason="Requires a POSIX shell")
@pytest.mark.parametrize(("configured", "expected"), [
    (None, "http://host.docker.internal:9880"),
    ("http://127.0.0.1:9881", "http://host.docker.internal:9881"),
    ("http://localhost:9882/tts", "http://host.docker.internal:9882/tts"),
    ("https://voice.example/tts", "https://voice.example/tts"),
])
def test_tts_endpoint_at_backend_startup(services, tmp_path, configured, expected):
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    env.pop("TTS_API_URL", None)
    if configured is not None:
        env["TTS_API_URL"] = configured

    uvicorn = tmp_path / "uvicorn"
    uvicorn.write_text('printf "%s" "$TTS_API_URL"\n', encoding="utf-8")
    uvicorn.chmod(0o755)
    command = [arg.replace("$$", "$") for arg in services["backend"]["command"]]
    result = subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=5)
    assert result.stdout == expected
