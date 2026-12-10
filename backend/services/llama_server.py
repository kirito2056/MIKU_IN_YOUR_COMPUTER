from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable, IO, List, Optional
from urllib.parse import urlsplit

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent


def find_server_exe() -> Optional[Path]:
    local = PROJECT_ROOT / "llama.cpp" / "release-cuda" / "llama-server.exe"
    if local.exists():
        return local
    on_path = shutil.which("llama-server")
    return Path(on_path) if on_path else None


def _health_status(server_url: str) -> Optional[int]:
    try:
        r = requests.get(f"{server_url}/health", timeout=2)
        return r.status_code
    except requests.RequestException:
        return None


def health_ok(server_url: str) -> bool:
    return _health_status(server_url) == 200


def port_of(server_url: str) -> str:
    url = urlsplit(server_url)
    port = url.port
    return str(port if port is not None else (443 if url.scheme == "https" else 80))


class ManagedServer:
    def __init__(self, server_url: str):
        self.server_url = server_url
        self._proc: Optional[subprocess.Popen] = None
        self._log_file: Optional[IO[str]] = None

    def start(
        self,
        cmd: List[str],
        log_path: Path,
        timeout: float,
        on_exit: Callable[[int], Exception],
        on_timeout: Callable[[], Exception],
    ) -> None:
        try:
            status = _health_status(self.server_url)
            if status == 200:
                return
            if status != 503:
                url = urlsplit(self.server_url)
                if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
                    raise ValueError(f"로컬 자동 기동을 지원하지 않는 서버 주소: {self.server_url}")
                self._log_file = open(log_path, "a", encoding="utf-8")
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    cwd=str(PROJECT_ROOT),
                )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if self._proc is not None:
                    returncode = self._proc.poll()
                    if returncode is not None:
                        raise on_exit(returncode)
                if health_ok(self.server_url):
                    return
                time.sleep(0.5)
            raise on_timeout()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> bool:
        terminated = False
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            terminated = True
        self._proc = None
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None
        return terminated
