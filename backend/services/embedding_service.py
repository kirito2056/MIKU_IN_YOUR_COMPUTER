from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent

DEFAULT_EMBED_URL = "http://127.0.0.1:8091"
DEFAULT_EMBED_GGUF = "models/embeddinggemma/embeddinggemma-300M-Q8_0.gguf"

QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "

EMBEDDING_DIM = 768


def _find_server_exe() -> Optional[Path]:
    local = PROJECT_ROOT / "llama.cpp" / "release-cuda" / "llama-server.exe"
    if local.exists():
        return local
    on_path = shutil.which("llama-server")
    return Path(on_path) if on_path else None


class EmbeddingServiceError(Exception):
    pass


class EmbeddingService:
    def __init__(
        self,
        server_url: str = DEFAULT_EMBED_URL,
        gguf_path: str = DEFAULT_EMBED_GGUF,
        autostart: bool = True,
        startup_timeout: float = 60.0,
    ):
        self.server_url = server_url.rstrip("/")
        p = Path(gguf_path)
        self.gguf_path = p if p.is_absolute() else BACKEND_DIR / p
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen] = None

        if not self._health_ok():
            if autostart:
                self._start_server()
            else:
                raise EmbeddingServiceError(f"임베딩 서버 미기동: {self.server_url}")

    def _health_ok(self) -> bool:
        try:
            r = requests.get(f"{self.server_url}/health", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def _start_server(self) -> None:
        exe = _find_server_exe()
        if exe is None:
            raise EmbeddingServiceError("llama-server 실행파일을 찾을 수 없습니다")
        if not self.gguf_path.exists():
            raise EmbeddingServiceError(f"임베딩 GGUF가 없습니다: {self.gguf_path}")

        port = self.server_url.rsplit(":", 1)[-1]
        cmd = [
            str(exe),
            "-m", str(self.gguf_path),
            "--embedding",
            "--host", "127.0.0.1",
            "--port", port,
            "-ngl", "99",
            "--no-webui",
        ]
        print(f"🚀 임베딩 서버 기동 중: {self.gguf_path.name} (port {port})")
        log_path = BACKEND_DIR / "embed_server.log"
        self._log_file = open(log_path, "a", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd, stdout=self._log_file, stderr=subprocess.STDOUT, cwd=str(PROJECT_ROOT)
        )
        deadline = time.time() + self.startup_timeout
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise EmbeddingServiceError(
                    f"임베딩 서버 종료됨 (exit {self._proc.returncode}). 로그: {log_path}"
                )
            if self._health_ok():
                print(f"✅ 임베딩 서버 준비 완료: {self.server_url}")
                return
            time.sleep(0.5)
        raise EmbeddingServiceError("임베딩 서버 기동 타임아웃")

    def _embed_raw(self, texts: List[str]) -> List[List[float]]:
        try:
            r = requests.post(
                f"{self.server_url}/v1/embeddings",
                json={"input": texts},
                timeout=30,
            )
            r.raise_for_status()
            data = r.json()["data"]
        except requests.RequestException as e:
            raise EmbeddingServiceError(f"임베딩 요청 실패: {e}") from e
        return [d["embedding"] for d in sorted(data, key=lambda d: d.get("index", 0))]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_raw([QUERY_PREFIX + text])[0]

    def embed_document(self, text: str) -> List[float]:
        return self._embed_raw([DOC_PREFIX + text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed_raw([DOC_PREFIX + t for t in texts])

    def unload(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(
            server_url=os.getenv("EMBED_SERVER_URL", DEFAULT_EMBED_URL),
            gguf_path=os.getenv("EMBED_GGUF_PATH", DEFAULT_EMBED_GGUF),
        )
    return _embedding_service
