from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import List, Optional

import requests

from services.llama_server import BACKEND_DIR, ManagedServer, find_server_exe, health_ok, port_of

DEFAULT_EMBED_URL = "http://127.0.0.1:8091"
DEFAULT_EMBED_GGUF = "models/embeddinggemma/embeddinggemma-300M-Q8_0.gguf"

QUERY_PREFIX = "task: search result | query: "
DOC_PREFIX = "title: none | text: "
CLASSIFY_PREFIX = "task: classification | query: "

EMBEDDING_DIM = 768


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
        self._server = ManagedServer(self.server_url)

        if not health_ok(self.server_url):
            if autostart:
                self._start_server()
            else:
                raise EmbeddingServiceError(f"임베딩 서버 미기동: {self.server_url}")
        try:
            self._embed_raw(["dimension probe"])
        except EmbeddingServiceError:
            self._server.stop()
            raise

    def _start_server(self) -> None:
        server_exe = os.getenv("LLAMA_SERVER_EXE")
        exe = Path(server_exe) if server_exe else find_server_exe()
        if exe is None or not exe.exists():
            raise EmbeddingServiceError("llama-server 실행파일을 찾을 수 없습니다")
        if not self.gguf_path.exists():
            raise EmbeddingServiceError(f"임베딩 GGUF가 없습니다: {self.gguf_path}")

        port = port_of(self.server_url)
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
        self._server.start(
            cmd,
            log_path,
            self.startup_timeout,
            on_exit=lambda code: EmbeddingServiceError(
                f"임베딩 서버 종료됨 (exit {code}). 로그: {log_path}"
            ),
            on_timeout=lambda: EmbeddingServiceError("임베딩 서버 기동 타임아웃"),
        )
        print(f"✅ 임베딩 서버 준비 완료: {self.server_url}")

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
        vectors = [d["embedding"] for d in sorted(data, key=lambda d: d.get("index", 0))]
        if len(vectors) != len(texts):
            raise EmbeddingServiceError(f"임베딩 개수 불일치: 요청 {len(texts)}개, 응답 {len(vectors)}개")
        for v in vectors:
            if len(v) != EMBEDDING_DIM:
                raise EmbeddingServiceError(
                    f"임베딩 차원 불일치: {len(v)} (DB는 vector({EMBEDDING_DIM})). EMBED_GGUF_PATH 모델 확인"
                )
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._embed_raw([QUERY_PREFIX + text])[0]

    def embed_document(self, text: str) -> List[float]:
        return self._embed_raw([DOC_PREFIX + text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed_raw([DOC_PREFIX + t for t in texts])

    def embed_classify(self, texts: List[str]) -> List[List[float]]:
        return self._embed_raw([CLASSIFY_PREFIX + t for t in texts])

    def unload(self) -> None:
        self._server.stop()


_embedding_service: Optional[EmbeddingService] = None
_embedding_lock = threading.Lock()


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    with _embedding_lock:
        if _embedding_service is None:
            _embedding_service = EmbeddingService(
                server_url=os.getenv("EMBED_SERVER_URL", DEFAULT_EMBED_URL),
                gguf_path=os.getenv("EMBED_GGUF_PATH", DEFAULT_EMBED_GGUF),
            )
        return _embedding_service


def unload_embedding_service() -> None:
    global _embedding_service
    with _embedding_lock:
        service, _embedding_service = _embedding_service, None
    if service is not None:
        service.unload()
