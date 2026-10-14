from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import requests

from services.llama_server import BACKEND_DIR, ManagedServer, find_server_exe, health_ok, port_of
from services.reply_header import TAG_GRAMMAR, TAG_PREFIX, ReplyTag, parse_tag, tag_messages

DEFAULT_TAGGER_URL = "http://127.0.0.1:8092"
DEFAULT_TAGGER_GGUF = "models/gemma4_base_Q4_K_M.gguf"
TAG_MAX_TOKENS = 24
WARMUP_TIMEOUT_S = 60.0


class TaggerServiceError(Exception):
    pass


@dataclass(frozen=True)
class TaggerConfig:
    enabled: bool
    server_url: str
    gguf_path: str
    ctx_size: int
    n_gpu_layers: int
    cache_type: str
    timeout_s: float
    autostart: bool
    lora_scale: Optional[float] = None


def load_tagger_config(env: Dict[str, str]) -> TaggerConfig:
    return TaggerConfig(
        enabled=env.get("TAGGER_ENABLED", "false").strip().lower() == "true",
        server_url=env.get("TAGGER_SERVER_URL", DEFAULT_TAGGER_URL).strip() or DEFAULT_TAGGER_URL,
        gguf_path=env.get("TAGGER_GGUF_PATH", DEFAULT_TAGGER_GGUF).strip() or DEFAULT_TAGGER_GGUF,
        ctx_size=int(env.get("TAGGER_CTX_SIZE", "1024") or 1024),
        n_gpu_layers=int(env.get("TAGGER_NGL", "0") or 0),
        cache_type=env.get("TAGGER_CACHE_TYPE", "").strip(),
        timeout_s=float(env.get("TAGGER_TIMEOUT_S", "4") or 4),
        autostart=env.get("TAGGER_AUTOSTART", "true").strip().lower() == "true",
        lora_scale=float(env["TAGGER_LORA_SCALE"]) if env.get("TAGGER_LORA_SCALE", "").strip() else None,
    )


def tag_payload(
    user_message: str, reply: str, situation: str = "", lora_scale: Optional[float] = None
) -> Dict:
    payload = {
        "messages": tag_messages(user_message, reply, situation)
        + [{"role": "assistant", "content": TAG_PREFIX}],
        "max_tokens": TAG_MAX_TOKENS,
        "temperature": 0,
        "grammar": TAG_GRAMMAR,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if lora_scale is not None:
        payload["lora"] = [{"id": 0, "scale": lora_scale}]
    return payload


def server_command(exe: Path, gguf: Path, config: TaggerConfig) -> List[str]:
    cmd = [
        str(exe),
        "-m", str(gguf),
        "--host", "127.0.0.1",
        "--port", port_of(config.server_url),
        "-ngl", str(config.n_gpu_layers),
        "-c", str(config.ctx_size),
        "--parallel", "1",
        "--no-webui",
    ]
    if config.n_gpu_layers <= 0:
        cmd += ["--device", "none"]
    if config.cache_type:
        cmd += ["-ctk", config.cache_type, "-ctv", config.cache_type]
    return cmd


class TaggerService:
    def __init__(self, config: TaggerConfig, startup_timeout: float = 120.0):
        self.config = config
        self.server_url = config.server_url.rstrip("/")
        p = Path(config.gguf_path)
        self.gguf_path = p if p.is_absolute() else BACKEND_DIR / p
        self.startup_timeout = startup_timeout
        self._server = ManagedServer(self.server_url)

        if not health_ok(self.server_url):
            if config.autostart:
                self._start_server()
            else:
                raise TaggerServiceError(f"태거 서버 미기동: {self.server_url}")

    def _start_server(self) -> None:
        exe = find_server_exe()
        if exe is None:
            raise TaggerServiceError("llama-server 실행파일을 찾을 수 없습니다")
        if not self.gguf_path.exists():
            raise TaggerServiceError(f"태거 GGUF가 없습니다: {self.gguf_path}")

        cmd = server_command(exe, self.gguf_path, self.config)
        print(f"🚀 태거 서버 기동 중: {self.gguf_path.name} (port {port_of(self.server_url)}, -c {self.config.ctx_size})")
        log_path = BACKEND_DIR / "tagger_server.log"
        self._server.start(
            cmd,
            log_path,
            self.startup_timeout,
            on_exit=lambda code: TaggerServiceError(f"태거 서버 종료됨 (exit {code}). 로그: {log_path}"),
            on_timeout=lambda: TaggerServiceError("태거 서버 기동 타임아웃"),
        )
        print(f"✅ 태거 서버 준비 완료: {self.server_url}")

    def tag(
        self, user_message: str, reply: str, situation: str = "", timeout: Optional[float] = None
    ) -> ReplyTag:
        try:
            r = requests.post(
                f"{self.server_url}/v1/chat/completions",
                json=tag_payload(user_message, reply, situation, self.config.lora_scale),
                timeout=timeout or self.config.timeout_s,
            )
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            raise TaggerServiceError(f"태깅 요청 실패: {e}") from e
        tag = parse_tag(content)
        if tag is None:
            raise TaggerServiceError(f"태그 형식 오류: {content!r}")
        return tag

    def warm_up(self) -> None:
        try:
            self.tag("", "응", timeout=WARMUP_TIMEOUT_S)
        except TaggerServiceError:
            self._server.stop()
            raise

    def unload(self) -> None:
        self._server.stop()


_tagger_service: Optional[TaggerService] = None
_tagger_lock = threading.Lock()


def get_tagger_service() -> Optional[TaggerService]:
    global _tagger_service
    with _tagger_lock:
        if _tagger_service is None:
            config = load_tagger_config(dict(os.environ))
            if not config.enabled:
                return None
            service = TaggerService(config)
            service.warm_up()
            _tagger_service = service
        return _tagger_service


def unload_tagger_service() -> None:
    global _tagger_service
    with _tagger_lock:
        service, _tagger_service = _tagger_service, None
    if service is not None:
        service.unload()
