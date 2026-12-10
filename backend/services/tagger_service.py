from __future__ import annotations

import math
import os
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from services.llama_server import BACKEND_DIR, ManagedServer, find_server_exe, port_of
from services.reply_header import TAG_GRAMMAR, TAG_PREFIX, TAG_PROMPT, ReplyTag, parse_tag, tag_messages

DEFAULT_TAGGER_URL = "http://127.0.0.1:8092"
DEFAULT_TAGGER_GGUF = "models/gemma4_base_Q4_K_M.gguf"
TAG_MAX_TOKENS = 24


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
    server_exe: Optional[str] = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("TAGGER_TIMEOUT_S는 유한한 양수여야 합니다")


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
        server_exe=env.get("LLAMA_SERVER_EXE") or None,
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
    if config.n_gpu_layers == 0:
        cmd += ["--device", "none"]
    if config.cache_type:
        cmd += ["-ctk", config.cache_type, "-ctv", config.cache_type]
    return cmd


def health_ok(server_url: str, startup_timeout: float = 120.0) -> bool:
    def status(timeout: float) -> Optional[int]:
        try:
            return requests.get(f"{server_url}/health", timeout=timeout).status_code
        except requests.RequestException:
            return None

    code = status(2.0)
    if code != 503:
        return code == 200
    deadline = time.monotonic() + startup_timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if status(min(2.0, remaining)) == 200:
            return True
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    raise TaggerServiceError("태거 서버 준비 대기 타임아웃")


class TaggerService:
    def __init__(self, config: TaggerConfig, startup_timeout: float = 120.0):
        self.config = config
        self.server_url = config.server_url.rstrip("/")
        p = Path(config.gguf_path)
        self.gguf_path = p if p.is_absolute() else BACKEND_DIR / p
        self.startup_timeout = startup_timeout
        self._server = ManagedServer(self.server_url)
        self._prompt_tokens = len(TAG_PROMPT)
        self._ctx_size = config.ctx_size

        if not health_ok(self.server_url, startup_timeout):
            if config.autostart:
                self._start_server()
            else:
                raise TaggerServiceError(f"태거 서버 미기동: {self.server_url}")

    def _start_server(self) -> None:
        exe = Path(self.config.server_exe) if self.config.server_exe else find_server_exe()
        if exe is None or not exe.exists():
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

    def _fit_payload(self, user_message: str, reply: str, situation: str, timeout: float) -> Tuple[Dict, float]:
        user_message = user_message.strip()
        situation = "" if user_message else situation.strip()
        payload = tag_payload(user_message, reply, situation, self.config.lora_scale)
        content = payload["messages"][1]["content"]
        byte_bound = self._prompt_tokens + len(content.encode("utf-8"))
        if byte_bound <= self._ctx_size - TAG_MAX_TOKENS and unicodedata.is_normalized("NFKC", content):
            return payload, timeout

        deadline = time.monotonic() + timeout

        def remaining_timeout() -> float:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TaggerServiceError("태깅 요청 타임아웃")
            return remaining

        if self._ctx_size == 0:
            props = requests.get(f"{self.server_url}/props", timeout=remaining_timeout())
            props.raise_for_status()
            self._ctx_size = int(props.json()["default_generation_settings"]["n_ctx"])
        input_limit = self._ctx_size - TAG_MAX_TOKENS
        while input_limit > 0:
            template = requests.post(
                f"{self.server_url}/apply-template",
                json={"messages": payload["messages"], "chat_template_kwargs": payload["chat_template_kwargs"]},
                timeout=remaining_timeout(),
            )
            template.raise_for_status()
            tokens = requests.post(
                f"{self.server_url}/tokenize",
                json={"content": template.json()["prompt"], "add_special": True, "parse_special": True},
                timeout=remaining_timeout(),
            )
            tokens.raise_for_status()
            count = len(tokens.json()["tokens"])
            if count <= input_limit:
                return payload, remaining_timeout()
            longest = max(len(user_message), len(reply), len(situation))
            if longest > 1:
                if self._prompt_tokens < input_limit:
                    limit = longest * (input_limit - self._prompt_tokens) // (count - self._prompt_tokens)
                else:
                    limit = longest // 2
                limit = max(1, limit)
                user_message, reply, situation = user_message[:limit], reply[:limit], situation[:limit]
            elif user_message or situation:
                user_message = situation = ""
            else:
                break
            payload = tag_payload(user_message, reply, situation, self.config.lora_scale)
        raise TaggerServiceError("태거 컨텍스트에 발화와 대사를 담을 공간이 없습니다")

    def tag(
        self, user_message: str, reply: str, situation: str = "", timeout: Optional[float] = None
    ) -> ReplyTag:
        timeout = self.config.timeout_s if timeout is None else timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise TaggerServiceError("태깅 제한 시간은 유한한 양수여야 합니다")
        try:
            payload, timeout = self._fit_payload(user_message, reply, situation, timeout)
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
            raise TaggerServiceError(f"태거 입력 길이 확인 실패: {e}") from e
        tag, _ = self._complete(payload, timeout)
        return tag

    def _complete(self, payload: Dict, timeout: float) -> Tuple[ReplyTag, Optional[int]]:
        try:
            r = requests.post(
                f"{self.server_url}/v1/chat/completions",
                json=payload,
                timeout=timeout,
            )
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError(f"응답 본문이 문자열이 아닙니다: {content!r}")
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
            raise TaggerServiceError(f"태깅 요청 실패: {e}") from e
        tag = parse_tag(content)
        if tag is None:
            raise TaggerServiceError(f"태그 형식 오류: {content!r}")
        usage = data.get("usage")
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        return tag, prompt_tokens if isinstance(prompt_tokens, int) else None

    def warm_up(self) -> None:
        try:
            payload = tag_payload("", "응", lora_scale=self.config.lora_scale)
            _, prompt_tokens = self._complete(payload, self.config.timeout_s)
            if prompt_tokens is not None:
                self._prompt_tokens = prompt_tokens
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
            env = dict(os.environ)
            if env.get("TAGGER_ENABLED", "false").strip().lower() != "true":
                return None
            config = load_tagger_config(env)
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
