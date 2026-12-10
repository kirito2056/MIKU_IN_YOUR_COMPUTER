from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator, List, Dict, Optional, Tuple

import requests

from services.idle_service import PROACTIVE_HEADER
from services.llama_server import BACKEND_DIR, ManagedServer, find_server_exe, health_ok, port_of
from services.persona import MIKU_SYSTEM_PROMPT

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
DEFAULT_GGUF_PATH = "models/miku_gemma4_v6_Q4_K_M.gguf"
PARSE_FAILURE_MARKER = "does not match the expected"
PARSE_FAILURE_RETRIES = 2
NO_THINKING = {"enable_thinking": False}
FULL_LORA = [{"id": 0, "scale": 1.0}]
TOKEN_COUNT_TIMEOUT_S = 10
MESSAGE_OVERHEAD_TOKENS = 128


class LlamaCppServiceError(Exception):
    pass


class ContextLimitError(LlamaCppServiceError):
    pass


class LlamaCppService:
    def __init__(
        self,
        server_url: str = DEFAULT_SERVER_URL,
        gguf_path: str = DEFAULT_GGUF_PATH,
        lora_path: Optional[str] = None,
        server_exe: Optional[str] = None,
        ctx_size: int = 4096,
        n_parallel: int = 2,
        n_gpu_layers: int = 99,
        autostart: bool = True,
        startup_timeout: float = 120.0,
    ):
        self.server_url = server_url.rstrip("/")
        self.gguf_path = self._resolve_path(gguf_path)
        self.lora_path = self._resolve_path(lora_path) if lora_path else None
        self.server_exe = Path(server_exe) if server_exe else find_server_exe()
        self.ctx_size = ctx_size
        self.n_parallel = max(1, n_parallel)
        self.n_gpu_layers = n_gpu_layers
        self.startup_timeout = startup_timeout
        self._server = ManagedServer(self.server_url)
        self._is_loaded = False

        if health_ok(self.server_url):
            print(
                f"✅ 이미 떠 있는 llama-server에 연결됨: {self.server_url} "
                "(이 백엔드가 띄운 프로세스가 아니라 종료 시 정리하지 않음. "
                "이전 실행이 남긴 프로세스라면 직접 종료할 것)"
            )
            self._is_loaded = True
        elif autostart:
            try:
                self._start_server()
            except BaseException:
                self._server.stop()
                raise

    @staticmethod
    def _resolve_path(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else BACKEND_DIR / p

    def _start_server(self) -> None:
        if self.server_exe is None or not self.server_exe.exists():
            raise LlamaCppServiceError(
                "llama-server 실행파일을 찾을 수 없습니다 (LLAMA_SERVER_EXE env 또는 PATH 확인)"
            )
        if not self.gguf_path.exists():
            raise LlamaCppServiceError(f"GGUF 모델이 없습니다: {self.gguf_path}")
        if self.lora_path is not None and not self.lora_path.exists():
            raise LlamaCppServiceError(f"LoRA GGUF가 없습니다: {self.lora_path}")

        port = port_of(self.server_url)
        cmd = [
            str(self.server_exe),
            "-m", str(self.gguf_path),
            "--host", "127.0.0.1",
            "--port", port,
            "-ngl", str(self.n_gpu_layers),
            "-c", str(self.ctx_size * self.n_parallel),
            "--parallel", str(self.n_parallel),
            "--no-webui",
        ]
        if self.lora_path is not None:
            cmd += ["--lora", str(self.lora_path)]
        lora_note = f" + LoRA {self.lora_path.name}" if self.lora_path is not None else ""
        print(f"🚀 llama-server 기동 중: {self.gguf_path.name}{lora_note} (port {port})")
        log_path = BACKEND_DIR / "llama_server.log"
        self._server.start(
            cmd,
            log_path,
            self.startup_timeout,
            on_exit=lambda code: LlamaCppServiceError(
                f"llama-server가 종료됨 (exit {code}). 로그: {log_path}"
            ),
            on_timeout=lambda: LlamaCppServiceError(
                f"llama-server 기동 타임아웃 ({self.startup_timeout}s)"
            ),
        )
        self._is_loaded = True
        print(f"✅ llama-server 준비 완료: {self.server_url}")

    @staticmethod
    def _build_messages(user_message: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

    def _slot_context_size(self) -> int:
        try:
            r = requests.get(f"{self.server_url}/props", timeout=TOKEN_COUNT_TIMEOUT_S)
            r.raise_for_status()
            n_ctx = int(r.json()["default_generation_settings"]["n_ctx"])
        except (requests.RequestException, KeyError, TypeError, ValueError):
            return self.ctx_size
        return n_ctx if n_ctx > 0 else self.ctx_size

    def _prompt_tokens(
        self, messages: List[Dict[str, str]], chat_template_kwargs: Optional[Dict] = None
    ) -> int:
        rendered = requests.post(
            f"{self.server_url}/apply-template",
            json={
                "messages": messages,
                "add_generation_prompt": True,
                "chat_template_kwargs": NO_THINKING if chat_template_kwargs is None else chat_template_kwargs,
            },
            timeout=TOKEN_COUNT_TIMEOUT_S,
        )
        rendered.raise_for_status()
        prompt = rendered.json()["prompt"]
        if not isinstance(prompt, str):
            raise ValueError("잘못된 채팅 템플릿 응답")
        r = requests.post(
            f"{self.server_url}/tokenize",
            json={"content": prompt, "add_special": True, "parse_special": True},
            timeout=TOKEN_COUNT_TIMEOUT_S,
        )
        r.raise_for_status()
        return len(r.json()["tokens"])

    def _fit_context(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        chat_template_kwargs: Optional[Dict] = None,
    ) -> Tuple[List[Dict[str, str]], int]:
        remote_count_available = True

        def count(candidate: List[Dict[str, str]]) -> int:
            nonlocal remote_count_available
            if remote_count_available:
                try:
                    return self._prompt_tokens(candidate, chat_template_kwargs)
                except (requests.RequestException, KeyError, TypeError, ValueError):
                    remote_count_available = False
            return sum(len(m["content"].encode("utf-8")) for m in candidate) + (
                MESSAGE_OVERHEAD_TOKENS * (len(candidate) + 1)
            )

        head = 1 if messages and messages[0].get("role") == "system" else 0
        fitted = list(messages)
        context_size = self._slot_context_size()
        budget = context_size - max_new_tokens
        prompt_tokens = count(fitted)
        while prompt_tokens > budget:
            if len(fitted) - head > 1:
                remove = 1
                if (
                    fitted[head]["role"] == "user"
                    and len(fitted) - head > 2
                    and fitted[head + 1]["role"] == "assistant"
                ):
                    remove = 2
                fitted = fitted[:head] + fitted[head + remove:]
            elif head and fitted[0]["content"].startswith(MIKU_SYSTEM_PROMPT):
                system = fitted[0]["content"]
                blocks = system[len(MIKU_SYSTEM_PROMPT):].split("\n\n")
                removable = [i for i, block in enumerate(blocks) if block and not block.startswith(PROACTIVE_HEADER)]
                if not removable:
                    break
                del blocks[removable[-1]]
                suffix = "\n\n".join(blocks)
                if suffix and not suffix.startswith("\n"):
                    suffix = "\n\n" + suffix
                fitted[0] = {**fitted[0], "content": MIKU_SYSTEM_PROMPT + suffix}
            else:
                break
            prompt_tokens = count(fitted)
        available = context_size - prompt_tokens
        if available < 1:
            raise ContextLimitError("이번 발화가 모델의 컨텍스트 한도를 초과합니다. 발화를 줄여 주세요.")
        return fitted, min(max_new_tokens, available)

    def chat_messages(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        response_format: Optional[Dict] = None,
        chat_template_kwargs: Optional[Dict] = None,
        grammar: Optional[str] = None,
        **kwargs,
    ) -> str:
        fitted, output_tokens = self._fit_context(messages, max_new_tokens, chat_template_kwargs)
        payload = {
            "messages": fitted,
            "max_tokens": output_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if grammar is not None:
            payload["grammar"] = grammar
        if self.lora_path is not None:
            payload["lora"] = FULL_LORA
        payload["chat_template_kwargs"] = (
            NO_THINKING if chat_template_kwargs is None else chat_template_kwargs
        )
        for attempt in range(PARSE_FAILURE_RETRIES + 1):
            try:
                r = requests.post(
                    f"{self.server_url}/v1/chat/completions",
                    json=payload,
                    timeout=300,
                )
                if (
                    r.status_code == 500
                    and PARSE_FAILURE_MARKER in r.text
                    and attempt < PARSE_FAILURE_RETRIES
                ):
                    continue
                r.raise_for_status()
            except requests.RequestException as e:
                raise LlamaCppServiceError(f"llama-server 요청 실패: {e}") from e
            return r.json()["choices"][0]["message"]["content"].strip()

    def chat(
        self,
        user_message: str,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> str:
        return self.chat_messages(
            self._build_messages(user_message),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def chat_messages_stream(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        chat_template_kwargs: Optional[Dict] = None,
        **kwargs,
    ) -> Iterator[str]:
        fitted, output_tokens = self._fit_context(messages, max_new_tokens, chat_template_kwargs)
        payload = {
            "messages": fitted,
            "max_tokens": output_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
            "chat_template_kwargs": (
                NO_THINKING if chat_template_kwargs is None else chat_template_kwargs
            ),
        }
        if self.lora_path is not None:
            payload["lora"] = FULL_LORA
        for attempt in range(PARSE_FAILURE_RETRIES + 1):
            yielded = False
            error = None
            try:
                with requests.post(
                    f"{self.server_url}/v1/chat/completions",
                    json=payload,
                    stream=True,
                    timeout=300,
                ) as r:
                    if r.status_code == 500 and PARSE_FAILURE_MARKER in r.text:
                        error = r.text
                    else:
                        r.raise_for_status()
                        for raw in r.iter_lines():
                            line = raw.decode("utf-8") if raw else ""
                            if not line.startswith("data: "):
                                continue
                            data = line[len("data: "):]
                            if data == "[DONE]":
                                break
                            event = json.loads(data)
                            if "error" in event:
                                error = json.dumps(event["error"], ensure_ascii=False)
                                break
                            content = event["choices"][0].get("delta", {}).get("content")
                            if content:
                                yielded = True
                                yield content
            except requests.RequestException as e:
                raise LlamaCppServiceError(f"llama-server 스트리밍 실패: {e}") from e
            if error is not None and yielded:
                print(f"⚠️ 스트리밍 종료 시 서버 에러 (전송된 응답은 유지): {error}")
            if error is None or yielded:
                return
            if PARSE_FAILURE_MARKER not in error or attempt == PARSE_FAILURE_RETRIES:
                raise LlamaCppServiceError(f"llama-server 스트리밍 실패: {error}")

    def chat_stream(
        self,
        user_message: str,
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs,
    ) -> Iterator[str]:
        yield from self.chat_messages_stream(
            self._build_messages(user_message),
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def is_available(self) -> bool:
        return self._is_loaded and health_ok(self.server_url)

    def unload_model(self) -> None:
        if self._server.stop():
            print("✅ llama-server 종료 완료")
        self._is_loaded = False


_llamacpp_service: Optional[LlamaCppService] = None


def get_llamacpp_service(**kwargs) -> LlamaCppService:
    global _llamacpp_service
    if _llamacpp_service is None:
        _llamacpp_service = LlamaCppService(
            server_url=os.getenv("LLAMA_SERVER_URL", DEFAULT_SERVER_URL),
            gguf_path=os.getenv("LLAMA_GGUF_PATH", DEFAULT_GGUF_PATH),
            lora_path=os.getenv("LLAMA_LORA_PATH", "").strip() or None,
            server_exe=os.getenv("LLAMA_SERVER_EXE") or None,
            ctx_size=int(os.getenv("LLAMA_CTX_SIZE", "4096")),
            n_parallel=int(os.getenv("LLAMA_PARALLEL", "2")),
            n_gpu_layers=int(os.getenv("LLAMA_NGL", "99")),
            **{
                "autostart": os.getenv("LLAMA_AUTOSTART", "true").lower() == "true",
                **kwargs,
            },
        )
    return _llamacpp_service
