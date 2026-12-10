from __future__ import annotations

import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VOICE_ROOT = PROJECT_ROOT / "voice" / "datasets"
SLICED_LIST = VOICE_ROOT / "asr" / "sliced.list"
HEALTH_CACHE_TTL_S = 5.0


class TTSServiceError(Exception):
    pass


@dataclass(frozen=True)
class VoiceRef:
    wav_path: str
    prompt_text: str
    prompt_language: str


def resolve_project_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_default_ref() -> Tuple[Optional[str], Optional[str]]:
    try:
        if not SLICED_LIST.exists():
            return None, None
        with open(SLICED_LIST, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or "|" not in line:
                    continue
                parts = line.split("|", 3)
                path = resolve_project_path(parts[0].strip())
                text = parts[3].strip() if len(parts) > 3 else ""
                if path.exists():
                    return str(path), text
    except (OSError, UnicodeDecodeError) as e:
        print(f"⚠️ TTS 기본 참조 목록을 읽지 못함 ({SLICED_LIST}): {e}")
    return None, None


class TTSService:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9880",
        ref_wav_path: Optional[str] = None,
        prompt_text: Optional[str] = None,
        text_language: str = "ko",
        prompt_language: str = "ja",
        timeout: float = 120.0,
        chunk_size: int = 8192,
    ):
        self.base_url = base_url.rstrip("/")
        self.ref_wav_path = ref_wav_path
        self.prompt_text = prompt_text
        self.text_language = text_language
        self.prompt_language = prompt_language
        self.timeout = timeout
        self.chunk_size = chunk_size
        self._health_cache: Optional[Tuple[float, dict]] = None

    @classmethod
    def from_env(cls) -> "TTSService":
        return cls(
            base_url=os.getenv("TTS_API_URL", "http://127.0.0.1:9880"),
            ref_wav_path=os.getenv("TTS_REF_WAV_PATH") or None,
            prompt_text=os.getenv("TTS_PROMPT_TEXT") or None,
            text_language=os.getenv("TTS_TEXT_LANGUAGE", "ko"),
            prompt_language=os.getenv("TTS_PROMPT_LANGUAGE", "ja"),
            timeout=float(os.getenv("TTS_TIMEOUT", "120")),
        )

    def resolve_ref(self) -> Tuple[str, str]:
        ref_path = str(resolve_project_path(self.ref_wav_path)) if self.ref_wav_path else ""
        prompt_text = self.prompt_text or ""
        if not ref_path or not prompt_text:
            default_path, default_text = get_default_ref()
            ref_path = ref_path or (default_path or "")
            prompt_text = prompt_text or (default_text or "")
        if not ref_path:
            raise TTSServiceError(
                "참조 음원이 없습니다. TTS_REF_WAV_PATH 또는 voice/datasets/asr/sliced.list 확인"
            )
        return ref_path, prompt_text

    def is_configured(self) -> bool:
        try:
            self.resolve_ref()
            return True
        except TTSServiceError:
            return False

    def build_request_url(self, text: str, ref: Optional[VoiceRef] = None) -> str:
        if ref is not None:
            ref_path, prompt_text, prompt_language = ref.wav_path, ref.prompt_text, ref.prompt_language
        else:
            ref_path, prompt_text = self.resolve_ref()
            prompt_language = self.prompt_language
        params = {
            "text": text,
            "text_language": self.text_language,
            "refer_wav_path": ref_path,
            "prompt_text": prompt_text,
            "prompt_language": prompt_language,
        }
        return f"{self.base_url}/?{urllib.parse.urlencode(params)}"

    def check_api_reachable(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url + "/")
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status < 500
        except urllib.error.HTTPError as e:
            return e.code < 500
        except Exception:
            return False

    def health_status(self) -> dict:
        cached = self._health_cache
        if cached is not None and time.monotonic() - cached[0] < HEALTH_CACHE_TTL_S:
            return dict(cached[1])
        try:
            ref_path, _ = self.resolve_ref()
        except TTSServiceError:
            ref_path = None
        ref_ok = ref_path is not None
        api_ok = self.check_api_reachable() if ref_ok else False
        status = {
            "configured": ref_ok,
            "api_reachable": api_ok,
            "ready": ref_ok and api_ok,
            "api_url": self.base_url,
            "ref_wav": ref_path,
        }
        self._health_cache = (time.monotonic(), status)
        return dict(status)

    def synthesize_stream(self, text: str, ref: Optional[VoiceRef] = None) -> Iterator[bytes]:
        text = text.strip()
        if not text:
            raise TTSServiceError("합성할 텍스트가 비어 있습니다.")

        url = self.build_request_url(text, ref)
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise TTSServiceError(f"TTS API 오류 {resp.status}: {body[:300]}")
                while True:
                    chunk = resp.read(self.chunk_size)
                    if not chunk:
                        break
                    yield chunk
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
            raise TTSServiceError(f"TTS HTTP 오류 {e.code}: {body[:300]}") from e
        except TTSServiceError:
            raise
        except Exception as e:
            raise TTSServiceError(
                f"TTS API 연결 실패 ({self.base_url}). api.py 서버 실행 여부 확인."
            ) from e

    def synthesize(self, text: str, ref: Optional[VoiceRef] = None) -> bytes:
        return b"".join(self.synthesize_stream(text, ref))


_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService.from_env()
    return _tts_service
