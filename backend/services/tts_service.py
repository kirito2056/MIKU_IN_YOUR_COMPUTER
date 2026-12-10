from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VOICE_ROOT = PROJECT_ROOT / "voice" / "datasets"
SLICED_LIST = VOICE_ROOT / "asr" / "sliced.list"
HEALTH_CACHE_TTL_S = 5.0
DEFAULT_TIMEOUT_S = 120.0
ERROR_BODY_CHARS = 300


class TTSServiceError(Exception):
    pass


@dataclass(frozen=True)
class VoiceRef:
    wav_path: str
    prompt_text: str
    prompt_language: str

    def is_usable(self) -> bool:
        try:
            return bool(self.prompt_text and self.prompt_text.strip()) and Path(self.wav_path).is_file()
        except OSError:
            return False


def resolve_project_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _read_manifest_ref(prompt_language: Optional[str] = None) -> Optional[VoiceRef]:
    try:
        if not SLICED_LIST.exists():
            return None
        with open(SLICED_LIST, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split("|", 3)
                if len(parts) != 4:
                    continue
                path = resolve_project_path(parts[0].strip())
                language = prompt_language or parts[2].strip() or "ja"
                ref = VoiceRef(str(path), parts[3].strip(), language)
                if ref.is_usable():
                    return ref
    except (OSError, UnicodeError) as e:
        print(f"⚠️ TTS 기본 참조 목록을 읽지 못함 ({SLICED_LIST}): {e}")
    return None


def get_default_ref() -> Tuple[Optional[str], Optional[str]]:
    ref = _read_manifest_ref()
    return (ref.wav_path, ref.prompt_text) if ref else (None, None)


def _first_emotion_ref() -> Optional[VoiceRef]:
    from services.expression_service import load_emotions

    try:
        _, refs = load_emotions()
        return next((ref for ref in refs.values() if ref.is_usable()), None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _error_body(response) -> str:
    data = response.read(ERROR_BODY_CHARS * 4)
    return data.decode("utf-8", errors="replace")[:ERROR_BODY_CHARS]


class TTSService:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9880",
        ref_wav_path: Optional[str] = None,
        prompt_text: Optional[str] = None,
        text_language: str = "ko",
        prompt_language: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_S,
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
        try:
            timeout = float(os.getenv("TTS_TIMEOUT", str(DEFAULT_TIMEOUT_S)))
        except ValueError:
            timeout = DEFAULT_TIMEOUT_S
        return cls(
            base_url=os.getenv("TTS_API_URL", "http://127.0.0.1:9880"),
            ref_wav_path=os.getenv("TTS_REF_WAV_PATH") or None,
            prompt_text=os.getenv("TTS_PROMPT_TEXT") or None,
            text_language=os.getenv("TTS_TEXT_LANGUAGE", "ko"),
            prompt_language=os.getenv("TTS_PROMPT_LANGUAGE") or None,
            timeout=timeout if math.isfinite(timeout) and timeout > 0 else DEFAULT_TIMEOUT_S,
        )

    def _default_ref(self) -> Optional[VoiceRef]:
        if not self.ref_wav_path and not self.prompt_text:
            return _read_manifest_ref(self.prompt_language)
        if not self.ref_wav_path or not self.prompt_text:
            return None
        path = resolve_project_path(self.ref_wav_path)
        ref = VoiceRef(str(path), self.prompt_text, self.prompt_language or "ja")
        return ref if ref.is_usable() else None

    def _configured_ref(self) -> Optional[VoiceRef]:
        return self._default_ref() or _first_emotion_ref()

    def _require_ref(self, ref: Optional[VoiceRef] = None) -> VoiceRef:
        if ref is None:
            ref = self._configured_ref()
        elif not ref.is_usable():
            raise TTSServiceError("선택한 참조 음원 파일과 전사문을 확인하세요.")
        if ref is None:
            raise TTSServiceError(
                "참조 음원 파일과 전사문이 필요합니다. TTS_REF_WAV_PATH와 TTS_PROMPT_TEXT "
                "또는 voice/datasets/asr/sliced.list를 확인하세요."
            )
        return ref

    def resolve_ref(self) -> Tuple[str, str]:
        ref = self._require_ref()
        return ref.wav_path, ref.prompt_text

    def is_configured(self) -> bool:
        return self._configured_ref() is not None

    def build_request_payload(self, text: str, ref: Optional[VoiceRef] = None) -> dict:
        ref = self._require_ref(ref)
        return {
            "text": text,
            "text_language": self.text_language,
            "refer_wav_path": ref.wav_path,
            "prompt_text": ref.prompt_text,
            "prompt_language": ref.prompt_language,
        }

    def check_api_reachable(self) -> bool:
        try:
            req = urllib.request.Request(self.base_url + "/")
            with urllib.request.urlopen(req, timeout=3) as resp:
                return 200 <= resp.status < 300
        except urllib.error.HTTPError as e:
            with e:
                return e.code == 400
        except Exception:
            return False

    def health_status(self) -> dict:
        cached = self._health_cache
        if cached is not None and time.monotonic() - cached[0] < HEALTH_CACHE_TTL_S:
            return dict(cached[1])
        ref = self._configured_ref()
        ref_ok = ref is not None
        api_ok = self.check_api_reachable()
        status = {
            "configured": ref_ok,
            "api_reachable": api_ok,
            "ready": ref_ok and api_ok,
            "api_url": self.base_url,
            "ref_wav": ref.wav_path if ref else None,
        }
        self._health_cache = (time.monotonic(), status)
        return dict(status)

    def synthesize_stream(self, text: str, ref: Optional[VoiceRef] = None) -> Iterator[bytes]:
        text = text.strip()
        if not text:
            raise TTSServiceError("합성할 텍스트가 비어 있습니다.")

        body = json.dumps(self.build_request_payload(text, ref), ensure_ascii=False).encode("utf-8")
        try:
            req = urllib.request.Request(
                self.base_url + "/",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise TTSServiceError(f"TTS API 오류 {resp.status}: {_error_body(resp)}")
                length = resp.headers.get("Content-Length", "").strip()
                expected = None
                if length.isdecimal() and not resp.headers.get("Transfer-Encoding"):
                    expected = int(length)
                received = 0
                while True:
                    chunk = resp.read(self.chunk_size)
                    if not chunk:
                        break
                    received += len(chunk)
                    yield chunk
                if expected is not None and received != expected:
                    raise TTSServiceError(f"TTS 음성 수신이 불완전합니다 ({received}/{expected}바이트).")
        except urllib.error.HTTPError as e:
            with e:
                body = _error_body(e) if e.fp else str(e)[:ERROR_BODY_CHARS]
            raise TTSServiceError(f"TTS HTTP 오류 {e.code}: {body}") from e
        except TTSServiceError:
            raise
        except Exception as e:
            raise TTSServiceError(
                f"TTS API 연결 실패 ({self.base_url}). backend/scripts/sovits_v3_api.py 서버 실행 여부 확인."
            ) from e

    def synthesize(self, text: str, ref: Optional[VoiceRef] = None) -> bytes:
        return b"".join(self.synthesize_stream(text, ref))


_tts_service: Optional[TTSService] = None


def get_tts_service() -> TTSService:
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService.from_env()
    return _tts_service
