import io
import json
import urllib.error
from http.client import HTTPResponse
from unittest.mock import MagicMock

import pytest

from services import tts_service


class MemorySocket:
    def __init__(self, data):
        self.data = io.BytesIO(data)

    def makefile(self, mode):
        return self.data


def audio_response(body, content_length=None):
    headers = b"HTTP/1.1 200 OK\r\nContent-Type: audio/ogg\r\n"
    if content_length is not None:
        headers += f"Content-Length: {content_length}\r\n".encode("ascii")
    response = HTTPResponse(MemorySocket(headers + b"\r\n" + body))
    response.begin()
    return response


@pytest.fixture
def service(tmp_path):
    wav = tmp_path / "reference.wav"
    wav.write_bytes(b"RIFF")
    return tts_service.TTSService(
        ref_wav_path=str(wav), prompt_text="reference transcript", chunk_size=3
    )


def test_truncated_content_length_raises(service, monkeypatch):
    response = audio_response(b"OggSshort", content_length=20)
    monkeypatch.setattr(tts_service.urllib.request, "urlopen", lambda *a, **k: response)

    with pytest.raises(tts_service.TTSServiceError):
        service.synthesize("hello")


@pytest.mark.parametrize("content_length", [None, 12])
def test_complete_audio_with_small_reads(service, monkeypatch, content_length):
    body = b"OggScomplete"
    response = audio_response(body, content_length)
    monkeypatch.setattr(tts_service.urllib.request, "urlopen", lambda *a, **k: response)

    assert b"".join(service.synthesize_stream("hello")) == body


def test_dialogue_and_reference_path_are_sent_in_post_body(service, monkeypatch):
    requests = []

    def urlopen(request, **kwargs):
        requests.append(request)
        return audio_response(b"OggS", 4)

    monkeypatch.setattr(tts_service.urllib.request, "urlopen", urlopen)

    assert service.synthesize("비밀 대화") == b"OggS"
    request = requests[0]
    assert request.get_method() == "POST"
    assert request.full_url == service.base_url + "/"
    assert request.get_header("Content-type") == "application/json"
    assert json.loads(request.data.decode("utf-8")) == {
        "text": "비밀 대화",
        "text_language": service.text_language,
        "refer_wav_path": service.ref_wav_path,
        "prompt_text": "reference transcript",
        "prompt_language": "ja",
    }


@pytest.mark.parametrize("timeout", ["", "invalid", "nan", "inf", "-1", "0"])
def test_invalid_timeout_falls_back(monkeypatch, timeout):
    monkeypatch.setenv("TTS_TIMEOUT", timeout)

    assert tts_service.TTSService.from_env().timeout == 120.0


def test_timeout_override(monkeypatch):
    monkeypatch.setenv("TTS_TIMEOUT", "37.5")

    assert tts_service.TTSService.from_env().timeout == 37.5


@pytest.mark.parametrize(
    ("status", "reachable"),
    [
        (200, True), (204, True), (400, True), (401, False),
        (403, False), (404, False), (422, False), (500, False),
    ],
)
def test_reachability_accepts_only_success_and_expected_missing_parameters(
    monkeypatch, status, reachable
):
    def open_response(*args, **kwargs):
        if status >= 400:
            raise urllib.error.HTTPError("http://tts/", status, "failure", {}, io.BytesIO())
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = status
        return response

    monkeypatch.setattr(tts_service.urllib.request, "urlopen", open_response)

    assert tts_service.TTSService().check_api_reachable() is reachable


@pytest.mark.parametrize("http_error", [False, True])
def test_error_body_read_is_bounded(service, monkeypatch, http_error):
    body = io.BytesIO(("오" * 100000).encode("utf-8"))
    reads = []

    def read_bounded(size=-1):
        reads.append(size)
        assert 0 < size <= 1200
        return body.read(size)

    def open_error(*args, **kwargs):
        if http_error:
            error = urllib.error.HTTPError("http://tts/", 503, "unavailable", {}, body)
            error.read = read_bounded
            raise error
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = 503
        response.read.side_effect = read_bounded
        return response

    monkeypatch.setattr(tts_service.urllib.request, "urlopen", open_error)

    with pytest.raises(tts_service.TTSServiceError, match="503") as exc:
        service.synthesize("hello")

    assert len(reads) == 1
    assert str(exc.value).endswith(": " + "오" * 300)


def test_connection_error_points_to_v3_server(service, monkeypatch):
    def connection_failure(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(tts_service.urllib.request, "urlopen", connection_failure)

    with pytest.raises(tts_service.TTSServiceError, match="sovits_v3_api.py"):
        service.synthesize("hello")
