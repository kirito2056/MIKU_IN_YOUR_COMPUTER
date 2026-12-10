import io
import json
from pathlib import Path
import runpy
import sys
import time
import urllib.request
import wave

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "pjsk" / "dl_story.py"


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 600)
    return buffer.getvalue()


def run_download(tmp_path, monkeypatch, responses):
    src = tmp_path / "lines.json"
    src.write_text(json.dumps([
        {"scenario": "story", "voice": f"voice_{i}", "text": "Hello", "url": f"https://example.test/{i}"}
        for i in range(len(responses))
    ]), encoding="utf-8")

    def urlopen(request, timeout):
        response = responses[int(request.full_url.rsplit("/", 1)[-1])]
        if isinstance(response, Exception):
            raise response
        return io.BytesIO(response)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(src), str(tmp_path)])
    return runpy.run_path(str(SCRIPT))


@pytest.mark.parametrize("responses", [[OSError("offline")], [wav_bytes(), OSError("offline")]])
def test_failed_download_preserves_manifests(tmp_path, monkeypatch, responses):
    for name in ("manifest.list", "story_manifest.list"):
        (tmp_path / name).write_text("existing\n", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        run_download(tmp_path, monkeypatch, responses)
    assert error.value.code == 1
    for name in ("manifest.list", "story_manifest.list"):
        assert (tmp_path / name).read_text(encoding="utf-8") == "existing\n"


@pytest.mark.parametrize("body", [b"<html>error</html>" * 100, wav_bytes()[:-2]])
def test_invalid_response_is_rejected(tmp_path, monkeypatch, body):
    with pytest.raises(SystemExit) as error:
        run_download(tmp_path, monkeypatch, [body])
    assert error.value.code == 1
    assert not (tmp_path / "story__voice_0.wav").exists()
    assert not (tmp_path / "manifest.list").exists()


@pytest.mark.parametrize("cached", [b"error" * 300, b"RIFF\x0c\0\0\0WAVEJUNK\xff\xff\xff\xff"])
def test_invalid_cached_audio_is_replaced_and_training_manifest_created(tmp_path, monkeypatch, cached):
    path = tmp_path / "story__voice_0.wav"
    path.write_bytes(cached)
    body = wav_bytes()
    run_download(tmp_path, monkeypatch, [body])
    assert path.read_bytes() == body
    expected = f"{path}|Hello|0\n"
    assert (tmp_path / "manifest.list").read_text(encoding="utf-8") == expected
    assert (tmp_path / "story_manifest.list").read_text(encoding="utf-8") == expected


def test_valid_cached_audio_is_reused(tmp_path, monkeypatch):
    path = tmp_path / "story__voice_0.wav"
    body = wav_bytes()
    path.write_bytes(body)
    run_download(tmp_path, monkeypatch, [OSError("offline")])
    assert path.read_bytes() == body
    assert (tmp_path / "manifest.list").exists()
