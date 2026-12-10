import importlib.util
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest


@pytest.fixture
def stream_script(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    path = Path(__file__).resolve().parents[1] / "scripts" / "test_tts_stream.py"
    spec = importlib.util.spec_from_file_location("fix_26_stream", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("TTS_API_URL", "TTS_REF_WAV_PATH", "TTS_PROMPT_TEXT", "TTS_TEXT_LANGUAGE"):
        monkeypatch.delenv(name, raising=False)
    return module


def test_environment_configuration_and_japanese_default(stream_script, monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_API_URL", "http://example.invalid/tts")
    monkeypatch.setenv("TTS_REF_WAV_PATH", str(tmp_path / "reference.wav"))
    monkeypatch.setenv("TTS_PROMPT_TEXT", "reference speech")
    monkeypatch.setenv("TTS_TEXT_LANGUAGE", "ko")
    (tmp_path / "reference.wav").write_bytes(b"RIFF")
    requests = []

    def synthesize(service, text):
        requests.append(service.build_request_url(text))
        yield b"audio"

    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", synthesize)
    output = tmp_path / "speech.wav"
    monkeypatch.setattr(sys, "argv", ["test_tts_stream.py", "--output", str(output)])
    assert stream_script.main() == 0
    url = urlsplit(requests[0])
    assert url.netloc == "example.invalid"
    assert url.path == "/tts/"
    params = parse_qs(url.query)
    assert params["refer_wav_path"] == [str(tmp_path / "reference.wav")]
    assert params["prompt_text"] == ["reference speech"]
    assert params["text_language"] == ["ja"]
    assert output.read_bytes() == b"audio"


@pytest.mark.parametrize("text_args,language_args,expected", [
    ([], ["--text-language", "en"], "en"),
    (["안녕"], [], "ko"),
])
def test_cli_language_selection(stream_script, monkeypatch, tmp_path, text_args, language_args, expected):
    monkeypatch.setenv("TTS_TEXT_LANGUAGE", "ko")
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"RIFF")
    monkeypatch.setenv("TTS_REF_WAV_PATH", str(reference))
    monkeypatch.setenv("TTS_PROMPT_TEXT", "reference speech")
    languages = []

    def synthesize(service, text):
        languages.append(service.text_language)
        yield b"audio"

    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", synthesize)
    monkeypatch.setattr(sys, "argv", [
        "test_tts_stream.py", *text_args, *language_args,
        "--output", str(tmp_path / "speech.wav"),
    ])
    assert stream_script.main() == 0
    assert languages == [expected]


def test_cli_language_and_reference_overrides(stream_script, monkeypatch, tmp_path):
    monkeypatch.setenv("TTS_TEXT_LANGUAGE", "ko")
    environment = tmp_path / "environment.wav"
    cli = tmp_path / "cli.wav"
    for path in (environment, cli):
        path.write_bytes(b"RIFF")
    monkeypatch.setenv("TTS_REF_WAV_PATH", str(environment))
    monkeypatch.setenv("TTS_PROMPT_TEXT", "environment prompt")
    requests = []

    def synthesize(service, text):
        requests.append(service.build_request_url(text))
        yield b"audio"

    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", synthesize)
    monkeypatch.setattr("sys.argv", [
        "test_tts_stream.py", "hello",
        "--text-language", "en",
        "--ref", str(cli),
        "--prompt-text", "cli prompt",
        "--url", "http://cli.invalid/",
        "--output", str(tmp_path / "speech.wav"),
    ])
    assert stream_script.main() == 0
    url = urlsplit(requests[0])
    assert url.netloc == "cli.invalid"
    params = parse_qs(url.query)
    assert params["text_language"] == ["en"]
    assert params["refer_wav_path"][0].endswith("/cli.wav")
    assert params["prompt_text"] == ["cli prompt"]


@pytest.mark.parametrize("chunks", [[], [b""]])
def test_empty_audio_fails_without_overwriting(stream_script, monkeypatch, tmp_path, chunks):
    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", lambda *args: iter(chunks))
    output = tmp_path / "speech.wav"
    output.write_bytes(b"existing")
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"RIFF")
    result = stream_script.test_tts(
        "hello", ref_path=str(reference), prompt_text="prompt", output_file=str(output)
    )
    assert result == 1
    assert output.read_bytes() == b"existing"


@pytest.mark.parametrize("pair_args", [["--ref", "cli.wav"], ["--prompt-text", "cli prompt"]])
def test_cli_reference_requires_both_audio_and_transcript(stream_script, monkeypatch, tmp_path, pair_args):
    monkeypatch.setenv("TTS_REF_WAV_PATH", str(tmp_path / "environment.wav"))
    monkeypatch.setenv("TTS_PROMPT_TEXT", "environment prompt")
    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", lambda *args: iter([b"audio"]))
    monkeypatch.setattr(sys, "argv", ["test_tts_stream.py", *pair_args, "--output", str(tmp_path / "speech.wav")])
    with pytest.raises(SystemExit) as exited:
        stream_script.main()
    assert exited.value.code == 2
    assert not (tmp_path / "speech.wav").exists()


def test_reference_override_does_not_borrow_environment_transcript(stream_script, monkeypatch, tmp_path):
    from services import expression_service, tts_service

    monkeypatch.setattr(tts_service, "SLICED_LIST", tmp_path / "missing.list")
    monkeypatch.setattr(expression_service, "load_emotions", lambda *args, **kwargs: ({}, {}))
    (tmp_path / "environment.wav").write_bytes(b"RIFF")
    (tmp_path / "cli.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("TTS_REF_WAV_PATH", str(tmp_path / "environment.wav"))
    monkeypatch.setenv("TTS_PROMPT_TEXT", "environment prompt")
    monkeypatch.setattr(stream_script.TTSService, "synthesize_stream", lambda *args: iter([b"audio"]))
    result = stream_script.test_tts("hello", ref_path=str(tmp_path / "cli.wav"), output_file=str(tmp_path / "speech.wav"))
    assert result == 1
    assert not (tmp_path / "speech.wav").exists()
