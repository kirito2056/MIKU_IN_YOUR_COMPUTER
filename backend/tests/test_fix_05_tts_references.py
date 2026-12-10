from urllib.parse import parse_qs, urlsplit

import pytest

from services import expression_service, tts_service
from services.tts_service import TTSService, TTSServiceError, VoiceRef


@pytest.fixture
def refs(tmp_path, monkeypatch):
    monkeypatch.setattr(tts_service, "PROJECT_ROOT", tmp_path)
    manifest = tmp_path / "sliced.list"
    monkeypatch.setattr(tts_service, "SLICED_LIST", manifest)
    monkeypatch.setattr(expression_service, "load_emotions", lambda: ({}, {}))
    for name in ("default.wav", "custom.wav"):
        (tmp_path / name).write_bytes(b"audio")
    manifest.write_text("default.wav|speaker|ko|기본 대사\n", encoding="utf-8")
    return tmp_path, manifest


@pytest.mark.parametrize(
    "settings",
    [
        {"ref_wav_path": "custom.wav"},
        {"prompt_text": "사용자 대사"},
        {"ref_wav_path": "custom.wav", "prompt_text": "   "},
    ],
)
def test_partial_explicit_reference_does_not_mix_with_manifest(refs, settings):
    service = TTSService(**settings)
    with pytest.raises(TTSServiceError):
        service.resolve_ref()


@pytest.mark.parametrize("path", ["missing.wav", "."])
def test_invalid_explicit_reference_is_unconfigured(refs, path):
    service = TTSService(ref_wav_path=path, prompt_text="전사문")
    assert service.is_configured() is False
    with pytest.raises(TTSServiceError):
        service.resolve_ref()


def test_manifest_skips_directory_empty_text_and_malformed_rows(refs):
    root, manifest = refs
    manifest.write_text(
        ".|speaker|ja|디렉터리\n"
        "custom.wav|speaker|ja|   \n"
        "custom.wav|speaker\n"
        "missing.wav|speaker|ja|없는 파일\n"
        "default.wav|speaker|ko|기본 대사\n",
        encoding="utf-8",
    )
    expected = (str(root / "default.wav"), "기본 대사")
    assert tts_service.get_default_ref() == expected
    assert TTSService().resolve_ref() == expected


def test_manifest_reference_preserves_language(refs):
    params = parse_qs(urlsplit(TTSService().build_request_url("안녕")).query)
    assert params["prompt_language"] == ["ko"]
    assert params["prompt_text"] == ["기본 대사"]


def test_environment_prompt_language_overrides_manifest(refs, monkeypatch):
    monkeypatch.delenv("TTS_REF_WAV_PATH", raising=False)
    monkeypatch.delenv("TTS_PROMPT_TEXT", raising=False)
    monkeypatch.setenv("TTS_PROMPT_LANGUAGE", "en")
    params = parse_qs(urlsplit(TTSService.from_env().build_request_url("hello")).query)
    assert params["prompt_language"] == ["en"]


def test_unset_environment_uses_manifest_language(refs, monkeypatch):
    for name in ("TTS_REF_WAV_PATH", "TTS_PROMPT_TEXT", "TTS_PROMPT_LANGUAGE"):
        monkeypatch.delenv(name, raising=False)
    params = parse_qs(urlsplit(TTSService.from_env().build_request_url("안녕")).query)
    assert params["prompt_language"] == ["ko"]


def test_emotion_only_reference_allows_configuration_and_selection(refs, monkeypatch):
    root, manifest = refs
    manifest.unlink()
    gentle = VoiceRef(str(root / "custom.wav"), "다정한 대사", "ko")
    sad = VoiceRef(str(root / "default.wav"), "悲しい台詞", "ja")
    monkeypatch.setattr(expression_service, "load_emotions", lambda: ({}, {"gentle": gentle, "sad": sad}))
    service = TTSService()
    monkeypatch.setattr(service, "check_api_reachable", lambda: True)
    assert service.is_configured() is True
    assert service.health_status()["ready"] is True
    assert service.resolve_ref() == (gentle.wav_path, gentle.prompt_text)
    params = parse_qs(urlsplit(service.build_request_url("안녕", sad)).query)
    assert params["refer_wav_path"] == [sad.wav_path]
    assert params["prompt_text"] == [sad.prompt_text]
    assert params["prompt_language"] == [sad.prompt_language]


@pytest.mark.parametrize("path,text", [("missing.wav", "대사"), (".", "대사"), ("custom.wav", " ")])
def test_invalid_emotion_reference_is_unconfigured(refs, monkeypatch, path, text):
    root, manifest = refs
    manifest.unlink()
    ref = VoiceRef(str(root / path), text, "ko")
    monkeypatch.setattr(expression_service, "load_emotions", lambda: ({}, {"gentle": ref}))
    assert TTSService().is_configured() is False


def test_incomplete_emotion_config_does_not_break_health(tmp_path, monkeypatch):
    monkeypatch.setattr(tts_service, "SLICED_LIST", tmp_path / "missing.list")
    path = tmp_path / "emotions.json"
    path.write_text('{"neutral": {"cue": "평소", "ref": {"text": "대사"}}}', encoding="utf-8")
    load = expression_service.load_emotions
    monkeypatch.setattr(expression_service, "load_emotions", lambda: load(path))
    service = TTSService()
    monkeypatch.setattr(service, "check_api_reachable", lambda: True)
    assert service.health_status()["ready"] is False


def test_health_probes_api_without_reference(refs, monkeypatch):
    _, manifest = refs
    manifest.unlink()
    service = TTSService()
    probes = []

    def reachable():
        probes.append(True)
        return True

    monkeypatch.setattr(service, "check_api_reachable", reachable)
    status = service.health_status()
    assert probes == [True]
    assert status["configured"] is False
    assert status["api_reachable"] is True
    assert status["ready"] is False


def test_health_uses_resolved_reference_if_manifest_disappears_during_probe(refs, monkeypatch):
    root, manifest = refs
    service = TTSService()

    def reachable():
        manifest.unlink()
        return True

    monkeypatch.setattr(service, "check_api_reachable", reachable)
    status = service.health_status()
    assert status["ready"] is True
    assert status["ref_wav"] == str(root / "default.wav")
