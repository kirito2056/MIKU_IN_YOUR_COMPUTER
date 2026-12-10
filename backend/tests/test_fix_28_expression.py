import json
from unittest import mock

import pytest

from services.embedding_service import EMBEDDING_DIM, EmbeddingService
from services.expression_service import ExpressionService, load_emotions
from services.tts_service import VoiceRef


@pytest.mark.parametrize(
    "payload",
    [{}, {"data": [{}]}, {"data": None}, {"data": [None]}, {"data": [{"embedding": None}]}],
)
def test_malformed_embedding_response_uses_expression_fallback(payload):
    embedding = EmbeddingService.__new__(EmbeddingService)
    embedding.server_url = "http://unused"
    vector = [1.0] * EMBEDDING_DIM
    with mock.patch.object(embedding, "embed_classify", return_value=[vector]):
        service = ExpressionService(embedding, {}, {"neutral": ["calm"]}, {})
    with mock.patch("services.embedding_service.requests.post") as post:
        post.return_value.json.return_value = payload
        assert service.try_pick("hello", log=False) is None


@pytest.mark.parametrize(
    "invalid_ref",
    [
        {"text": "hello"},
        {"wav": "", "text": "hello"},
        {"wav": None, "text": "hello"},
        "missing fields",
        {},
    ],
)
def test_missing_reference_path_preserves_other_emotions(tmp_path, invalid_ref):
    wav = tmp_path / "voice.wav"
    wav.touch()
    path = tmp_path / "emotions.json"
    path.write_text(json.dumps({
        "neutral": {"cue": "calm"},
        "broken": {"cue": "sad", "ref": invalid_ref},
        "valid": {"cue": "happy", "ref": {"wav": str(wav), "text": "hello"}},
    }))

    cues, refs = load_emotions(path)

    assert set(cues) == {"neutral", "broken", "valid"}
    assert refs == {"valid": VoiceRef(str(wav), "hello", "ja")}


@pytest.mark.parametrize("text", [None, "", "   ", 123])
def test_missing_reference_transcript_uses_default_voice(tmp_path, text):
    wav = tmp_path / "voice.wav"
    wav.touch()
    ref = {"wav": str(wav)}
    if text is not None:
        ref["text"] = text
    path = tmp_path / "emotions.json"
    path.write_text(json.dumps({
        "neutral": {"cue": "calm"},
        "excited": {"cue": "happy", "ref": ref},
    }))

    cues, refs = load_emotions(path)

    assert "excited" in cues
    assert "excited" not in refs
