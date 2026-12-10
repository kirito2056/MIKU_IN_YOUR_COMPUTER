from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.tts import router
from services.tts_service import TTSServiceError


@pytest.fixture
def tts_client():
    app = FastAPI()
    app.include_router(router)
    service = Mock()
    service.is_configured.return_value = True
    app.state.tts_service = service
    with TestClient(app) as client:
        yield client, service


@pytest.mark.parametrize("text", [" ", "\n\t", "\u3000"])
def test_whitespace_is_rejected_before_tts_service(tts_client, text):
    client, service = tts_client

    response = client.post("/api/tts/synthesize", json={"text": text})

    assert response.status_code == 422
    service.is_configured.assert_not_called()
    service.synthesize_stream.assert_not_called()


def test_empty_audio_is_rejected_and_stream_closed(tts_client):
    client, service = tts_client
    stream = Mock()
    stream.__next__ = Mock(side_effect=StopIteration)
    service.synthesize_stream.return_value = stream

    response = client.post("/api/tts/synthesize", json={"text": "안녕"})

    assert response.status_code == 503
    stream.close.assert_called_once_with()


def test_audio_chunks_are_preserved(tts_client):
    client, service = tts_client
    closed = []

    def audio():
        try:
            yield b"OggS"
            yield b"audio"
        finally:
            closed.append(True)

    service.synthesize_stream.return_value = audio()

    response = client.post("/api/tts/synthesize", json={"text": "안녕"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/ogg"
    assert response.content == b"OggSaudio"
    assert closed == [True]


def test_initial_service_error_remains_unavailable(tts_client):
    client, service = tts_client

    def audio():
        raise TTSServiceError("합성 실패")
        yield b""

    service.synthesize_stream.return_value = audio()

    response = client.post("/api/tts/synthesize", json={"text": "안녕"})

    assert response.status_code == 503
    assert response.json()["detail"] == "합성 실패"
