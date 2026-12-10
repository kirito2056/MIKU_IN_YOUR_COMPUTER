from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import chat
from schemas.chat import ChatRequest


@pytest.mark.parametrize("message", ["안\x00녕", " \n\t\u3000"])
def test_invalid_message_rejected_by_rest_and_websocket(message, monkeypatch):
    monkeypatch.setenv("IDLE_ENABLED", "false")
    monkeypatch.setenv("IDLE_ACTIVITY", "false")
    memory = AsyncMock()
    monkeypatch.setattr(chat, "_memory_service_for", memory)
    llm = Mock()
    llm._is_loaded = True
    llm.is_available.return_value = True
    app = FastAPI()
    app.include_router(chat.router)
    app.state.llm_service = llm
    app.state.allowed_origins = ["app://miku"]
    with TestClient(app) as client:
        response = client.post("/api/chat", json={"message": message})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "message"]

        with client.websocket_connect("/ws/chat", headers={"origin": "app://miku"}) as ws:
            ws.send_json({"type": "chat", "message": message})
            assert ws.receive_json()["type"] == "error"

    memory.assert_not_awaited()
    llm.chat.assert_not_called()
    llm.chat_stream.assert_not_called()


def test_valid_message_retains_whitespace():
    message = "  안녕\n미쿠!\t"
    assert ChatRequest(message=message).message == message
