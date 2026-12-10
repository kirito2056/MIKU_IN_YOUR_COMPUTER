from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers import chat
from services.idle_service import IdlePolicy


def receive_frame(ws, request_id):
    frame = ws.receive_json()
    if frame["type"] not in ("request_start", "request_end"):
        assert frame.pop("request_id", request_id) == request_id
    return frame


@pytest.mark.parametrize("stream", [False, True])
def test_non_tts_postprocessing_error_stays_inside_its_request(stream):
    llm = mock.Mock(_is_loaded=True)
    llm.is_available.return_value = True
    llm.chat.return_value = "답변"
    llm.chat_stream.return_value = (chunk for chunk in "답변")
    app = FastAPI()
    app.state.llm_service = llm
    app.state.tts_service = None
    app.state.allowed_origins = ["http://localhost:5173"]
    app.include_router(chat.router)
    reaction = mock.AsyncMock(side_effect=RuntimeError("후처리 실패"))

    with (
        mock.patch.object(chat, "load_policy", return_value=IdlePolicy(enabled=False, activity_enabled=False)),
        mock.patch.object(chat, "_react_without_tts", reaction),
        TestClient(app) as client,
        client.websocket_connect("/ws/chat", headers={"origin": "http://localhost:5173"}) as ws,
    ):
        ws.send_json({
            "type": "chat",
            "request_id": 1,
            "message": "질문",
            "stream": stream,
            "with_tts": False,
            "use_memory": False,
            "use_vision": False,
        })
        ws.send_json({"type": "chat", "request_id": 2, "message": ""})
        assert receive_frame(ws, 1) == {"type": "request_start", "request_id": 1}
        if stream:
            assert receive_frame(ws, 1) == {"type": "stream_start"}
            assert receive_frame(ws, 1) == {"type": "stream_chunk", "text": "답"}
            assert receive_frame(ws, 1) == {"type": "stream_chunk", "text": "변"}
        assert receive_frame(ws, 1) == {
            "type": "stream_end" if stream else "response",
            "message": "답변",
        }
        assert receive_frame(ws, 1) == {"type": "error", "message": "응답 생성 실패: 후처리 실패"}
        assert receive_frame(ws, 1) == {"type": "request_end", "request_id": 1}
        assert [receive_frame(ws, 2) for _ in range(3)] == [
            {"type": "request_start", "request_id": 2},
            {"type": "error", "message": "메시지가 비어있습니다."},
            {"type": "request_end", "request_id": 2},
        ]

    reaction.assert_awaited_once()
