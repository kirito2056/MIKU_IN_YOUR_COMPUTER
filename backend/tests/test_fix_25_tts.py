import asyncio

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from routers.tts import router
from schemas.tts import TTSRequest


@pytest.mark.parametrize("text", [" ", "\t\r\n", "\u3000"])
def test_blank_synthesis_request_returns_422(text):
    app = FastAPI()
    app.include_router(router)

    async def post_request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/api/tts/synthesize", json={"text": text})

    response = asyncio.run(post_request())
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "text"]


def test_tts_length_limit_includes_surrounding_whitespace():
    text = " " + "가" * 1998 + "\n"
    assert TTSRequest(text=text).text == text
    with pytest.raises(ValidationError):
        TTSRequest(text=text + " ")
