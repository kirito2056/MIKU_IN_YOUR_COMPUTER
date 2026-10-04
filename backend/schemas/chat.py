"""채팅 API 요청/응답 스키마."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """채팅 요청 모델"""
    message: str
    max_new_tokens: int = Field(200, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    use_vision: bool = True  # Vision 실행 중일 때 시각 맥락 포함 여부
    use_memory: bool = True  # RAG 기억(단기 L1 + 장기 L2) 사용 여부


class ChatResponse(BaseModel):
    """채팅 응답 모델"""
    response: str
    model_loaded: bool
