from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(200, ge=1, le=2048)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    use_vision: bool = True
    use_memory: bool = True

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("메시지에 NUL 문자를 포함할 수 없습니다.")
        if not value.strip():
            raise ValueError("메시지가 비어있습니다.")
        return value


class ChatResponse(BaseModel):
    response: str
    model_loaded: bool
