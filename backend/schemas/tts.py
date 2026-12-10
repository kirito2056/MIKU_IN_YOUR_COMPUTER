from pydantic import BaseModel, Field, field_validator


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def require_nonblank_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("합성할 텍스트가 비어 있습니다.")
        return text
