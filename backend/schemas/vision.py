from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class FaceExpression(BaseModel):
    type: Literal["neutral", "happy", "sad", "angry", "surprised", "tired"]
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: List[float] = Field(min_length=4, max_length=4)


class FacesInfo(BaseModel):
    count: int = Field(ge=0, le=10)
    detected: bool
    recognized_user: Optional[bool] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    expressions: List[FaceExpression] = []


class GestureInfo(BaseModel):
    type: Literal[
        "none", "wave", "nod", "shake_head", "screen_cover", "thumbs_up", "point"
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    hand_count: int = Field(ge=0, le=2)


class PostureInfo(BaseModel):
    type: Literal[
        "unknown", "normal", "forward_head", "slouching", "leaning_left", "leaning_right"
    ]
    head_angle: Optional[float] = None
    shoulder_alignment: Optional[float] = None
    confidence: float = Field(ge=0.0, le=1.0)


class EnvironmentInfo(BaseModel):
    light: Literal["bright", "normal", "dark", "very_dark"]
    light_level: float = Field(ge=0.0, le=1.0)
    motion: bool
    background_change: bool = False


class EventsInfo(BaseModel):
    ghost: bool = False
    multiple_faces: bool = False
    face_disappeared: bool = False
    face_appeared: bool = False


class Eye1Schema(BaseModel):
    source: Literal["webcam"] = "webcam"
    timestamp: float
    frame_id: int
    faces: FacesInfo
    gesture: GestureInfo
    posture: PostureInfo
    environment: EnvironmentInfo
    events: EventsInfo
    summary: str


class CameraProbe(BaseModel):
    index: int
    width: int
    height: int
    brightness: float = Field(ge=0.0, le=1.0)
    thumbnail_b64: Optional[str] = None


class VisionRunStatus(BaseModel):
    running: bool
    camera_index: Optional[int] = None


class VisionCamerasResponse(BaseModel):
    cameras: List[CameraProbe]
    was_running: bool
    current_index: int


class VisionStateResponse(BaseModel):
    running: bool
    error: Optional[str] = None
    context_text: Optional[str] = None
    eye1: Optional[Eye1Schema] = None


def generate_eye1_summary(eye1: "Eye1Schema") -> str:
    parts = []

    if eye1.faces.detected:
        if eye1.faces.recognized_user is True:
            parts.append(f"주인 {eye1.faces.count}명")
        elif eye1.faces.recognized_user is False:
            parts.append(f"낯선 사람 {eye1.faces.count}명")
        else:
            parts.append(f"얼굴 {eye1.faces.count}개 감지")
        expr_map = {
            "happy": "밝은 표정",
            "sad": "우울한 표정",
            "angry": "찌푸린 표정",
            "surprised": "놀란 표정",
            "tired": "피곤한 표정",
        }
        if eye1.faces.expressions:
            label = expr_map.get(eye1.faces.expressions[0].type)
            if label:
                parts.append(label)
    else:
        parts.append("얼굴 없음")

    gesture_map = {
        "wave": "손 흔들기",
        "nod": "고개 끄덕임",
        "shake_head": "고개 흔들기",
        "screen_cover": "화면 가리기",
        "thumbs_up": "엄지척",
        "point": "손가락 가리키기",
    }
    if eye1.gesture.type != "none":
        parts.append(gesture_map.get(eye1.gesture.type, eye1.gesture.type))

    posture_map = {
        "unknown": "자세 관측 불가",
        "forward_head": "거북목",
        "slouching": "구부정한 자세",
        "leaning_left": "왼쪽으로 기울임",
        "leaning_right": "오른쪽으로 기울임",
    }
    if eye1.posture.type != "normal":
        parts.append(posture_map.get(eye1.posture.type, eye1.posture.type))

    if eye1.environment.light in ("dark", "very_dark"):
        parts.append("어두운 환경")

    if eye1.events.ghost:
        parts.append("유령 감지")
    if eye1.events.multiple_faces:
        parts.append("여러 얼굴 감지")
    if eye1.events.face_appeared:
        parts.append("방금 자리로 돌아옴")
    if eye1.events.face_disappeared:
        parts.append("방금 자리를 비움")

    return ", ".join(parts) if parts else "정상 상태"
