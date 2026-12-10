from __future__ import annotations

import json
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from services.embedding_service import EmbeddingService, EmbeddingServiceError, get_embedding_service
from services.llama_server import BACKEND_DIR
from services.tts_service import PROJECT_ROOT, VoiceRef, resolve_project_path

logger = logging.getLogger(__name__)

MOTIONS_PATH = PROJECT_ROOT / "frontend" / "src" / "motions.json"
EMOTIONS_PATH = BACKEND_DIR / "config" / "emotions.json"

NEUTRAL_EMOTION = "neutral"
SPEAKING_MOTION_GROUPS = {"talk", "special"}
MOTION_MARGIN = 0.07
EMOTION_MARGIN = 0.05


@dataclass(frozen=True)
class Expression:
    motion: Optional[str]
    emotion: str
    ref: Optional[VoiceRef]
    motion_score: float
    emotion_score: float


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def load_motion_cues(path: Path = MOTIONS_PATH) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        motions = json.load(f)
    return {
        m["name"]: m["cue"]
        for m in motions
        if m.get("cue") and SPEAKING_MOTION_GROUPS & set(m.get("groups", []))
    }


def load_emotions(path: Path = EMOTIONS_PATH) -> tuple[Dict[str, List[str]], Dict[str, VoiceRef]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if NEUTRAL_EMOTION not in data or not data[NEUTRAL_EMOTION].get("cue"):
        raise ValueError(f"{path}에 '{NEUTRAL_EMOTION}' 감정의 cue가 없습니다")
    cues: Dict[str, List[str]] = {}
    refs: Dict[str, VoiceRef] = {}
    for name, entry in data.items():
        if not entry.get("cue"):
            continue
        cue = entry["cue"]
        cues[name] = [cue] if isinstance(cue, str) else list(cue)
        ref = entry.get("ref")
        if not isinstance(ref, dict):
            continue
        wav_path = ref.get("wav")
        text = ref.get("text")
        if not isinstance(wav_path, str) or not wav_path.strip():
            logger.warning("감정 '%s' 참조 음원 경로가 없어 기본 음원을 씁니다", name)
            continue
        if not isinstance(text, str) or not text.strip():
            logger.warning("감정 '%s' 참조 전사문이 없어 기본 음원을 씁니다", name)
            continue
        wav = resolve_project_path(wav_path)
        if not wav.exists():
            logger.warning("감정 '%s' 참조 음원이 없어 기본 음원을 씁니다: %s", name, wav)
            continue
        refs[name] = VoiceRef(str(wav), text, ref.get("language", "ja"))
    return cues, refs


def load_tag_voices(path: Path = EMOTIONS_PATH) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {name: list(entry.get("tags", [])) for name, entry in data.items()}


def load_motion_meta(path: Path = MOTIONS_PATH) -> tuple[Dict[str, str], set[str]]:
    with open(path, "r", encoding="utf-8") as f:
        motions = json.load(f)
    actions = {m["action"]: m["name"] for m in motions if m.get("action")}
    talk = {m["name"] for m in motions if "talk" in m.get("groups", [])}
    return actions, talk


class ExpressionService:
    def __init__(
        self,
        embedding: EmbeddingService,
        motion_cues: Dict[str, str],
        emotion_cues: Dict[str, List[str]],
        refs: Dict[str, VoiceRef],
    ):
        self.embedding = embedding
        self.refs = refs
        self.motion_names = list(motion_cues)
        self.emotion_names = list(emotion_cues)
        flat = [cue for name in self.emotion_names for cue in emotion_cues[name]]
        vectors = embedding.embed_classify(list(motion_cues.values()) + flat)
        self.motion_vectors = vectors[: len(self.motion_names)]
        rest = vectors[len(self.motion_names):]
        self.emotion_vectors: Dict[str, List[List[float]]] = {}
        for name in self.emotion_names:
            count = len(emotion_cues[name])
            self.emotion_vectors[name], rest = rest[:count], rest[count:]
        self.neutral_vector = self.emotion_vectors[NEUTRAL_EMOTION][0]

    def pick(self, text: str, log: bool = True) -> Expression:
        vector = self.embedding.embed_classify([text])[0]
        neutral = _cosine(vector, self.neutral_vector)

        motion, motion_score, top_motion = None, 0.0, "-"
        if self.motion_names:
            scores = [_cosine(vector, v) for v in self.motion_vectors]
            best = max(range(len(scores)), key=scores.__getitem__)
            top_motion = self.motion_names[best]
            motion_score = scores[best] - neutral
            if motion_score >= MOTION_MARGIN:
                motion = top_motion

        emotion_scores = {
            name: max(_cosine(vector, v) for v in vectors) for name, vectors in self.emotion_vectors.items()
        }
        top_emotion = max(emotion_scores, key=emotion_scores.__getitem__)
        emotion_score = emotion_scores[top_emotion] - emotion_scores[NEUTRAL_EMOTION]
        emotion = top_emotion
        if emotion_score < EMOTION_MARGIN:
            emotion = NEUTRAL_EMOTION

        if log:
            print(
                f"🎭 표현: 모션={motion or '쉬는 자세'} (1위 {top_motion} {motion_score:+.3f}/{MOTION_MARGIN})"
                f" · 감정={emotion} (1위 {top_emotion} {emotion_score:+.3f}/{EMOTION_MARGIN})"
                f" · {text[:40]!r}",
                flush=True,
            )
        return Expression(motion, emotion, self.refs.get(emotion), motion_score, emotion_score)

    def try_pick(self, text: str, log: bool = True) -> Optional[Expression]:
        try:
            return self.pick(text, log)
        except (EmbeddingServiceError, KeyError, TypeError, ValueError, IndexError, AttributeError) as e:
            logger.warning("표현 선택 실패, 기본 모션·음원을 씁니다: %s", e)
            return None


_expression_service: Optional[ExpressionService] = None
_expression_lock = threading.Lock()


def get_expression_service() -> ExpressionService:
    global _expression_service
    with _expression_lock:
        if _expression_service is None:
            emotion_cues, refs = load_emotions()
            _expression_service = ExpressionService(
                get_embedding_service(), load_motion_cues(), emotion_cues, refs
            )
        return _expression_service
