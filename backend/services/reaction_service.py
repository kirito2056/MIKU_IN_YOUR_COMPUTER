from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from services.expression_service import (
    NEUTRAL_EMOTION,
    Expression,
    ExpressionService,
    load_emotions,
    load_motion_meta,
    load_tag_voices,
)
from services.reply_header import CALM_EMOTION, NO_ACTION, ReplyTag
from services.tagger_service import TaggerService, TaggerServiceError
from services.tts_service import VoiceRef

SOURCE_TAGGER = "tagger"
SOURCE_EMBEDDING = "embedding"


@dataclass(frozen=True)
class Reaction:
    motion: Optional[str]
    action: str
    emotion: str
    voice: str
    source: str

    def message(self) -> Dict[str, Optional[str]]:
        return {
            "type": "expression",
            "motion": self.motion,
            "action": self.action,
            "emotion": self.emotion,
        }


def voice_for_tag(tag_emotion: str, tag_voices: Dict[str, List[str]]) -> str:
    for voice, tags in tag_voices.items():
        if tag_emotion in tags:
            return voice
    return NEUTRAL_EMOTION


def tag_for_voice(voice: str, tag_voices: Dict[str, List[str]]) -> str:
    tags = tag_voices.get(voice) or []
    return tags[0] if tags else CALM_EMOTION


def reaction_from_tag(
    tag: ReplyTag,
    embedded_motion: Optional[str],
    tag_voices: Dict[str, List[str]],
    action_motions: Dict[str, str],
    talk_motions: set[str],
) -> Reaction:
    if tag.action in action_motions:
        motion = action_motions[tag.action]
    elif tag.action == NO_ACTION and embedded_motion in talk_motions:
        motion = embedded_motion
    else:
        motion = None
    return Reaction(motion, tag.action, tag.emotion, voice_for_tag(tag.emotion, tag_voices), SOURCE_TAGGER)


def reaction_from_embedding(expression: Expression, tag_voices: Dict[str, List[str]]) -> Reaction:
    return Reaction(
        expression.motion,
        NO_ACTION,
        tag_for_voice(expression.emotion, tag_voices),
        expression.emotion,
        SOURCE_EMBEDDING,
    )


def choose_reaction(
    tag: Optional[ReplyTag],
    embed: Callable[[], Optional[Expression]],
    tag_voices: Dict[str, List[str]],
    action_motions: Dict[str, str],
    talk_motions: set[str],
) -> Optional[Reaction]:
    if tag is not None:
        expression = embed() if tag.action == NO_ACTION else None
        return reaction_from_tag(
            tag, expression.motion if expression else None, tag_voices, action_motions, talk_motions
        )
    expression = embed()
    if expression is None:
        return None
    return reaction_from_embedding(expression, tag_voices)


def describe(reaction: Optional[Reaction], tagger_note: str, text: str) -> str:
    if reaction is None:
        body = "기본 모션·음원"
    else:
        body = (
            f"행동={reaction.action} 감정={reaction.emotion} 음원={reaction.voice}"
            f" 모션={reaction.motion or '무작위 talk'} ({reaction.source})"
        )
    return f"🎭 표현: {body} · 태거 {tagger_note} · {text[:40]!r}"


class ReactionService:
    def __init__(
        self,
        tagger: Optional[TaggerService],
        expression: Optional[ExpressionService],
        refs: Dict[str, VoiceRef],
        tag_voices: Dict[str, List[str]],
        action_motions: Dict[str, str],
        talk_motions: set[str],
    ):
        self.tagger = tagger
        self.expression = expression
        self.refs = refs
        self.tag_voices = tag_voices
        self.action_motions = action_motions
        self.talk_motions = talk_motions

    def _tag(self, user_message: str, text: str, situation: str) -> tuple[Optional[ReplyTag], str]:
        if self.tagger is None:
            return None, "꺼짐 → 임베딩"
        started = time.perf_counter()
        try:
            tag = self.tagger.tag(user_message, text, situation)
        except TaggerServiceError as e:
            return None, f"실패 {time.perf_counter() - started:.2f}s → 임베딩 폴백 ({str(e)[:60]})"
        return tag, f"{time.perf_counter() - started:.2f}s"

    def _embed(self, text: str) -> Optional[Expression]:
        if self.expression is None:
            return None
        return self.expression.try_pick(text, log=False)

    def react(
        self, user_message: str, text: str, situation: str = "", tag_text: str = ""
    ) -> Optional[Reaction]:
        tag, note = self._tag(user_message, tag_text or text, situation)
        reaction = choose_reaction(
            tag, lambda: self._embed(text), self.tag_voices, self.action_motions, self.talk_motions
        )
        print(describe(reaction, note, text), flush=True)
        return reaction

    def ref_for(self, reaction: Optional[Reaction]) -> Optional[VoiceRef]:
        return self.refs.get(reaction.voice) if reaction is not None else None


def build_reaction_service(
    tagger: Optional[TaggerService], expression: Optional[ExpressionService]
) -> ReactionService:
    _, refs = load_emotions()
    action_motions, talk_motions = load_motion_meta()
    return ReactionService(tagger, expression, refs, load_tag_voices(), action_motions, talk_motions)
