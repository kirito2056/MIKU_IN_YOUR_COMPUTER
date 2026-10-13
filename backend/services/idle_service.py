from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Deque, Dict, List, Optional, Sequence, Tuple

DAY_START_HOUR = 5


@dataclass(frozen=True)
class IdleTrigger:
    id: str
    situation: str
    cue: str
    memory_query: str
    start: time
    end: time
    min_quiet_s: float
    active_within_s: float
    once_per_day: bool = True


@dataclass(frozen=True)
class IdlePolicy:
    enabled: bool = True
    tick_s: float = 60.0
    min_quiet_s: float = 600.0
    max_per_hour: int = 1
    max_per_day: int = 4
    max_unanswered: int = 1
    max_new_tokens: int = 120


TRIGGERS: Tuple[IdleTrigger, ...] = (
    IdleTrigger(
        id="late_night",
        situation=(
            "지금은 {clock}인데 마스터가 아직 안 자고 컴퓨터 앞에 있어. "
            "졸린 티를 내면서 '나 먼저 잘까…' 같은 투로, 마스터도 이제 그만 자라고 챙겨줘."
        ),
        cue="(지금은 {clock}. 마스터는 아직 안 자고 화면만 보고 있다. 미쿠도 슬슬 졸리다)",
        memory_query="잠 수면 내일 일정 계획",
        start=time(2, 0),
        end=time(5, 0),
        min_quiet_s=600,
        active_within_s=3600,
    ),
    IdleTrigger(
        id="lunch",
        situation=(
            "지금은 {clock}, 점심시간이야. 마스터가 밥 얘기를 안 했어. "
            "밥은 먹었는지 묻고, 거르지 말라고 잔소리하듯 챙겨줘."
        ),
        cue="(지금은 {clock}, 점심시간이다. 마스터는 밥 얘기 없이 계속 화면만 보고 있다)",
        memory_query="좋아하는 음식 점심",
        start=time(12, 0),
        end=time(13, 30),
        min_quiet_s=900,
        active_within_s=3 * 3600,
    ),
    IdleTrigger(
        id="dinner",
        situation=(
            "지금은 {clock}, 저녁 먹을 시간이야. 마스터가 밥 얘기를 안 했어. "
            "저녁은 챙겨 먹었는지 묻고, 대충 때우지 말라고 챙겨줘."
        ),
        cue="(지금은 {clock}, 저녁 먹을 시간이다. 마스터는 밥 얘기 없이 계속 화면만 보고 있다)",
        memory_query="좋아하는 음식 저녁",
        start=time(18, 0),
        end=time(19, 30),
        min_quiet_s=900,
        active_within_s=3 * 3600,
    ),
    IdleTrigger(
        id="long_quiet",
        situation=(
            "지금은 {clock}. 마스터가 {quiet}째 아무 말이 없어. "
            "방해되지 않게 가볍게 먼저 말을 걸어봐. 뭐 하는지 묻거나 심심하다고 투덜대는 정도로."
        ),
        cue="(지금은 {clock}. 마스터가 {quiet}째 아무 말 없이 화면만 보고 있다)",
        memory_query="요즘 하는 일 취미 고민",
        start=time(9, 0),
        end=time(0, 0),
        min_quiet_s=90 * 60,
        active_within_s=4 * 3600,
        once_per_day=False,
    ),
)

PROACTIVE_HEADER = "[지금 상황 — 마스터는 아무 말도 하지 않았고, 미쿠가 먼저 말을 거는 순간]"
PROACTIVE_RULES = (
    "- 마스터가 방금 무슨 말을 한 것처럼 대답하지 말고, 미쿠가 먼저 말을 꺼내.\n"
    "- 한두 문장으로 짧게. 이 상황 설명이나 지시가 있다는 건 언급하지 마."
)


@dataclass
class IdleState:
    connected_at: datetime
    last_user_at: Optional[datetime] = None
    last_miku_at: Optional[datetime] = None
    unanswered: int = 0
    history: Deque[Tuple[datetime, str]] = field(default_factory=lambda: deque(maxlen=64))

    def on_user(self, now: datetime) -> None:
        self.last_user_at = now
        self.unanswered = 0

    def on_miku(self, now: datetime) -> None:
        self.last_miku_at = now

    def on_proactive(self, now: datetime, trigger_id: str) -> None:
        self.history.append((now, trigger_id))
        self.unanswered += 1
        self.last_miku_at = now


def logical_day(now: datetime):
    return (now - timedelta(hours=DAY_START_HOUR)).date()


def in_window(now: datetime, start: time, end: time) -> bool:
    t = now.time()
    if start <= end:
        return start <= t < end
    return t >= start or t < end


def _last_activity(state: IdleState) -> Optional[datetime]:
    times = [t for t in (state.last_user_at, state.last_miku_at) if t is not None]
    return max(times) if times else None


def blocked_reason(now: datetime, state: IdleState, policy: IdlePolicy, busy: bool = False) -> Optional[str]:
    if not policy.enabled:
        return "disabled"
    if busy:
        return "busy"
    if state.last_user_at is None:
        return "no_user_yet"
    if state.unanswered >= policy.max_unanswered:
        return "unanswered"
    last = _last_activity(state)
    if last is not None and (now - last).total_seconds() < policy.min_quiet_s:
        return "recent_activity"
    hour_ago = now - timedelta(hours=1)
    if sum(1 for t, _ in state.history if t > hour_ago) >= policy.max_per_hour:
        return "hourly_limit"
    today = logical_day(now)
    if sum(1 for t, _ in state.history if logical_day(t) == today) >= policy.max_per_day:
        return "daily_limit"
    return None


def trigger_ready(now: datetime, state: IdleState, trigger: IdleTrigger) -> bool:
    if not in_window(now, trigger.start, trigger.end):
        return False
    quiet = (now - _last_activity(state)).total_seconds()
    if quiet < trigger.min_quiet_s:
        return False
    if (now - state.last_user_at).total_seconds() > trigger.active_within_s:
        return False
    if trigger.once_per_day:
        today = logical_day(now)
        if any(tid == trigger.id and logical_day(t) == today for t, tid in state.history):
            return False
    return True


def choose_trigger(
    now: datetime,
    state: IdleState,
    policy: IdlePolicy,
    triggers: Sequence[IdleTrigger] = TRIGGERS,
    busy: bool = False,
) -> Optional[IdleTrigger]:
    if blocked_reason(now, state, policy, busy) is not None:
        return None
    return next((t for t in triggers if trigger_ready(now, state, t)), None)


def find_trigger(trigger_id: str, triggers: Sequence[IdleTrigger] = TRIGGERS) -> Optional[IdleTrigger]:
    return next((t for t in triggers if t.id == trigger_id), None)


def describe_clock(now: datetime) -> str:
    h, m = now.hour, now.minute
    if h < 6:
        period = "새벽"
    elif h < 12:
        period = "오전"
    elif h < 18:
        period = "오후"
    else:
        period = "밤" if h >= 21 else "저녁"
    h12 = h % 12 or 12
    return f"{period} {h12}시" + (f" {m}분" if m else "")


def describe_duration(seconds: float) -> str:
    minutes = max(1, int(seconds // 60))
    if minutes < 60:
        return f"{minutes}분"
    hours, rest = divmod(minutes, 60)
    return f"{hours}시간" + (f" {rest}분" if rest else "")


def _fill(template: str, now: datetime, state: IdleState) -> str:
    last = _last_activity(state) or state.connected_at
    return template.format(
        clock=describe_clock(now),
        quiet=describe_duration((now - last).total_seconds()),
    )


def situation_block(trigger: IdleTrigger, now: datetime, state: IdleState) -> str:
    return f"{PROACTIVE_HEADER}\n- {_fill(trigger.situation, now, state)}\n{PROACTIVE_RULES}"


def render_cue(trigger: IdleTrigger, now: datetime, state: IdleState) -> str:
    return _fill(trigger.cue, now, state)


def _parse_fake_now(raw: str) -> Optional[datetime]:
    raw = raw.strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%H:%M"):
        try:
            parsed = datetime.strptime(raw, fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            parsed = datetime.combine(datetime.now().date(), parsed.time())
        return parsed
    raise ValueError(f"IDLE_FAKE_NOW 형식 오류: {raw!r} (예: 2026-10-13 02:30 또는 02:30)")


class IdleClock:
    def __init__(self, fake_now: Optional[datetime] = None):
        self._offset = fake_now - datetime.now() if fake_now is not None else timedelta(0)

    def now(self) -> datetime:
        return datetime.now() + self._offset


def load_policy() -> IdlePolicy:
    return IdlePolicy(enabled=os.getenv("IDLE_ENABLED", "true").lower() == "true")


_clock: Optional[IdleClock] = None


def get_idle_clock() -> IdleClock:
    global _clock
    if _clock is None:
        _clock = IdleClock(_parse_fake_now(os.getenv("IDLE_FAKE_NOW", "")))
    return _clock


_sessions: set = set()


def register_session(session) -> None:
    _sessions.add(session)


def unregister_session(session) -> None:
    _sessions.discard(session)


def active_sessions() -> List:
    return list(_sessions)


def state_snapshot(now: datetime, state: IdleState, policy: IdlePolicy, busy: bool) -> Dict:
    trigger = choose_trigger(now, state, policy, busy=busy)

    def fmt(t: Optional[datetime]) -> Optional[str]:
        return t.isoformat(timespec="seconds") if t is not None else None

    return {
        "now": fmt(now),
        "last_user_at": fmt(state.last_user_at),
        "last_miku_at": fmt(state.last_miku_at),
        "unanswered": state.unanswered,
        "history": [{"at": fmt(t), "trigger": tid} for t, tid in state.history],
        "blocked": blocked_reason(now, state, policy, busy),
        "next_trigger": trigger.id if trigger else None,
    }
