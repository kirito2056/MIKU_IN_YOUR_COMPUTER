from __future__ import annotations

import os
import sys
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, time, timedelta
from time import monotonic
from typing import Deque, Dict, List, Mapping, Optional, Sequence, Tuple

_STARTED_AT = datetime.now()
_STARTED_MONOTONIC = monotonic()

DAY_START_HOUR = 5

ACTIVE = "active"
FOCUSED = "focused"
AWAY = "away"
UNKNOWN = "unknown"
ACTIVITY_MODES = (ACTIVE, FOCUSED, AWAY)

RETURN_ID = "return"
FOCUS_END_ID = "focus_end"
FORCE_GRACE_S = 3.0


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
    activity_enabled: bool = True
    activity_tick_s: float = 2.0
    away_s: float = 300.0
    face_absent_s: float = 60.0
    focus_s: float = 45 * 60.0
    focus_break_s: float = 180.0
    focus_end_talk: bool = True
    return_greet_s: float = 600.0
    return_min_gap_s: float = 1800.0
    max_returns_per_day: int = 4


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
            "지금은 {clock}, 점심시간이야. 마스터가 오늘 점심 얘기를 했다면 그 말에 맞춰 챙겨줘. "
            "먹었는지 모르면 점심은 먹었냐고 묻고, 거르지 말라고 잔소리하듯 챙겨줘."
        ),
        cue="(지금은 {clock}, 점심시간이다)",
        memory_query="좋아하는 음식 점심",
        start=time(12, 0),
        end=time(13, 30),
        min_quiet_s=900,
        active_within_s=3 * 3600,
    ),
    IdleTrigger(
        id="dinner",
        situation=(
            "지금은 {clock}, 저녁 먹을 시간이야. 마스터가 오늘 저녁 얘기를 했다면 그 말에 맞춰 챙겨줘. "
            "먹었는지 모르면 저녁은 먹었냐고 묻고, 대충 때우지 말라고 챙겨줘."
        ),
        cue="(지금은 {clock}, 저녁 먹을 시간이다)",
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

RETURN_TRIGGER = IdleTrigger(
    id=RETURN_ID,
    situation=(
        "지금은 {clock}. 마스터가 {away} 동안 자리를 비웠다가 방금 컴퓨터 앞으로 돌아왔어. "
        "반갑게 맞아줘. 어디 다녀왔는지 가볍게 묻거나, 기다렸다고 살짝 투정 부려도 좋아."
    ),
    cue="(지금은 {clock}. 마스터가 {away} 동안 자리를 비웠다가 방금 돌아와 다시 컴퓨터 앞에 앉았다)",
    memory_query="요즘 하는 일 일정 외출",
    start=time(0, 0),
    end=time(0, 0),
    min_quiet_s=0,
    active_within_s=0,
    once_per_day=False,
)

FOCUS_END_TRIGGER = IdleTrigger(
    id=FOCUS_END_ID,
    situation=(
        "지금은 {clock}. 마스터가 {focus} 동안 쉬지 않고 뭔가에 집중하다가 방금 손을 멈췄어. "
        "고생했다고 짧게 한마디 해 주고, 잠깐 쉬라고 챙겨줘. 무슨 일을 했는지는 아는 척하지 마."
    ),
    cue="(지금은 {clock}. 마스터가 {focus} 내내 쉬지 않고 집중하다가 방금 손을 멈추고 쉬고 있다)",
    memory_query="요즘 하는 일 고민 피로",
    start=time(0, 0),
    end=time(0, 0),
    min_quiet_s=0,
    active_within_s=0,
    once_per_day=False,
)

ACTIVITY_TRIGGERS: Tuple[IdleTrigger, ...] = (RETURN_TRIGGER, FOCUS_END_TRIGGER)

PROACTIVE_HEADER = "[지금 상황 — 마스터는 아무 말도 하지 않았고, 미쿠가 먼저 말을 거는 순간]"
PROACTIVE_RULES = (
    "- 마스터가 방금 무슨 말을 한 것처럼 대답하지 말고, 미쿠가 먼저 말을 꺼내.\n"
    "- 한두 문장으로 짧게. 이 상황 설명이나 지시가 있다는 건 언급하지 마."
)


@dataclass(frozen=True)
class ActivitySample:
    now: datetime
    input_idle_s: Optional[float]
    face: Optional[bool]


@dataclass(frozen=True)
class ActivityState:
    mode: str = UNKNOWN
    since: Optional[datetime] = None
    last_input_at: Optional[datetime] = None
    streak_start: Optional[datetime] = None
    face: Optional[bool] = None
    face_absent_since: Optional[datetime] = None
    absent_since: Optional[datetime] = None
    last_face_at: Optional[datetime] = None
    input_observed_at: Optional[datetime] = None
    return_input_after: Optional[datetime] = None


@dataclass(frozen=True)
class ActivityEvent:
    kind: str
    duration_s: float


@dataclass
class IdleState:
    connected_at: datetime
    last_user_at: Optional[datetime] = None
    last_miku_at: Optional[datetime] = None
    unanswered: int = 0
    history: Deque[Tuple[datetime, str]] = field(default_factory=lambda: deque(maxlen=64))
    activity: ActivityState = field(default_factory=ActivityState)

    def on_user(self, now: datetime) -> None:
        self.last_user_at = now
        self.unanswered = 0

    def on_miku(self, now: datetime) -> None:
        self.last_miku_at = now

    def on_proactive(self, now: datetime, trigger_id: str) -> None:
        self.history.append((now, trigger_id))
        self.unanswered += 1
        self.last_miku_at = now


class _ClockTime(datetime):
    elapsed_at: datetime

    @classmethod
    def with_elapsed(cls, value: datetime, elapsed_at: datetime) -> _ClockTime:
        result = cls.combine(value.date(), value.timetz())
        result.elapsed_at = elapsed_at
        return result


def _elapsed_at(value: datetime) -> datetime:
    return getattr(value, "elapsed_at", value)


def _elapsed_s(now: datetime, earlier: datetime) -> float:
    return (_elapsed_at(now) - _elapsed_at(earlier)).total_seconds()


def _shift_time(value: datetime, delta: timedelta) -> datetime:
    shifted = value + delta
    if hasattr(value, "elapsed_at"):
        return _ClockTime.with_elapsed(shifted, _elapsed_at(value) + delta)
    return shifted


def logical_day(now: datetime):
    return (now - timedelta(hours=DAY_START_HOUR)).date()


def in_window(now: datetime, start: time, end: time) -> bool:
    t = now.time()
    if start <= end:
        return start <= t < end
    return t >= start or t < end


def _last_activity(state: IdleState) -> Optional[datetime]:
    return _later(state.last_user_at, state.last_miku_at)


def _quiet_reason(now: datetime, state: IdleState, policy: IdlePolicy) -> Optional[str]:
    if state.unanswered >= policy.max_unanswered:
        return "unanswered"
    last = _last_activity(state)
    if last is not None and _elapsed_s(now, last) < policy.min_quiet_s:
        return "recent_activity"
    if sum(1 for t, _ in state.history if _elapsed_s(now, t) < 3600) >= policy.max_per_hour:
        return "hourly_limit"
    today = logical_day(now)
    if sum(1 for t, _ in state.history if logical_day(t) == today) >= policy.max_per_day:
        return "daily_limit"
    return None


def blocked_reason(now: datetime, state: IdleState, policy: IdlePolicy, busy: bool = False) -> Optional[str]:
    if not policy.enabled:
        return "disabled"
    if busy:
        return "busy"
    if state.activity.mode in (AWAY, FOCUSED):
        return state.activity.mode
    if state.last_user_at is None:
        return "no_user_yet"
    return _quiet_reason(now, state, policy)


def trigger_ready(now: datetime, state: IdleState, trigger: IdleTrigger) -> bool:
    if not in_window(now, trigger.start, trigger.end):
        return False
    quiet = _elapsed_s(now, _last_activity(state))
    if quiet < trigger.min_quiet_s:
        return False
    if _elapsed_s(now, state.last_user_at) > trigger.active_within_s:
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


def _later(*times: Optional[datetime]) -> Optional[datetime]:
    known = [t for t in times if t is not None]
    return max(known, key=_elapsed_at) if known else None


def _is_away(sample: ActivitySample, state: ActivityState, policy: IdlePolicy) -> bool:
    input_idle, face = sample.input_idle_s, sample.face
    if face is True:
        return False
    if state.last_input_at is not None and _elapsed_s(sample.now, state.last_input_at) < policy.away_s:
        return False
    if face is None:
        return state.last_face_at is None or _elapsed_s(sample.now, state.last_face_at) >= policy.away_s
    threshold = policy.away_s if input_idle is None else min(policy.face_absent_s, policy.away_s)
    return state.face_absent_since is not None and _elapsed_s(sample.now, state.face_absent_since) >= threshold


def next_activity(
    prev: ActivityState, sample: ActivitySample, policy: IdlePolicy
) -> Tuple[ActivityState, Optional[ActivityEvent]]:
    now, input_idle, face = sample.now, sample.input_idle_s, sample.face
    last_input = _shift_time(now, timedelta(seconds=-input_idle)) if input_idle is not None else None
    if face is False:
        face_absent_since = prev.face_absent_since if prev.face is False and prev.face_absent_since else now
    else:
        face_absent_since = None
    streak = prev.streak_start
    observed_at = prev.input_observed_at or prev.since
    if observed_at is not None and _elapsed_s(now, observed_at) >= policy.focus_break_s:
        streak = None
    base = replace(
        prev,
        last_input_at=last_input or prev.last_input_at,
        input_observed_at=now if input_idle is not None else prev.input_observed_at,
        streak_start=streak,
        face=face,
        last_face_at=now if face is True else prev.last_face_at,
        face_absent_since=face_absent_since,
    )

    if input_idle is None and face is None:
        since = prev.since if prev.mode == UNKNOWN else now
        return replace(base, mode=UNKNOWN, since=since), None

    if prev.mode == AWAY or prev.absent_since is not None:
        cutoff = prev.return_input_after or prev.since
        typed = last_input is not None and (cutoff is None or _elapsed_s(last_input, cutoff) > 0)
        seen = prev.face is not True and face is True
        if not (typed or seen):
            since = prev.since if prev.mode == AWAY else now
            return replace(base, mode=AWAY, since=since), None
        away_s = _elapsed_s(now, prev.absent_since or prev.since or now)
        streak = now if input_idle is not None and input_idle < policy.focus_break_s else None
        returned = replace(
            base, mode=ACTIVE, since=now, streak_start=streak, absent_since=None, return_input_after=None
        )
        return returned, ActivityEvent(RETURN_ID, max(0.0, away_s))

    if _is_away(sample, base, policy):
        absent_since = _later(base.last_input_at, base.last_face_at, face_absent_since) or now
        return replace(
            base, mode=AWAY, since=now, streak_start=None, absent_since=absent_since, return_input_after=now
        ), None

    input_break = input_idle is not None and input_idle >= policy.focus_break_s
    if input_break:
        streak = None
    elif streak is None:
        streak = last_input
    focused = streak is not None and (
        prev.mode == FOCUSED if last_input is None else _elapsed_s(last_input, streak) >= policy.focus_s
    )
    mode = FOCUSED if focused else ACTIVE
    state = replace(
        base,
        mode=mode,
        since=prev.since if prev.mode == mode else now,
        streak_start=streak,
        absent_since=None,
    )
    if prev.mode == FOCUSED and input_break and prev.streak_start is not None:
        end = prev.last_input_at or last_input
        return state, ActivityEvent(FOCUS_END_ID, max(0.0, _elapsed_s(end, prev.streak_start)))
    return state, None


def forced_activity(prev: ActivityState, mode: str, now: datetime, minutes: float) -> ActivityState:
    ago = _shift_time(now, timedelta(minutes=-minutes))
    if mode == AWAY:
        return replace(
            prev,
            mode=AWAY,
            since=now,
            return_input_after=_shift_time(now, timedelta(seconds=FORCE_GRACE_S)),
            streak_start=None,
            absent_since=ago,
        )
    if mode == FOCUSED:
        return replace(
            prev, mode=FOCUSED, since=now, streak_start=ago, absent_since=None,
            input_observed_at=None, return_input_after=None,
        )
    if mode == ACTIVE:
        return replace(prev, mode=ACTIVE, since=now, streak_start=None, absent_since=None, return_input_after=None)
    raise ValueError(f"알 수 없는 활동 상태: {mode}")


def choose_reaction(
    event: ActivityEvent, activity: ActivityState, policy: IdlePolicy
) -> Optional[Tuple[IdleTrigger, Dict[str, str]]]:
    if event.kind == RETURN_ID:
        if event.duration_s < policy.return_greet_s:
            return None
        return RETURN_TRIGGER, {"away": describe_duration(event.duration_s)}
    if event.kind == FOCUS_END_ID:
        if not policy.focus_end_talk or activity.face is False:
            return None
        return FOCUS_END_TRIGGER, {"focus": describe_duration(event.duration_s)}
    return None


def reaction_blocked_reason(
    now: datetime, state: IdleState, policy: IdlePolicy, trigger: IdleTrigger, busy: bool = False
) -> Optional[str]:
    if not policy.enabled:
        return "disabled"
    if busy:
        return "busy"
    if trigger.id != RETURN_ID:
        return _quiet_reason(now, state, policy)
    returns = [t for t, tid in state.history if tid == RETURN_ID]
    if any(_elapsed_s(now, t) < policy.return_min_gap_s for t in returns):
        return "return_gap"
    today = logical_day(now)
    if sum(1 for t in returns if logical_day(t) == today) >= policy.max_returns_per_day:
        return "return_daily_limit"
    return None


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


def _fill(
    template: str, now: datetime, state: IdleState, values: Optional[Mapping[str, str]] = None
) -> str:
    last = _last_activity(state) or state.connected_at
    return template.format(
        clock=describe_clock(now),
        quiet=describe_duration(_elapsed_s(now, last)),
        **(values or {}),
    )


def situation_block(
    trigger: IdleTrigger, now: datetime, state: IdleState, values: Optional[Mapping[str, str]] = None
) -> str:
    return f"{PROACTIVE_HEADER}\n- {_fill(trigger.situation, now, state, values)}\n{PROACTIVE_RULES}"


def render_cue(
    trigger: IdleTrigger, now: datetime, state: IdleState, values: Optional[Mapping[str, str]] = None
) -> str:
    return _fill(trigger.cue, now, state, values)


def _parse_fake_now(raw: str, started_at: Optional[datetime] = None) -> Optional[datetime]:
    raw = raw.strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%H:%M"):
        try:
            parsed = datetime.strptime(raw, fmt)
        except ValueError:
            continue
        if fmt == "%H:%M":
            parsed = datetime.combine((started_at or datetime.now()).date(), parsed.time())
        return parsed
    raise ValueError(f"IDLE_FAKE_NOW 형식 오류: {raw!r} (예: 2026-10-13 02:30 또는 02:30)")


class IdleClock:
    def __init__(
        self,
        fake_now: Optional[datetime] = None,
        *,
        started_at: Optional[datetime] = None,
        started_monotonic: Optional[float] = None,
    ):
        self._fake = fake_now is not None
        self._started_at = fake_now if self._fake else (started_at or datetime.now())
        self._started_monotonic = monotonic() if started_monotonic is None else started_monotonic

    def now(self) -> datetime:
        elapsed_at = self._started_at + timedelta(seconds=monotonic() - self._started_monotonic)
        civil_now = elapsed_at if self._fake else datetime.now()
        return _ClockTime.with_elapsed(civil_now, elapsed_at)


def _env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").lower() == "true"


def _env_seconds(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def load_policy() -> IdlePolicy:
    base = IdlePolicy(
        enabled=_env_flag("IDLE_ENABLED", True),
        activity_enabled=_env_flag("IDLE_ACTIVITY", True),
        focus_end_talk=_env_flag("IDLE_FOCUS_END_TALK", True),
    )
    if not base.enabled and not base.activity_enabled:
        return base
    return replace(
        base,
        away_s=_env_seconds("IDLE_AWAY_S", base.away_s),
        focus_s=_env_seconds("IDLE_FOCUS_S", base.focus_s),
        focus_break_s=_env_seconds("IDLE_FOCUS_BREAK_S", base.focus_break_s),
        return_greet_s=_env_seconds("IDLE_RETURN_GREET_S", base.return_greet_s),
    )


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _LastInputInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    _user32 = ctypes.WinDLL("user32")
    _kernel32 = ctypes.WinDLL("kernel32")
    _kernel32.GetTickCount.restype = wintypes.DWORD

    def system_input_idle_s() -> Optional[float]:
        info = _LastInputInfo()
        info.cbSize = ctypes.sizeof(info)
        if not _user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return ((_kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0

else:

    def system_input_idle_s() -> Optional[float]:
        return None


_clock: Optional[IdleClock] = None


def get_idle_clock() -> IdleClock:
    global _clock
    if _clock is None:
        _clock = IdleClock(
            _parse_fake_now(os.getenv("IDLE_FAKE_NOW", ""), _STARTED_AT),
            started_at=_STARTED_AT,
            started_monotonic=_STARTED_MONOTONIC,
        )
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
    activity = state.activity
    streak_end = activity.last_input_at
    if activity.mode == FOCUSED and activity.input_observed_at is None:
        streak_end = activity.since

    def fmt(t: Optional[datetime]) -> Optional[str]:
        return t.isoformat(timespec="seconds") if t is not None else None

    def minutes_since(t: Optional[datetime]) -> Optional[float]:
        return round(_elapsed_s(now, t) / 60, 1) if t is not None else None

    return {
        "activity": {
            "mode": activity.mode,
            "since": fmt(activity.since),
            "last_input_at": fmt(activity.last_input_at),
            "input_idle_min": minutes_since(activity.last_input_at),
            "face": activity.face,
            "streak_min": (
                round(max(0.0, _elapsed_s(streak_end, activity.streak_start)) / 60, 1)
                if streak_end is not None and activity.streak_start is not None else None
            ),
            "away_min": minutes_since(activity.absent_since),
            "return_blocked": reaction_blocked_reason(now, state, policy, RETURN_TRIGGER, busy),
        },
        "now": fmt(now),
        "last_user_at": fmt(state.last_user_at),
        "last_miku_at": fmt(state.last_miku_at),
        "unanswered": state.unanswered,
        "history": [{"at": fmt(t), "trigger": tid} for t, tid in state.history],
        "blocked": blocked_reason(now, state, policy, busy),
        "next_trigger": trigger.id if trigger else None,
    }
