import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from routers.chat import speak_proactively
from routers.vision import require_miku_client
from services.idle_service import (
    ACTIVITY_MODES,
    AWAY,
    FOCUSED,
    TRIGGERS,
    active_sessions,
    find_trigger,
    forced_activity,
    get_idle_clock,
    load_policy,
    state_snapshot,
)

router = APIRouter(prefix="/api/idle", tags=["idle"])
logger = logging.getLogger(__name__)

_pending: set = set()


@router.get("/state")
async def idle_state():
    policy = load_policy()
    now = get_idle_clock().now()
    return {
        "enabled": policy.enabled,
        "activity_enabled": policy.activity_enabled,
        "now": now.isoformat(timespec="seconds"),
        "triggers": [t.id for t in TRIGGERS],
        "thresholds": {
            "away_s": policy.away_s,
            "face_absent_s": policy.face_absent_s,
            "focus_s": policy.focus_s,
            "focus_break_s": policy.focus_break_s,
            "return_greet_s": policy.return_greet_s,
            "return_min_gap_s": policy.return_min_gap_s,
            "max_returns_per_day": policy.max_returns_per_day,
            "focus_end_talk": policy.focus_end_talk,
        },
        "sessions": [
            state_snapshot(now, s.idle, policy, s.busy) for s in active_sessions()
        ],
    }


async def _fire(session, trigger, policy) -> None:
    try:
        await speak_proactively(session, trigger, policy)
    except Exception:
        logger.exception("선제 발화 실패 (%s)", trigger.id)


@router.post("/trigger", dependencies=[Depends(require_miku_client)])
async def idle_trigger(trigger: str):
    found = find_trigger(trigger)
    if found is None:
        raise HTTPException(
            status_code=404,
            detail=f"알 수 없는 트리거: {trigger} (가능: {', '.join(t.id for t in TRIGGERS)})",
        )
    policy = load_policy()
    sessions = active_sessions()
    ready = [s for s in sessions if not s.busy]
    for session in ready:
        task = asyncio.create_task(_fire(session, found, policy))
        _pending.add(task)
        task.add_done_callback(_pending.discard)
    return {"trigger": found.id, "fired": len(ready), "skipped_busy": len(sessions) - len(ready)}


@router.post("/activity", dependencies=[Depends(require_miku_client)])
async def idle_activity(state: str, minutes: Optional[float] = None):
    if state not in ACTIVITY_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"알 수 없는 활동 상태: {state} (가능: {', '.join(ACTIVITY_MODES)})",
        )
    policy = load_policy()
    if minutes is None:
        minutes = {AWAY: 30.0, FOCUSED: policy.focus_s / 60 + 1}.get(state, 0.0)
    if minutes < 0:
        raise HTTPException(status_code=400, detail="minutes는 0 이상이어야 합니다.")
    now = get_idle_clock().now()
    sessions = active_sessions()
    for session in sessions:
        session.idle.activity = forced_activity(session.idle.activity, state, now, minutes)
    return {"state": state, "minutes": minutes, "sessions": len(sessions)}
