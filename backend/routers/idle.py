import asyncio
import logging
import math
from datetime import timedelta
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


async def _fire(session, trigger, policy, started) -> None:
    if session.busy:
        started.set_result("busy")
        return
    try:
        await speak_proactively(session, trigger, policy, started=started)
    except Exception:
        logger.exception("선제 발화 실패 (%s)", trigger.id)


def _schedule_trigger(session, trigger, policy):
    started = asyncio.get_running_loop().create_future()
    task = asyncio.create_task(_fire(session, trigger, policy, started))
    session.tasks.add(task)

    def finished(task):
        session.tasks.discard(task)
        if not started.done():
            started.set_result(None)

    task.add_done_callback(finished)
    return started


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
    starts = [_schedule_trigger(session, found, policy) for session in ready]
    results = await asyncio.shield(asyncio.gather(*starts))
    return {
        "trigger": found.id,
        "fired": results.count("fired"),
        "skipped_busy": len(sessions) - len(ready) + results.count("busy"),
    }


@router.post("/activity", dependencies=[Depends(require_miku_client)])
async def idle_activity(state: str, minutes: Optional[float] = None):
    if state not in ACTIVITY_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"알 수 없는 활동 상태: {state} (가능: {', '.join(ACTIVITY_MODES)})",
        )
    policy = load_policy()
    if not policy.activity_enabled:
        raise HTTPException(status_code=409, detail="활동 감지가 비활성화되어 있습니다.")
    if minutes is None:
        minutes = {AWAY: 30.0, FOCUSED: policy.focus_s / 60 + 1}.get(state, 0.0)
    if not math.isfinite(minutes) or minutes < 0:
        raise HTTPException(status_code=400, detail="minutes는 유한한 0 이상의 값이어야 합니다.")
    now = get_idle_clock().now()
    try:
        now - timedelta(minutes=minutes)
    except (OverflowError, ValueError):
        raise HTTPException(status_code=400, detail="minutes가 허용 날짜 범위를 벗어났습니다.")
    sessions = active_sessions()
    for session in sessions:
        session.idle.activity = forced_activity(session.idle.activity, state, now, minutes)
    return {"state": state, "minutes": minutes, "sessions": len(sessions)}
