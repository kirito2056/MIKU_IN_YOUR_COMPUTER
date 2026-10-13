import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException

from routers.chat import speak_proactively
from routers.vision import require_miku_client
from services.idle_service import (
    TRIGGERS,
    active_sessions,
    find_trigger,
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
        "now": now.isoformat(timespec="seconds"),
        "triggers": [t.id for t in TRIGGERS],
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
