import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException

from routers import idle
from services.idle_service import AWAY, ActivityState, IdlePolicy


def test_disabled_activity_rejects_forcing_without_changing_session():
    activity = ActivityState()
    session = SimpleNamespace(idle=SimpleNamespace(activity=activity))
    with mock.patch.object(idle, "load_policy", return_value=IdlePolicy(activity_enabled=False)), mock.patch.object(
        idle, "active_sessions", return_value=[session]
    ):
        with pytest.raises(HTTPException) as caught:
            asyncio.run(idle.idle_activity(AWAY, 30))
    assert caught.value.status_code == 409
    assert session.idle.activity is activity


@pytest.mark.parametrize("minutes", [-1, float("nan"), float("inf"), float("-inf"), 1e10, 1e308])
@pytest.mark.parametrize("connected", [False, True])
def test_invalid_minutes_returns_client_error_without_changing_session(minutes, connected):
    activity = ActivityState()
    session = SimpleNamespace(idle=SimpleNamespace(activity=activity))
    clock = SimpleNamespace(now=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    with mock.patch.object(idle, "load_policy", return_value=IdlePolicy(activity_enabled=True)), mock.patch.object(
        idle, "active_sessions", return_value=[session] if connected else []
    ), mock.patch.object(idle, "get_idle_clock", return_value=clock):
        with pytest.raises(HTTPException) as caught:
            asyncio.run(idle.idle_activity(AWAY, minutes))
    assert caught.value.status_code == 400
    assert session.idle.activity is activity


def test_valid_minutes_still_forces_activity():
    session = SimpleNamespace(idle=SimpleNamespace(activity=ActivityState()))
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    clock = SimpleNamespace(now=lambda: now)
    with mock.patch.object(idle, "load_policy", return_value=IdlePolicy(activity_enabled=True)), mock.patch.object(
        idle, "active_sessions", return_value=[session]
    ), mock.patch.object(idle, "get_idle_clock", return_value=clock):
        result = asyncio.run(idle.idle_activity(AWAY, 30))
    assert result == {"state": AWAY, "minutes": 30, "sessions": 1}
    assert session.idle.activity.mode == AWAY
    assert (now - session.idle.activity.absent_since).total_seconds() == 1800
