from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from services import idle_service


@pytest.mark.parametrize("wall_jump_s", [3600, -3600])
@pytest.mark.parametrize("hour, trigger_id", [(11, "lunch"), (17, "dinner")])
def test_wall_clock_adjustment_preserves_away_state(monkeypatch, wall_jump_s, hour, trigger_id):
    started_at = datetime(2026, 10, 13, hour, 30)
    elapsed = [100.0]
    policy = idle_service.IdlePolicy()
    monkeypatch.setattr(idle_service, "monotonic", lambda: elapsed[0])
    with patch.object(idle_service, "datetime") as wall_clock:
        wall_clock.now.return_value = started_at
        clock = idle_service.IdleClock()
        away, event = idle_service.next_activity(
            idle_service.ActivityState(),
            idle_service.ActivitySample(clock.now(), 600, None),
            policy,
        )
        assert away.mode == idle_service.AWAY
        assert event is None
        elapsed[0] += 60
        civil_now = started_at + timedelta(seconds=60 + wall_jump_s)
        wall_clock.now.return_value = civil_now
        now = clock.now()
        state, event = idle_service.next_activity(
            away,
            idle_service.ActivitySample(now, 660, None),
            policy,
        )

    assert now == civil_now
    assert now.isoformat() == civil_now.isoformat()
    assert state.mode == idle_service.AWAY
    assert idle_service._elapsed_s(state.last_input_at, away.last_input_at) == 0
    assert idle_service._elapsed_s(now, state.absent_since) == 660
    assert event is None
    trigger = idle_service.find_trigger(trigger_id)
    assert idle_service.in_window(now, trigger.start, trigger.end) == (wall_jump_s > 0)
    snapshot = idle_service.state_snapshot(
        now, idle_service.IdleState(connected_at=now, activity=state), policy, False,
    )
    assert snapshot["activity"]["away_min"] == 11
    assert snapshot["activity"]["input_idle_min"] == 11
    assert snapshot["now"] == civil_now.isoformat(timespec="seconds")


def test_quiet_and_return_limits_use_elapsed_time_after_backward_clock_change(monkeypatch):
    started_at = datetime(2026, 10, 13, 12)
    elapsed = [100.0]
    monkeypatch.setattr(idle_service, "monotonic", lambda: elapsed[0])
    with patch.object(idle_service, "datetime") as wall_clock:
        wall_clock.now.return_value = started_at
        clock = idle_service.IdleClock()
        state = idle_service.IdleState(connected_at=clock.now())
        state.on_miku(clock.now())
        elapsed[0] += 600
        wall_clock.now.return_value = started_at - timedelta(minutes=50)
        state.on_user(clock.now())
        state.on_proactive(clock.now(), idle_service.RETURN_ID)
        state.unanswered = 0
        elapsed[0] += 1200
        wall_clock.now.return_value = started_at - timedelta(minutes=30)
        now = clock.now()

    assert idle_service._last_activity(state) == state.last_user_at
    assert idle_service._later(state.connected_at, state.last_user_at) == state.last_user_at
    assert idle_service._quiet_reason(now, state, idle_service.IdlePolicy()) == "hourly_limit"
    assert idle_service.reaction_blocked_reason(
        now, state, idle_service.IdlePolicy(), idle_service.RETURN_TRIGGER,
    ) == "return_gap"
    cue = idle_service.render_cue(idle_service.find_trigger("long_quiet"), now, state)
    assert "20분째" in cue
    assert idle_service.describe_clock(now) in cue


@pytest.mark.parametrize("fake_now", ["2026-10-13 12:00", "12:00"])
@pytest.mark.parametrize("before_lookup_s", [1800, 86400 + 1800])
def test_fake_clock_includes_time_before_first_lookup(monkeypatch, fake_now, before_lookup_s):
    fake_start = datetime(2026, 10, 13, 12)
    elapsed = [100.0 + before_lookup_s]
    monkeypatch.setenv("IDLE_FAKE_NOW", fake_now)
    monkeypatch.setattr(idle_service, "_clock", None)
    monkeypatch.setattr(idle_service, "_STARTED_AT", datetime(2026, 10, 13, 9))
    monkeypatch.setattr(idle_service, "_STARTED_MONOTONIC", 100.0)
    monkeypatch.setattr(idle_service, "monotonic", lambda: elapsed[0])

    clock = idle_service.get_idle_clock()
    assert clock.now() == fake_start + timedelta(seconds=before_lookup_s)
    elapsed[0] += 60
    assert idle_service.get_idle_clock().now() == fake_start + timedelta(seconds=before_lookup_s + 60)
