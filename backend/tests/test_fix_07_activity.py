from datetime import datetime, timedelta

from services.idle_service import (
    ACTIVE,
    AWAY,
    FOCUSED,
    RETURN_ID,
    UNKNOWN,
    ActivitySample,
    ActivityState,
    IdlePolicy,
    IdleState,
    forced_activity,
    next_activity,
    state_snapshot,
)


START = datetime(2026, 10, 14, 13)
POLICY = IdlePolicy()


def observe(state, seconds, idle, face=True):
    return next_activity(
        state, ActivitySample(START + timedelta(seconds=seconds), idle, face), POLICY
    )


def typing_until(seconds, face=True):
    state = ActivityState()
    for elapsed in range(0, seconds + 1, 2):
        state, _ = observe(state, elapsed, 0, face)
    return state


def test_away_returns_when_unknown_face_becomes_visible():
    state, _ = observe(ActivityState(), 0, 0, None)
    state, _ = observe(state, 600, 600, None)
    assert state.mode == AWAY

    state, event = observe(state, 602, 602, True)

    assert state.mode == ACTIVE
    assert event.kind == RETURN_ID
    assert event.duration_s == 602


def test_long_observation_gap_does_not_extend_focus():
    state = typing_until(600)

    state, event = observe(state, 4200, 0)

    assert state.mode == ACTIVE
    assert state.streak_start == START + timedelta(seconds=4200)
    assert event is None


def test_webcam_expiration_does_not_backdate_absence_to_old_input():
    state, _ = observe(ActivityState(), 0, 0)
    for elapsed in range(2, 3601, 2):
        state, _ = observe(state, elapsed, elapsed)

    state, event = observe(state, 3602, 3602, None)
    assert state.mode == ACTIVE
    assert event is None

    state, event = observe(state, 3604, 0, None)
    assert state.mode == ACTIVE
    assert event is None


def test_webcam_expiration_counts_absence_from_last_seen_face():
    state, _ = observe(ActivityState(), 0, 0)
    state, _ = observe(state, 3600, 3600)
    for elapsed in range(3602, 3903, 2):
        state, _ = observe(state, elapsed, elapsed, None)
    assert state.mode == AWAY
    assert state.absent_since >= START + timedelta(seconds=3600)

    state, event = observe(state, 3904, 0, None)
    assert state.mode == ACTIVE
    assert event.kind == RETURN_ID
    assert event.duration_s <= 304


def test_missing_input_sample_keeps_focus_and_last_input():
    state = typing_until(46 * 60)
    assert state.mode == FOCUSED
    last_input = state.last_input_at
    streak_start = state.streak_start

    state, event = observe(state, 46 * 60 + 2, None)

    assert state.mode == FOCUSED
    assert state.last_input_at == last_input
    assert state.streak_start == streak_start
    assert event is None
    state, event = observe(state, 46 * 60 + 4, 0)
    assert state.mode == FOCUSED
    assert event is None


def test_trailing_idle_does_not_complete_focus_threshold():
    state = typing_until(43 * 60)
    for elapsed in range(43 * 60 + 2, 46 * 60 + 1, 2):
        state, event = observe(state, elapsed, elapsed - 43 * 60)
        assert state.mode == ACTIVE
        assert event is None
        if elapsed == 45 * 60:
            now = START + timedelta(seconds=elapsed)
            snapshot = state_snapshot(now, IdleState(connected_at=START, activity=state), POLICY, False)
            assert snapshot["activity"]["streak_min"] == 43


def test_single_input_dropout_after_typing_with_no_face_does_not_start_absence():
    state = typing_until(46 * 60, face=False)
    state, event = observe(state, 46 * 60 + 2, None, False)
    assert state.mode == FOCUSED
    assert event is None


def test_unknown_sample_preserves_pending_away_return():
    state, _ = observe(ActivityState(), 0, None, False)
    state, _ = observe(state, 600, None, False)
    assert state.mode == AWAY
    absent_since = state.absent_since

    state, event = observe(state, 602, None, None)
    assert state.mode == UNKNOWN
    assert state.absent_since == absent_since
    assert event is None

    state, event = observe(state, 604, None, True)
    assert state.mode == ACTIVE
    assert event.kind == RETURN_ID
    assert event.duration_s == 604


def test_initial_unknown_then_visible_does_not_emit_return():
    state, _ = observe(ActivityState(), 0, None, None)
    state, event = observe(state, 2, None, True)
    assert state.mode == ACTIVE
    assert event is None


def test_input_during_unknown_interval_returns_from_original_absence():
    state, _ = observe(ActivityState(), 0, 600, None)
    unknown, _ = observe(state, 30, None, None)
    state, event = observe(unknown, 60, 660, None)
    assert state.mode == AWAY
    assert event is None

    state, event = observe(unknown, 60, 40, None)
    assert state.mode == ACTIVE
    assert event.kind == RETURN_ID
    assert event.duration_s == 660


def test_forced_away_since_is_current_time_and_input_grace_still_applies():
    state = forced_activity(ActivityState(), AWAY, START, 30)
    assert state.since == START

    state, event = observe(state, 2, 0.5, None)
    assert state.mode == AWAY
    assert event is None

    state, event = observe(state, 10, 0.5, None)
    assert state.mode == ACTIVE
    assert event.kind == RETURN_ID


def test_forced_focus_snapshot_shows_requested_duration_before_next_sample():
    state, _ = observe(ActivityState(), 0, 0)
    now = START + timedelta(hours=1)
    state = forced_activity(state, FOCUSED, now, 50)
    snapshot = state_snapshot(now, IdleState(connected_at=START, activity=state), POLICY, False)
    assert snapshot["activity"]["streak_min"] == 50
    assert state.last_input_at == START
