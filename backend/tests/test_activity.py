import unittest
from datetime import datetime, timedelta

from services.idle_service import (
    ACTIVE,
    AWAY,
    FOCUS_END_ID,
    FOCUS_END_TRIGGER,
    FOCUSED,
    RETURN_ID,
    RETURN_TRIGGER,
    UNKNOWN,
    ActivityEvent,
    ActivitySample,
    ActivityState,
    IdlePolicy,
    IdleState,
    blocked_reason,
    choose_reaction,
    choose_trigger,
    forced_activity,
    next_activity,
    reaction_blocked_reason,
    render_cue,
    situation_block,
)

POLICY = IdlePolicy()
START = datetime(2026, 10, 14, 13, 0)


class Sim:
    def __init__(self, policy: IdlePolicy = POLICY, face=None):
        self.policy = policy
        self.now = START
        self.last_input = START
        self.face = face
        self.state = ActivityState()
        self.events = []

    def step(self, seconds: float = 2, typing: bool = False, face="keep"):
        self.now += timedelta(seconds=seconds)
        if typing:
            self.last_input = self.now
        if face != "keep":
            self.face = face
        sample = ActivitySample(
            now=self.now,
            input_idle_s=(self.now - self.last_input).total_seconds(),
            face=self.face,
        )
        self.state, event = next_activity(self.state, sample, self.policy)
        if event is not None:
            self.events.append(event)
        return event

    def run(self, seconds: float, typing: bool = False, tick: float = 10):
        elapsed = 0.0
        while elapsed < seconds:
            self.step(tick, typing=typing)
            elapsed += tick


class DetectionTest(unittest.TestCase):
    def test_unknown_without_any_source(self):
        state, event = next_activity(ActivityState(), ActivitySample(START, None, None), POLICY)
        self.assertEqual(state.mode, UNKNOWN)
        self.assertIsNone(event)

    def test_active_while_typing(self):
        sim = Sim()
        sim.run(600, typing=True)
        self.assertEqual(sim.state.mode, ACTIVE)

    def test_away_after_input_stops(self):
        sim = Sim()
        sim.step(typing=True)
        sim.run(290)
        self.assertEqual(sim.state.mode, ACTIVE)
        sim.run(20)
        self.assertEqual(sim.state.mode, AWAY)
        self.assertEqual(sim.state.absent_since, sim.last_input)

    def test_face_keeps_master_present(self):
        sim = Sim(face=True)
        sim.step(typing=True)
        sim.run(3600)
        self.assertEqual(sim.state.mode, ACTIVE)

    def test_face_absence_needs_its_own_time(self):
        sim = Sim(face=True)
        sim.step(typing=True)
        sim.run(400)
        sim.step(face=False)
        self.assertEqual(sim.state.mode, ACTIVE)
        sim.run(60)
        self.assertEqual(sim.state.mode, AWAY)
        self.assertGreater(sim.state.absent_since, sim.last_input)

    def test_face_only_away(self):
        state = ActivityState()
        for seconds, expected_mode in ((0, ACTIVE), (60, ACTIVE), (299, ACTIVE), (300, AWAY)):
            state, event = next_activity(
                state, ActivitySample(START + timedelta(seconds=seconds), None, False), POLICY
            )
            self.assertEqual(state.mode, expected_mode)
            self.assertIsNone(event)
        self.assertEqual(state.absent_since, START)

    def test_return_by_input(self):
        sim = Sim()
        sim.step(typing=True)
        sim.run(1800)
        self.assertEqual(sim.state.mode, AWAY)
        event = sim.step(typing=True)
        self.assertEqual(sim.state.mode, ACTIVE)
        self.assertEqual(event.kind, RETURN_ID)
        self.assertEqual(event.duration_s, 1802)

    def test_return_by_face(self):
        sim = Sim(face=False)
        sim.step(typing=True)
        sim.run(900)
        self.assertEqual(sim.state.mode, AWAY)
        event = sim.step(face=True)
        self.assertEqual(event.kind, RETURN_ID)
        self.assertEqual(sim.state.mode, ACTIVE)

    def test_focus_after_long_streak(self):
        sim = Sim()
        sim.run(44 * 60, typing=True)
        self.assertEqual(sim.state.mode, ACTIVE)
        sim.run(2 * 60, typing=True)
        self.assertEqual(sim.state.mode, FOCUSED)

    def test_short_pause_keeps_streak(self):
        sim = Sim()
        sim.run(30 * 60, typing=True)
        sim.run(120)
        sim.run(20 * 60, typing=True)
        self.assertEqual(sim.state.mode, FOCUSED)

    def test_long_pause_resets_streak(self):
        sim = Sim()
        sim.run(30 * 60, typing=True)
        sim.run(200)
        sim.run(20 * 60, typing=True)
        self.assertEqual(sim.state.mode, ACTIVE)

    def test_focus_end_event(self):
        sim = Sim()
        sim.run(60 * 60, typing=True)
        self.assertEqual(sim.state.mode, FOCUSED)
        sim.run(170)
        self.assertEqual(sim.state.mode, FOCUSED)
        sim.run(20)
        self.assertEqual(sim.state.mode, ACTIVE)
        self.assertEqual([e.kind for e in sim.events], [FOCUS_END_ID])
        self.assertAlmostEqual(sim.events[0].duration_s, 3600, delta=15)


class ForcedTest(unittest.TestCase):
    def test_forced_away_ignores_input_before_grace(self):
        prev = ActivityState(mode=ACTIVE, since=START)
        state = forced_activity(prev, AWAY, START, 30)
        self.assertEqual(state.mode, AWAY)
        state, event = next_activity(state, ActivitySample(START + timedelta(seconds=2), 0.5, None), POLICY)
        self.assertEqual(state.mode, AWAY)
        self.assertIsNone(event)
        state, event = next_activity(state, ActivitySample(START + timedelta(seconds=10), 0.5, None), POLICY)
        self.assertEqual(state.mode, ACTIVE)
        self.assertEqual(event.kind, RETURN_ID)
        self.assertAlmostEqual(event.duration_s, 30 * 60 + 10, delta=1)

    def test_forced_focus_then_break(self):
        state = forced_activity(ActivityState(), FOCUSED, START, 50)
        state, event = next_activity(state, ActivitySample(START + timedelta(seconds=2), 1, None), POLICY)
        self.assertEqual(state.mode, FOCUSED)
        state, event = next_activity(state, ActivitySample(START + timedelta(seconds=200), 199, None), POLICY)
        self.assertEqual(state.mode, ACTIVE)
        self.assertEqual(event.kind, FOCUS_END_ID)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            forced_activity(ActivityState(), "sleep", START, 1)


class ReactionTest(unittest.TestCase):
    def test_short_absence_is_silent(self):
        self.assertIsNone(choose_reaction(ActivityEvent(RETURN_ID, 9 * 60), ActivityState(), POLICY))
        trigger, values = choose_reaction(ActivityEvent(RETURN_ID, 42 * 60), ActivityState(), POLICY)
        self.assertIs(trigger, RETURN_TRIGGER)
        self.assertEqual(values, {"away": "42분"})

    def test_focus_end_reaction(self):
        trigger, values = choose_reaction(ActivityEvent(FOCUS_END_ID, 75 * 60), ActivityState(), POLICY)
        self.assertIs(trigger, FOCUS_END_TRIGGER)
        self.assertEqual(values, {"focus": "1시간 15분"})
        self.assertIsNone(
            choose_reaction(ActivityEvent(FOCUS_END_ID, 75 * 60), ActivityState(face=False), POLICY)
        )
        self.assertIsNone(
            choose_reaction(
                ActivityEvent(FOCUS_END_ID, 75 * 60), ActivityState(), IdlePolicy(focus_end_talk=False)
            )
        )

    def test_texts_fill_values(self):
        state = IdleState(connected_at=START)
        block = situation_block(RETURN_TRIGGER, START, state, {"away": "42분"})
        self.assertIn("42분 동안 자리를 비웠다가", block)
        self.assertNotIn("{", block)
        cue = render_cue(FOCUS_END_TRIGGER, START, state, {"focus": "1시간"})
        self.assertEqual(cue, "(지금은 오후 1시. 마스터가 1시간 내내 쉬지 않고 집중하다가 방금 손을 멈추고 쉬고 있다)")


class LimitTest(unittest.TestCase):
    def test_l1_suppressed_while_away_or_focused(self):
        state = IdleState(connected_at=START)
        state.on_user(datetime(2026, 10, 14, 14, 0))
        at = datetime(2026, 10, 14, 15, 31)
        self.assertEqual(choose_trigger(at, state, POLICY).id, "long_quiet")
        for mode in (AWAY, FOCUSED):
            state.activity = ActivityState(mode=mode)
            self.assertEqual(blocked_reason(at, state, POLICY), mode)
            self.assertIsNone(choose_trigger(at, state, POLICY))
        state.activity = ActivityState(mode=UNKNOWN)
        self.assertEqual(choose_trigger(at, state, POLICY).id, "long_quiet")

    def test_return_ignores_l1_quiet_rules(self):
        state = IdleState(connected_at=START)
        state.on_user(START)
        state.on_proactive(START, "lunch")
        at = START + timedelta(minutes=40)
        self.assertEqual(blocked_reason(at, state, POLICY), "unanswered")
        self.assertIsNone(reaction_blocked_reason(at, state, POLICY, RETURN_TRIGGER))
        self.assertEqual(reaction_blocked_reason(at, state, POLICY, FOCUS_END_TRIGGER), "unanswered")
        self.assertEqual(reaction_blocked_reason(at, state, POLICY, RETURN_TRIGGER, busy=True), "busy")
        self.assertEqual(
            reaction_blocked_reason(at, state, IdlePolicy(enabled=False), RETURN_TRIGGER), "disabled"
        )

    def test_return_gap_and_daily_limit(self):
        state = IdleState(connected_at=START)
        state.on_proactive(START, RETURN_ID)
        self.assertEqual(
            reaction_blocked_reason(START + timedelta(minutes=20), state, POLICY, RETURN_TRIGGER), "return_gap"
        )
        self.assertIsNone(reaction_blocked_reason(START + timedelta(minutes=31), state, POLICY, RETURN_TRIGGER))
        for hours in (1, 2, 3):
            state.on_proactive(START + timedelta(hours=hours), RETURN_ID)
        self.assertEqual(
            reaction_blocked_reason(START + timedelta(hours=5), state, POLICY, RETURN_TRIGGER),
            "return_daily_limit",
        )
        tomorrow = START + timedelta(days=1)
        self.assertIsNone(reaction_blocked_reason(tomorrow, state, POLICY, RETURN_TRIGGER))

    def test_return_counts_toward_l1_limits(self):
        state = IdleState(connected_at=START)
        state.on_user(START)
        state.on_proactive(START + timedelta(minutes=50), RETURN_ID)
        state.on_user(START + timedelta(minutes=51))
        at = START + timedelta(minutes=105)
        self.assertEqual(blocked_reason(at, state, POLICY), "hourly_limit")

    def test_focus_end_follows_l1_limits(self):
        state = IdleState(connected_at=START)
        state.on_user(START)
        at = START + timedelta(minutes=5)
        self.assertEqual(reaction_blocked_reason(at, state, POLICY, FOCUS_END_TRIGGER), "recent_activity")
        self.assertIsNone(
            reaction_blocked_reason(START + timedelta(minutes=11), state, POLICY, FOCUS_END_TRIGGER)
        )


if __name__ == "__main__":
    unittest.main()
