import unittest
from datetime import datetime, time, timedelta
from unittest.mock import patch

from services.idle_service import (
    IdleClock,
    IdlePolicy,
    IdleState,
    _parse_fake_now,
    blocked_reason,
    choose_trigger,
    describe_clock,
    describe_duration,
    find_trigger,
    in_window,
    logical_day,
    render_cue,
    situation_block,
)

POLICY = IdlePolicy()


def at(hour: int, minute: int = 0, day: int = 13) -> datetime:
    return datetime(2026, 10, day, hour, minute)


def state_with_user(last_user: datetime) -> IdleState:
    state = IdleState(connected_at=last_user - timedelta(hours=1))
    state.on_user(last_user)
    return state


class WindowTest(unittest.TestCase):
    def test_plain_window(self):
        self.assertTrue(in_window(at(12, 0), time(12, 0), time(13, 30)))
        self.assertTrue(in_window(at(13, 29), time(12, 0), time(13, 30)))
        self.assertFalse(in_window(at(13, 30), time(12, 0), time(13, 30)))
        self.assertFalse(in_window(at(11, 59), time(12, 0), time(13, 30)))

    def test_wrapping_window(self):
        self.assertTrue(in_window(at(23, 59), time(9, 0), time(0, 0)))
        self.assertTrue(in_window(at(9, 0), time(9, 0), time(0, 0)))
        self.assertFalse(in_window(at(0, 30), time(9, 0), time(0, 0)))
        self.assertTrue(in_window(at(1, 0), time(22, 0), time(2, 0)))

    def test_logical_day_starts_at_five(self):
        self.assertEqual(logical_day(at(2, 30, day=14)), at(12).date())
        self.assertEqual(logical_day(at(5, 0, day=14)), at(12, day=14).date())


class TriggerChoiceTest(unittest.TestCase):
    def test_late_night(self):
        state = state_with_user(at(2, 20))
        self.assertEqual(choose_trigger(at(2, 35), state, POLICY).id, "late_night")

    def test_late_night_needs_recent_user(self):
        state = state_with_user(at(0, 30))
        self.assertIsNone(choose_trigger(at(2, 35), state, POLICY))

    def test_lunch_and_dinner(self):
        self.assertEqual(choose_trigger(at(12, 20), state_with_user(at(11, 50)), POLICY).id, "lunch")
        self.assertEqual(choose_trigger(at(18, 40), state_with_user(at(18, 0)), POLICY).id, "dinner")

    def test_meal_needs_trigger_quiet(self):
        self.assertIsNone(choose_trigger(at(12, 20), state_with_user(at(12, 8)), POLICY))

    def test_long_quiet(self):
        state = state_with_user(at(14, 0))
        self.assertIsNone(choose_trigger(at(15, 0), state, POLICY))
        self.assertEqual(choose_trigger(at(15, 31), state, POLICY).id, "long_quiet")

    def test_long_quiet_gives_up_on_absent_master(self):
        state = state_with_user(at(9, 0))
        self.assertIsNone(choose_trigger(at(14, 0), state, POLICY))

    def test_nothing_outside_windows(self):
        self.assertIsNone(choose_trigger(at(7, 0), state_with_user(at(5, 0)), POLICY))


class LimitTest(unittest.TestCase):
    def test_disabled(self):
        state = state_with_user(at(12, 0))
        self.assertEqual(blocked_reason(at(12, 30), state, IdlePolicy(enabled=False)), "disabled")
        self.assertIsNone(choose_trigger(at(12, 30), state, IdlePolicy(enabled=False)))

    def test_no_user_yet(self):
        state = IdleState(connected_at=at(11, 0))
        self.assertEqual(blocked_reason(at(12, 30), state, POLICY), "no_user_yet")

    def test_busy(self):
        state = state_with_user(at(12, 0))
        self.assertEqual(blocked_reason(at(12, 30), state, POLICY, busy=True), "busy")
        self.assertIsNone(choose_trigger(at(12, 30), state, POLICY, busy=True))

    def test_recent_miku_speech_counts_as_activity(self):
        state = state_with_user(at(11, 0))
        state.on_miku(at(12, 25))
        self.assertEqual(blocked_reason(at(12, 30), state, POLICY), "recent_activity")

    def test_unanswered_blocks_until_master_speaks(self):
        state = state_with_user(at(11, 50))
        state.on_proactive(at(12, 20), "lunch")
        self.assertEqual(blocked_reason(at(18, 40), state, POLICY), "unanswered")
        state.on_user(at(18, 0))
        self.assertEqual(choose_trigger(at(18, 40), state, POLICY).id, "dinner")

    def test_hourly_limit(self):
        state = state_with_user(at(11, 0))
        state.on_proactive(at(11, 50), "long_quiet")
        state.on_user(at(11, 51))
        self.assertEqual(blocked_reason(at(12, 45), state, POLICY), "hourly_limit")
        self.assertEqual(choose_trigger(at(12, 51), state, POLICY).id, "lunch")

    def test_daily_limit(self):
        state = state_with_user(at(9, 0))
        for hour in (9, 11, 13, 15):
            state.on_proactive(at(hour, 30), "long_quiet")
        state.on_user(at(17, 0))
        self.assertEqual(blocked_reason(at(18, 40), state, POLICY), "daily_limit")
        self.assertEqual(choose_trigger(at(12, 20, day=14), state_with_user(at(12, 0, day=14)), POLICY).id, "lunch")

    def test_daily_limit_resets_on_logical_day(self):
        state = state_with_user(at(9, 0))
        for hour in (9, 11, 13, 15):
            state.on_proactive(at(hour, 30), "long_quiet")
        state.on_user(at(2, 10, day=14))
        self.assertEqual(blocked_reason(at(2, 40, day=14), state, POLICY), "daily_limit")
        state.on_user(at(5, 0, day=14))
        self.assertIsNone(blocked_reason(at(5, 20, day=14), state, POLICY))

    def test_same_trigger_once_per_day(self):
        state = state_with_user(at(12, 0))
        state.on_proactive(at(12, 20), "lunch")
        state.on_user(at(12, 21))
        self.assertIsNone(choose_trigger(at(13, 25), state, POLICY))
        tomorrow = state_with_user(at(11, 50, day=14))
        tomorrow.history.extend(state.history)
        self.assertEqual(choose_trigger(at(12, 20, day=14), tomorrow, POLICY).id, "lunch")

    def test_late_night_after_midnight_is_same_night(self):
        state = state_with_user(at(2, 0, day=14))
        state.on_proactive(at(2, 20, day=14), "late_night")
        state.on_user(at(3, 25, day=14))
        self.assertIsNone(choose_trigger(at(3, 40, day=14), state, POLICY))

    def test_long_quiet_can_repeat_after_reply(self):
        state = state_with_user(at(14, 0))
        state.on_proactive(at(15, 31), "long_quiet")
        state.on_user(at(15, 35))
        self.assertEqual(choose_trigger(at(17, 10), state, POLICY).id, "long_quiet")


class TextTest(unittest.TestCase):
    def test_describe_clock(self):
        self.assertEqual(describe_clock(at(2, 30)), "새벽 2시 30분")
        self.assertEqual(describe_clock(at(12, 0)), "오후 12시")
        self.assertEqual(describe_clock(at(18, 5)), "저녁 6시 5분")
        self.assertEqual(describe_clock(at(23, 0)), "밤 11시")
        self.assertEqual(describe_clock(at(9, 0)), "오전 9시")

    def test_describe_duration(self):
        self.assertEqual(describe_duration(30), "1분")
        self.assertEqual(describe_duration(45 * 60), "45분")
        self.assertEqual(describe_duration(90 * 60), "1시간 30분")
        self.assertEqual(describe_duration(120 * 60), "2시간")

    def test_situation_block(self):
        state = state_with_user(at(14, 0))
        block = situation_block(find_trigger("long_quiet"), at(15, 40), state)
        self.assertIn("오후 3시 40분", block)
        self.assertIn("1시간 40분째", block)
        self.assertNotIn("{", block)

    def test_render_cue(self):
        state = state_with_user(at(14, 0))
        cue = render_cue(find_trigger("long_quiet"), at(15, 40), state)
        self.assertEqual(cue, "(지금은 오후 3시 40분. 마스터가 1시간 40분째 아무 말 없이 화면만 보고 있다)")
        self.assertIn("새벽 2시 30분", render_cue(find_trigger("late_night"), at(2, 30), state))


class ClockTest(unittest.TestCase):
    def test_parse_fake_now(self):
        self.assertIsNone(_parse_fake_now(""))
        self.assertEqual(_parse_fake_now("2026-10-13 02:30"), at(2, 30))
        self.assertEqual(_parse_fake_now("02:30").time(), time(2, 30))
        with self.assertRaises(ValueError):
            _parse_fake_now("새벽")

    def test_fake_clock_advances_from_fake_start(self):
        elapsed = timedelta(seconds=37)
        with patch("services.idle_service.monotonic") as real_clock:
            real_clock.return_value = 1000.0
            clock = IdleClock(at(2, 30))
            self.assertEqual(clock.now(), at(2, 30))
            real_clock.return_value = 1000.0 + elapsed.total_seconds()
            self.assertEqual(clock.now(), at(2, 30) + elapsed)


if __name__ == "__main__":
    unittest.main()
