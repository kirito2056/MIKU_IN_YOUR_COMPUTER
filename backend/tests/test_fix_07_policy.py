from unittest.mock import patch

from services.idle_service import IdlePolicy, find_trigger, load_policy


def test_disabled_activity_ignores_malformed_thresholds():
    with patch.dict("os.environ", {
        "IDLE_ENABLED": "false",
        "IDLE_ACTIVITY": "false",
        "IDLE_AWAY_S": "5 minutes",
        "IDLE_FOCUS_S": "120",
        "IDLE_FOCUS_BREAK_S": "3 minutes",
        "IDLE_RETURN_GREET_S": "10 minutes",
    }):
        policy = load_policy()

    assert not policy.enabled
    assert not policy.activity_enabled
    assert policy.away_s == IdlePolicy().away_s
    assert policy.focus_s == IdlePolicy().focus_s


def test_enabled_activity_uses_defaults_for_malformed_thresholds():
    with patch.dict("os.environ", {
        "IDLE_ACTIVITY": "true",
        "IDLE_AWAY_S": "5 minutes",
        "IDLE_FOCUS_S": "120",
    }):
        policy = load_policy()

    assert policy.away_s == IdlePolicy().away_s
    assert policy.focus_s == 120


def test_meal_prompts_consult_conversation_for_meal_status():
    for trigger_id in ("lunch", "dinner"):
        trigger = find_trigger(trigger_id)
        assert "먹었는지 모르면" in trigger.situation
        assert "밥 얘기를 안 했어" not in trigger.situation
        assert "밥 얘기 없이" not in trigger.cue
