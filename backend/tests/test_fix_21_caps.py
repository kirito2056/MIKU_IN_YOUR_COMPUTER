import pytest

from finetuning.cap_repetition import cap_motifs, cap_responses, parse_motif_caps


def record(user, *responses):
    messages = []
    for response in responses:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": response})
    return {"messages": messages}


@pytest.mark.parametrize("value", [":1", "   :1", "motif:-1"])
def test_invalid_motif_caps_are_rejected(value):
    with pytest.raises(ValueError):
        parse_motif_caps([value])


def test_negative_response_cap_is_rejected():
    with pytest.raises(ValueError):
        cap_responses([record("one", "same")] * 3, -1)


def test_response_cap_preserves_original_order_and_user_diversity():
    records = [record("one", "same"), record("one", "same"), record("two", "other"), record("two", "same")]
    assert cap_responses(records, 2) == ([records[0], records[2], records[3]], 1)
    assert cap_responses(records, 3) == (records, 0)


def test_response_cap_counts_earlier_turns():
    records = [record("one", "repeat", "end one"), record("two", "repeat", "end two")]
    assert cap_responses(records, 1) == ([records[0]], 1)


def test_response_cap_counts_repeated_turns_within_a_record():
    records = [record("one", "repeat", "repeat"), record("two", "repeat")]
    assert cap_responses(records, 1) == ([records[1]], 1)


def test_overlapping_response_groups_keep_records_that_still_fit():
    records = [record("one", "A", "X", "X"), record("two", "A")]
    assert cap_responses(records, 1) == ([records[1]], 1)


def test_motif_cap_counts_all_assistant_turns():
    records = [record("one", "motif first", "motif second"), record("two", "motif third", "different")]
    assert cap_motifs(records, {"motif": 2}) == ([records[0]], 1)


@pytest.mark.parametrize("caps", [{" ": 1}, {"motif": -1}])
def test_invalid_motif_caps_are_rejected_by_function(caps):
    with pytest.raises(ValueError):
        cap_motifs([], caps)


def test_zero_caps_remove_matching_records_only():
    records = [record("one", "motif"), record("two", "different")]
    assert cap_responses(records, 0) == ([], 2)
    assert cap_motifs(records, {"motif": 0}) == ([records[1]], 1)
