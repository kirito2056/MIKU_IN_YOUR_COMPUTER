import json
from types import SimpleNamespace

import pytest

from finetuning.model_utils import (
    is_hf_gated_or_auth_error,
    load_chat_records,
    print_trainable_parameters,
)


@pytest.mark.parametrize(
    "messages",
    [None, "hello", [], ["hello"], [{"role": "user"}], [{"role": "user", "content": None}]],
)
def test_invalid_messages_are_skipped_with_file_and_record(tmp_path, capsys, messages):
    path = tmp_path / "chat.json"
    record = {"messages": [{"role": "user", "content": "hello"}]}
    path.write_text(json.dumps([
        record,
        {"messages": messages},
        record,
    ]), encoding="utf-8")
    sources = []

    assert load_chat_records(path, sources) == [record, record]
    assert sources == [f"{path}#0", f"{path}#2"]

    warning = capsys.readouterr().out
    assert str(path) in warning
    assert "항목 1 건너뜀" in warning


def test_valid_records_preserve_source_indices(tmp_path):
    path = tmp_path / "chat.json"
    record = {"messages": [{"role": "user", "content": "hello"}]}
    path.write_text(json.dumps([{}, record]), encoding="utf-8")
    sources = []

    assert load_chat_records(path, sources) == [record]
    assert sources == [f"{path}#1"]


class Parameter:
    requires_grad = False

    def __init__(self, count, requires_grad=False):
        self.count = count
        self.requires_grad = requires_grad

    def numel(self):
        return self.count


class Params4bit(Parameter):
    def element_size(self):
        return 1


@pytest.mark.parametrize("quant_state, expected_count, expected_ratio", [
    (None, 110, "9.0909%"),
    (SimpleNamespace(shape=(3, 33)), 109, "9.1743%"),
])
def test_quantized_parameter_count_uses_original_weights(capsys, quant_state, expected_count, expected_ratio):
    weight = Params4bit(50)
    weight.quant_state = quant_state
    model = SimpleNamespace(named_parameters=lambda: [
        ("weight", weight), ("adapter", Parameter(10, requires_grad=True)),
    ])

    print_trainable_parameters(model)

    output = capsys.readouterr().out
    assert f"전체 파라미터: {expected_count}" in output
    assert "학습 가능한 파라미터: 10" in output
    assert f"학습 비율: {expected_ratio}" in output


def test_unquantized_4bit_parameter_count(capsys):
    weight = Params4bit(100)
    weight.bnb_quantized = False
    model = SimpleNamespace(named_parameters=lambda: [("weight", weight)])

    print_trainable_parameters(model)

    assert "전체 파라미터: 100" in capsys.readouterr().out


@pytest.mark.parametrize("message", [
    "No such file or directory: models/401/checkpoint",
    "No such file or directory: models/model401",
    "No such file or directory: models/4010",
    "No such file or directory: models/HTTP 401",
])
def test_local_model_path_does_not_imply_authentication_error(message):
    assert not is_hf_gated_or_auth_error(FileNotFoundError(message))


@pytest.mark.parametrize("message", ["401 Client Error", "401 Unauthorized", "HTTP 401", "status code: 401"])
def test_authentication_status_text_is_recognized(message):
    assert is_hf_gated_or_auth_error(OSError(message))


def test_authentication_response_status_is_recognized():
    error = OSError("Access denied")
    error.response = SimpleNamespace(status_code=401)

    assert is_hf_gated_or_auth_error(error)
