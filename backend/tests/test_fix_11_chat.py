from contextlib import nullcontext
from copy import deepcopy
import sys
from types import SimpleNamespace

import pytest

from finetuning import test_model


class FakeTensor:
    shape = (1, 2)

    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 1

    def __init__(self):
        self.messages = []
        self.response = "답변<turn|>"

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        return {"input_ids": FakeTensor()}

    def decode(self, tokens, **kwargs):
        return self.response


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.calls = 0
        self.fail_on = set()

    def generate(self, **kwargs):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError("generation failed")
        return [[0, 0, 3]]


@pytest.fixture
def generation(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(no_grad=nullcontext))
    return FakeModel(), FakeTokenizer()


def set_inputs(monkeypatch, values):
    pending = iter(values)

    def read_input(prompt):
        try:
            value = next(pending)
        except StopIteration:
            raise KeyboardInterrupt
        return value

    monkeypatch.setattr("builtins.input", read_input)


def turns(messages):
    return [(message["role"], message["content"]) for message in messages[1:]]


def test_chat_passes_previous_successful_turns(monkeypatch, generation):
    model, tokenizer = generation
    set_inputs(monkeypatch, ["첫 질문", "후속 질문", "세 번째", "quit"])
    test_model.interactive_chat(model, tokenizer, processor=tokenizer)
    assert turns(tokenizer.messages[0]) == [("user", "첫 질문")]
    assert turns(tokenizer.messages[1]) == [
        ("user", "첫 질문"), ("assistant", "답변"), ("user", "후속 질문")
    ]
    assert turns(tokenizer.messages[2]) == [
        ("user", "첫 질문"), ("assistant", "답변"),
        ("user", "후속 질문"), ("assistant", "답변"), ("user", "세 번째")
    ]


def test_chat_discards_failed_turn_and_starts_new_session(monkeypatch, generation):
    model, tokenizer = generation
    model.fail_on = {2}
    set_inputs(monkeypatch, ["첫 질문", "실패 질문", "다음 질문", "quit"])
    test_model.interactive_chat(model, tokenizer, processor=tokenizer)
    assert turns(tokenizer.messages[2]) == [
        ("user", "첫 질문"), ("assistant", "답변"), ("user", "다음 질문")
    ]
    set_inputs(monkeypatch, ["새 대화", "quit"])
    test_model.interactive_chat(model, tokenizer, processor=tokenizer)
    assert turns(tokenizer.messages[-1]) == [("user", "새 대화")]


def test_eof_exits_without_retry(monkeypatch, generation, capsys):
    calls = []

    def read_input(prompt):
        calls.append(prompt)
        if len(calls) > 1:
            raise KeyboardInterrupt
        raise EOFError

    monkeypatch.setattr("builtins.input", read_input)
    test_model.interactive_chat(*generation)
    assert len(calls) == 1
    assert "오류 발생" not in capsys.readouterr().out


def test_tokenizer_only_generation_is_single_turn(generation):
    model, tokenizer = generation
    assert test_model.generate_response(model, tokenizer, "첫 질문") == "답변"
    assert test_model.generate_response(model, tokenizer, "다음 질문") == "답변"
    assert turns(tokenizer.messages[1]) == [("user", "다음 질문")]


@pytest.mark.parametrize("parsed", [{"content": ""}, {"content": None}, {"thought": "비공개 추론"}])
def test_empty_parsed_content_never_returns_reasoning(generation, parsed):
    model, tokenizer = generation
    tokenizer.response = "<|channel>thought\n비공개 추론<channel|><turn|>"
    tokenizer.parse_response = lambda response: parsed
    assert test_model.generate_response(model, tokenizer, "질문", processor=tokenizer) == ""


def test_parsed_answer_is_trimmed(generation):
    model, tokenizer = generation
    tokenizer.parse_response = lambda response: {"content": " 공개 답변 "}
    assert test_model.generate_response(model, tokenizer, "질문", processor=tokenizer) == "공개 답변"


@pytest.mark.parametrize("response, expected", [
    ("<|turn>model\n<|channel>thought\n비공개 추론<channel|>공개 답변<turn|>", "공개 답변"),
    ("<|turn>model\n<|channel>thought\n비공개 추론", ""),
])
def test_tokenizer_only_generation_strips_thought(generation, response, expected):
    model, tokenizer = generation
    tokenizer.response = response
    assert test_model.generate_response(model, tokenizer, "질문") == expected


def test_personality_cases_remain_independent(generation):
    model, tokenizer = generation
    test_model.test_personality(model, tokenizer, processor=tokenizer)
    assert len(tokenizer.messages) == 7
    assert all(len(messages) == 2 for messages in tokenizer.messages)
