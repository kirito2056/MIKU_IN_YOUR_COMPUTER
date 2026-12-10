import json
from copy import deepcopy
from datetime import date

import pytest

from services import llamacpp_service
from services.idle_service import PROACTIVE_HEADER
from services.memory_service import HONESTY_LINE, render_system_prompt
from services.persona import MIKU_SYSTEM_PROMPT


def render_prompt(messages):
    return "".join(f"<{message['role']}>{message['content']}" for message in messages) + "<assistant>"


def prompt_tokens(messages):
    return len(render_prompt(messages)) + 1


class Response:
    status_code = 200
    text = ""

    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_lines(self):
        yield ('data: ' + json.dumps({"choices": [{"delta": {"content": "응"}}]})).encode()
        yield b"data: [DONE]"


class FakeServer:
    def __init__(self, ctx_size):
        self.ctx_size = ctx_size
        self.completions = []
        self.templates = []
        self.tokenizations = []

    def get(self, url, **kwargs):
        assert url.endswith("/props")
        return Response({"default_generation_settings": {"n_ctx": self.ctx_size}})

    def post(self, url, json, **kwargs):
        if url.endswith("/apply-template"):
            self.templates.append(deepcopy(json))
            return Response({"prompt": render_prompt(json["messages"])})
        if url.endswith("/tokenize"):
            self.tokenizations.append(deepcopy(json))
            assert json["add_special"] is True
            assert json["parse_special"] is True
            return Response({"tokens": list(range(len(json["content"]) + 1))})
        assert url.endswith("/v1/chat/completions")
        self.completions.append(deepcopy(json))
        assert prompt_tokens(json["messages"]) + json["max_tokens"] <= self.ctx_size
        return Response({"choices": [{"message": {"content": "응"}}]})


@pytest.fixture
def make_service(monkeypatch):
    def make(ctx_size, configured_ctx_size=None):
        server = FakeServer(ctx_size)
        monkeypatch.setattr(llamacpp_service, "health_ok", lambda url: False)
        monkeypatch.setattr(llamacpp_service, "find_server_exe", lambda: None)
        monkeypatch.setattr(llamacpp_service.requests, "get", server.get)
        monkeypatch.setattr(llamacpp_service.requests, "post", server.post)
        service = llamacpp_service.LlamaCppService(
            server_url="http://mock.invalid",
            ctx_size=configured_ctx_size or ctx_size,
            autostart=False,
        )
        return service, server

    return make


def invoke(service, messages, stream, **kwargs):
    if stream:
        return "".join(service.chat_messages_stream(messages, **kwargs))
    return service.chat_messages(messages, **kwargs)


@pytest.mark.parametrize("stream", [False, True])
def test_exact_fit_preserves_messages_and_template_options(make_service, stream):
    messages = [
        {"role": "system", "content": "미쿠 시스템"},
        {"role": "user", "content": "안녕 🌸"},
    ]
    original = deepcopy(messages)
    service, server = make_service(prompt_tokens(messages) + 20)
    options = {"enable_thinking": True}

    assert invoke(service, messages, stream, max_new_tokens=20, chat_template_kwargs=options) == "응"

    assert server.completions[0]["messages"] == original
    assert server.completions[0]["max_tokens"] == 20
    assert server.templates[-1]["chat_template_kwargs"] == options
    assert server.tokenizations
    assert messages == original


@pytest.mark.parametrize("stream", [False, True])
def test_overflow_drops_oldest_complete_turn_with_actual_slot_limit(make_service, stream):
    messages = [
        {"role": "system", "content": "기억과 시스템"},
        {"role": "user", "content": "오래된 질문" * 20},
        {"role": "assistant", "content": "오래된 답변" * 20},
        {"role": "user", "content": "최근 질문"},
        {"role": "assistant", "content": "최근 답변"},
        {"role": "user", "content": "지금 질문"},
    ]
    original = deepcopy(messages)
    expected = [messages[0], *messages[3:]]
    service, server = make_service(prompt_tokens(expected) + 20, configured_ctx_size=4096)

    assert invoke(service, messages, stream, max_new_tokens=20) == "응"

    assert server.completions[0]["messages"] == expected
    assert server.completions[0]["max_tokens"] == 20
    assert messages == original


@pytest.mark.parametrize("stream", [False, True])
def test_oversized_retrieved_memory_preserves_system_and_current_context(make_service, stream):
    today = date(2026, 12, 10)
    system = render_system_prompt(
        today,
        "안녕",
        [{"content": "오래된 사실" * 200, "heard_day": today}],
        [{"text": "지난 대화\n\n[마스터의 일기]\n" + "오래된 에피소드" * 200, "day": today}],
    )
    situation = f"\n\n{PROACTIVE_HEADER}\n- 마스터가 돌아왔어."
    messages = [
        {"role": "system", "content": system + situation},
        {"role": "user", "content": "안녕"},
    ]
    original = deepcopy(messages)
    service, server = make_service(1000)

    assert invoke(service, messages, stream, max_new_tokens=20) == "응"

    sent = server.completions[0]["messages"]
    assert len(sent[0]["content"]) < len(system)
    assert MIKU_SYSTEM_PROMPT in sent[0]["content"]
    assert HONESTY_LINE in sent[0]["content"]
    assert "[마스터의 일기]" not in sent[0]["content"]
    assert situation in sent[0]["content"]
    assert sent[-1] == original[-1]
    assert messages == original


@pytest.mark.parametrize("stream", [False, True])
def test_output_budget_shrinks_when_mandatory_prompt_fits(make_service, stream):
    messages = [{"role": "user", "content": "긴 단일 사용자 입력" * 8}]
    service, server = make_service(prompt_tokens(messages) + 7)

    assert invoke(service, messages, stream, max_new_tokens=20) == "응"

    assert server.completions[0]["messages"] == messages
    assert server.completions[0]["max_tokens"] == 7


@pytest.mark.parametrize("stream", [False, True])
def test_prompt_exhausting_slot_fails_before_generation(make_service, stream):
    messages = [{"role": "user", "content": "너무 긴 단일 사용자 입력" * 8}]
    original = deepcopy(messages)
    service, server = make_service(prompt_tokens(messages))

    with pytest.raises(llamacpp_service.LlamaCppServiceError):
        invoke(service, messages, stream, max_new_tokens=20)

    assert server.completions == []
    assert messages == original


@pytest.mark.parametrize("options", [
    {"response_format": {"type": "json_object"}},
    {"grammar": 'root ::= "[]"'},
])
def test_structured_completion_options_reach_template_and_generation(make_service, options):
    messages = [{"role": "user", "content": "사실 추출"}]
    service, server = make_service(300)

    assert service.chat_messages(messages, max_new_tokens=20, **options) == "응"

    for key, value in options.items():
        assert server.templates[-1][key] == value
        assert server.completions[0][key] == value
