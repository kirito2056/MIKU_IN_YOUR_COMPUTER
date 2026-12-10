import json
from unittest import mock

import pytest

from services import tagger_service
from services.tagger_service import TAG_MAX_TOKENS, TaggerService, TaggerServiceError, load_tagger_config


@pytest.fixture
def tagger_http():
    state = {"ctx_size": 1024, "fixed_tokens": 100, "compressed": False, "completions": [], "templates": []}

    def token_count(messages):
        if state["compressed"]:
            return state["fixed_tokens"]
        return state["fixed_tokens"] + len(messages[1]["content"].encode("utf-8"))

    def response(data):
        result = mock.Mock(status_code=200)
        result.json.return_value = data
        return result

    def get(url, **kwargs):
        if url.endswith("/health"):
            return response({"status": "ok"})
        assert url.endswith("/props")
        return response({"default_generation_settings": {"n_ctx": state["ctx_size"]}})

    def post(url, **kwargs):
        payload = kwargs["json"]
        if url.endswith("/apply-template"):
            state["templates"].append(payload)
            return response({"prompt": json.dumps(payload["messages"], ensure_ascii=False)})
        if url.endswith("/tokenize"):
            messages = json.loads(payload["content"])
            return response({"tokens": list(range(token_count(messages)))})
        assert url.endswith("/v1/chat/completions")
        state["completions"].append(payload)
        return response({
            "choices": [{"message": {"content": "[행동=없음 감정=평소]"}}],
            "usage": {"prompt_tokens": token_count(payload["messages"])},
        })

    with mock.patch.object(tagger_service.requests, "get", side_effect=get) as get_mock, \
            mock.patch.object(tagger_service.requests, "post", side_effect=post) as post_mock:
        state["get"] = get_mock
        state["post"] = post_mock
        state["token_count"] = token_count
        yield state


@pytest.mark.parametrize("user,situation", [("질문" * 1000, ""), ("", "상황" * 1000)])
def test_long_context_and_reply_fit_with_output_space(tagger_http, user, situation):
    service = TaggerService(load_tagger_config({}))
    service.warm_up()
    reply = "응답🙂" * 1000

    service.tag(user, reply, situation)

    payload = tagger_http["completions"][-1]
    content = payload["messages"][1]["content"]
    assert tagger_http["token_count"](payload["messages"]) + TAG_MAX_TOKENS <= 1024
    fields = json.loads(content)
    assert list(fields) == ["마스터" if user else "상황", "미쿠"]
    assert "�" not in content
    assert len(content) < len(user or situation) + len(reply)
    assert tagger_http["templates"]


def test_large_input_is_preserved_when_tokenizer_reports_it_fits(tagger_http):
    tagger_http["compressed"] = True
    service = TaggerService(load_tagger_config({}))
    user, reply = "abc" * 2000, "🙂" * 2000

    service.tag(user, reply)

    assert json.loads(tagger_http["completions"][-1]["messages"][1]["content"]) == {"마스터": user, "미쿠": reply}
    assert tagger_http["templates"]


def test_fixed_prompt_that_exceeds_context_raises_without_completion(tagger_http):
    service = TaggerService(load_tagger_config({"TAGGER_CTX_SIZE": "64"}))

    with pytest.raises(TaggerServiceError):
        service.tag("질문", "응답")

    assert tagger_http["completions"] == []


def test_small_warmed_query_uses_completion_without_tokenization(tagger_http):
    service = TaggerService(load_tagger_config({}))
    service.warm_up()
    tagger_http["post"].reset_mock()

    service.tag("안녕", "안녕!")

    calls = tagger_http["post"].call_args_list
    assert len(calls) == 1
    assert calls[0].args[0].endswith("/v1/chat/completions")
    assert json.loads(tagger_http["completions"][-1]["messages"][1]["content"]) == {"마스터": "안녕", "미쿠": "안녕!"}


def test_automatic_context_uses_server_limit(tagger_http):
    tagger_http["ctx_size"] = 256
    service = TaggerService(load_tagger_config({"TAGGER_CTX_SIZE": "0"}))
    service.warm_up()

    service.tag("질문" * 1000, "대답" * 1000)

    payload = tagger_http["completions"][-1]
    assert tagger_http["token_count"](payload["messages"]) + TAG_MAX_TOKENS <= 256
    assert any(call.args[0].endswith("/props") for call in tagger_http["get"].call_args_list)


@pytest.mark.parametrize("body", [
    {"choices": None},
    {"choices": [None]},
    {"choices": [{"message": None}]},
    {"choices": [{"message": {"content": None}}]},
    ["not", "an", "object"],
    None,
])
def test_malformed_completion_body_is_tagger_error(tagger_http, body):
    service = TaggerService(load_tagger_config({}))
    response = mock.Mock(status_code=200)
    response.json.return_value = body
    tagger_http["post"].side_effect = None
    tagger_http["post"].return_value = response

    with pytest.raises(TaggerServiceError):
        service.tag("안녕", "안녕!")


def test_malformed_usage_keeps_prompt_estimate(tagger_http):
    service = TaggerService(load_tagger_config({}))
    estimate = service._prompt_tokens
    response = mock.Mock(status_code=200)
    response.json.return_value = {
        "choices": [{"message": {"content": "[행동=없음 감정=평소]"}}],
        "usage": {"prompt_tokens": "many"},
    }
    tagger_http["post"].side_effect = None
    tagger_http["post"].return_value = response

    service.warm_up()

    assert service._prompt_tokens == estimate
