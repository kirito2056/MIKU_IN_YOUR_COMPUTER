import json
import unittest
from unittest import mock

import requests

from services import llamacpp_service
from services.llamacpp_service import LlamaCppService, LlamaCppServiceError
from services.persona import MIKU_SYSTEM_PROMPT

SERVER = "http://llm.test:1"


class FakeResponse:
    status_code = 200
    text = ""

    def __init__(self, payload=None, lines=()):
        self.payload = payload
        self.lines = lines

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload

    def iter_lines(self):
        return iter(self.lines)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def history(turns, size):
    messages = [{"role": "system", "content": "s" * size}]
    for i in range(turns):
        messages.append({"role": "user", "content": f"u{i}".ljust(size, ".")})
        messages.append({"role": "assistant", "content": f"a{i}".ljust(size, ".")})
    messages.append({"role": "user", "content": "now".ljust(size, ".")})
    return messages


def estimated_tokens(messages):
    text = "\n".join(m["content"] for m in messages)
    return len(text) + 16 * (len(messages) + 1)


class FitContextTest(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.payloads = []
        self.templates = []
        self.tokenize_error = None
        self.tokenize_calls = 0
        self.props_calls = 0
        self.props = FakeResponse({"default_generation_settings": {"n_ctx": 4096}})
        patches = [
            mock.patch.object(llamacpp_service, "health_ok", return_value=False),
            mock.patch.object(llamacpp_service.requests, "post", side_effect=self.post),
            mock.patch.object(llamacpp_service.requests, "get", side_effect=self.get),
            mock.patch("builtins.print"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def get(self, url, **kwargs):
        self.props_calls += 1
        self.assertEqual(url, f"{SERVER}/props")
        if isinstance(self.props, Exception):
            raise self.props
        return self.props

    def post(self, url, json=None, **kwargs):
        if url == f"{SERVER}/apply-template":
            self.templates.append(json)
            content = "\n".join(m["content"] for m in json["messages"])
            return FakeResponse({"prompt": content + "x" * (16 * (len(json["messages"]) + 1))})
        if url == f"{SERVER}/tokenize":
            self.tokenize_calls += 1
            if self.tokenize_error is not None:
                raise self.tokenize_error
            return FakeResponse({"tokens": [0] * len(json["content"])})
        self.assertEqual(url, f"{SERVER}/v1/chat/completions")
        self.sent.append(json["messages"])
        self.payloads.append(json)
        if json.get("stream"):
            return FakeResponse(lines=[self.stream_line("응"), b"data: [DONE]"])
        return FakeResponse({"choices": [{"message": {"content": "응"}}]})

    @staticmethod
    def stream_line(text):
        event = {"choices": [{"delta": {"content": text}}]}
        return ("data: " + json.dumps(event, ensure_ascii=False)).encode("utf-8")

    def service(self, ctx_size=4096):
        return LlamaCppService(server_url=SERVER, ctx_size=ctx_size, autostart=False)

    def test_keeps_history_that_fits(self):
        messages = history(turns=3, size=100)
        self.service().chat_messages(messages, max_new_tokens=200)
        self.assertEqual(self.sent, [messages])

    def test_drops_oldest_history_until_prompt_fits(self):
        messages = history(turns=5, size=400)
        self.service().chat_messages(messages, max_new_tokens=200)
        sent = self.sent[0]
        dropped = len(messages) - len(sent)
        self.assertGreater(dropped, 0)
        self.assertEqual(sent, [messages[0], *messages[1 + dropped:]])
        self.assertLessEqual(estimated_tokens(sent), 4096 - 200)
        one_less_dropped = [messages[0], *messages[dropped - 1:]]
        self.assertGreater(estimated_tokens(one_less_dropped), 4096 - 200)

    def test_streaming_prompt_is_fitted_too(self):
        messages = history(turns=5, size=400)
        reply = "".join(self.service().chat_messages_stream(messages, max_new_tokens=200))
        self.assertEqual(reply, "응")
        self.assertLess(len(self.sent[0]), len(messages))
        self.assertEqual(self.sent[0][-1], messages[-1])

    def test_uses_server_slot_context_over_configured_size(self):
        self.props = FakeResponse({"default_generation_settings": {"n_ctx": 8192}})
        messages = history(turns=5, size=400)
        self.service(ctx_size=4096).chat_messages(messages, max_new_tokens=200)
        self.assertEqual(self.sent, [messages])

    def test_falls_back_to_configured_size_without_usable_props(self):
        messages = history(turns=5, size=400)
        for props in (
            requests.ConnectionError("props 없음"),
            FakeResponse({"default_generation_settings": {"n_ctx": 0}}),
            FakeResponse({}),
        ):
            self.props = props
            self.sent.clear()
            self.service(ctx_size=4096).chat_messages(messages, max_new_tokens=200)
            self.assertLess(len(self.sent[0]), len(messages))

    def test_fits_with_conservative_estimate_when_token_count_fails(self):
        self.tokenize_error = requests.ConnectionError("tokenize 없음")
        messages = history(turns=5, size=400)
        self.service().chat_messages(messages, max_new_tokens=200)
        self.assertLess(len(self.sent[0]), len(messages))
        self.assertEqual(self.tokenize_calls, 1)
        self.assertEqual(len(self.templates), 1)

    def test_single_turn_prompt_is_counted(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "안녕"}]
        self.service().chat_messages(messages)
        self.assertEqual(self.sent, [messages])

    def test_trims_retrieved_memory_even_without_history(self):
        messages = [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT + "기억" * 5000},
            {"role": "user", "content": "뭐였지?"},
        ]
        self.service().chat_messages(messages, max_new_tokens=200)
        self.assertTrue(self.sent[0][0]["content"].startswith(MIKU_SYSTEM_PROMPT))
        self.assertLessEqual(estimated_tokens(self.sent[0]), 4096 - 200)
        self.assertEqual(self.sent[0][-1], messages[-1])
        self.assertEqual(messages[0]["content"], MIKU_SYSTEM_PROMPT + "기억" * 5000)

    def test_reduces_output_reservation_to_keep_current_message(self):
        messages = [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT},
            {"role": "user", "content": "x" * 3700},
        ]
        self.service().chat_messages(messages, max_new_tokens=500)
        self.assertEqual(self.sent[0], messages)
        self.assertLess(self.payloads[0]["max_tokens"], 500)
        self.assertEqual(estimated_tokens(messages) + self.payloads[0]["max_tokens"], 4096)

    def test_preserves_proactive_situation_when_removing_memory(self):
        situation = "[지금 상황 — 마스터는 아무 말도 하지 않았고, 미쿠가 먼저 말을 거는 순간]\n- 점심"
        messages = [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT + "\n\n[기억]\n" + "x" * 5000 + "\n\n" + situation},
            {"role": "user", "content": "(큐)"},
        ]
        self.service().chat_messages(messages)
        self.assertIn("\n\n" + situation, self.sent[0][0]["content"])
        self.assertNotIn("[기억]", self.sent[0][0]["content"])

    def test_reloads_context_size_for_an_external_server_restart(self):
        service = self.service()
        messages = history(turns=3, size=400)
        service.chat_messages(messages)
        self.props = FakeResponse({"default_generation_settings": {"n_ctx": 2048}})
        service.chat_messages(messages)
        self.assertEqual(self.props_calls, 2)
        self.assertLessEqual(estimated_tokens(self.sent[-1]) + self.payloads[-1]["max_tokens"], 2048)

    def test_counts_with_the_requested_template_options(self):
        messages = history(turns=1, size=100)
        options = {"enable_thinking": True}
        self.service().chat_messages(messages, chat_template_kwargs=options)
        self.assertEqual(self.templates[0]["chat_template_kwargs"], options)

    def test_oversized_current_message_fails_before_completion_request(self):
        messages = [
            {"role": "system", "content": MIKU_SYSTEM_PROMPT},
            {"role": "user", "content": "x" * 5000},
        ]
        with self.assertRaises(LlamaCppServiceError):
            self.service().chat_messages(messages)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
