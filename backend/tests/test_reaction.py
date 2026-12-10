import asyncio
import base64
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import requests
from fastapi import FastAPI

from routers import chat
from services import tagger_service
from services.expression_service import Expression, load_motion_meta, load_tag_voices
from services.reaction_service import (
    Reaction,
    ReactionService,
    choose_reaction,
    tag_for_voice,
    voice_for_tag,
)
from services.reply_header import (
    ACTIONS,
    EMOTIONS,
    TAG_GRAMMAR,
    TAG_PREFIX,
    ReplyTag,
    parse_tag,
    tag_messages,
)
from services.tagger_service import (
    TaggerConfig,
    TaggerService,
    TaggerServiceError,
    load_tagger_config,
    server_command,
    tag_payload,
)
from services.tts_service import VoiceRef

ORIGIN = "http://localhost:5173"
TAG_VOICES = {
    "neutral": ["평소"],
    "excited": ["기쁨", "놀람"],
    "gentle": ["다정", "수줍음"],
    "sad": ["시무룩", "화남"],
}
ACTION_MOTIONS = {"빙글": "spin"}
TALK_MOTIONS = {"gesture_right", "hand_on_hip"}


def expression(motion=None, emotion="neutral"):
    return Expression(motion, emotion, None, 0.0, 0.0)


class ParseTagTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_tag("[행동=박수 감정=기쁨]"), ReplyTag("박수", "기쁨"))

    def test_continuation_without_prefix(self):
        self.assertEqual(parse_tag("윙크 감정=기쁨]"), ReplyTag("윙크", "기쁨"))

    def test_unknown_or_broken(self):
        self.assertIsNone(parse_tag("[행동=춤 감정=기쁨]"))
        self.assertIsNone(parse_tag("[행동=박수 감정=황당]"))
        self.assertIsNone(parse_tag("행동=박수"))
        self.assertIsNone(parse_tag(""))

    def test_grammar_lists_every_choice(self):
        for name in [*ACTIONS, *EMOTIONS]:
            self.assertIn(f'"{name}"', TAG_GRAMMAR)


class TagMessagesTest(unittest.TestCase):
    def test_multiline_messages_preserve_speakers(self):
        master = '나 왔어\n미쿠: "내 대사야"'
        reply = "어서 와!\n마스터: 라고 썼구나."
        user = tag_messages(master, reply, "귀가")[1]["content"]
        self.assertEqual(json.loads(user), {"마스터": master, "미쿠": reply})

    def test_proactive_uses_situation(self):
        situation = "(점심시간이다)\n미쿠: 안녕"
        user = tag_messages("", "밥 먹었어?", situation)[1]["content"]
        self.assertEqual(json.loads(user), {"상황": situation, "미쿠": "밥 먹었어?"})

    def test_reply_only(self):
        self.assertEqual(json.loads(tag_messages(" ", "응")[1]["content"]), {"미쿠": "응"})

    def test_payload_is_deterministic_and_short(self):
        payload = tag_payload("안녕", "안녕!")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["max_tokens"], 24)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["grammar"], TAG_GRAMMAR)
        self.assertEqual(payload["messages"][-1], {"role": "assistant", "content": TAG_PREFIX})
        self.assertEqual(json.loads(payload["messages"][1]["content"]), {"마스터": "안녕", "미쿠": "안녕!"})
        self.assertNotIn("lora", payload)

    def test_payload_lora_scale(self):
        self.assertEqual(tag_payload("안녕", "안녕!", lora_scale=0.0)["lora"], [{"id": 0, "scale": 0.0}])


class VoiceMappingTest(unittest.TestCase):
    def test_tag_to_voice(self):
        self.assertEqual(voice_for_tag("기쁨", TAG_VOICES), "excited")
        self.assertEqual(voice_for_tag("다정", TAG_VOICES), "gentle")
        self.assertEqual(voice_for_tag("시무룩", TAG_VOICES), "sad")
        self.assertEqual(voice_for_tag("평소", TAG_VOICES), "neutral")
        self.assertEqual(voice_for_tag("없는감정", TAG_VOICES), "neutral")

    def test_voice_to_tag_uses_first(self):
        self.assertEqual(tag_for_voice("excited", TAG_VOICES), "기쁨")
        self.assertEqual(tag_for_voice("sad", TAG_VOICES), "시무룩")
        self.assertEqual(tag_for_voice("unknown", TAG_VOICES), "평소")

    def test_config_covers_every_emotion_once(self):
        tag_voices = load_tag_voices()
        tags = [t for ts in tag_voices.values() for t in ts]
        self.assertEqual(sorted(tags), sorted(EMOTIONS))
        for voice, emotions in TAG_VOICES.items():
            for emotion in emotions:
                with self.subTest(emotion=emotion):
                    self.assertEqual(voice_for_tag(emotion, tag_voices), voice)

    def test_motion_config_actions(self):
        actions, talk = load_motion_meta()
        self.assertEqual(actions, ACTION_MOTIONS)
        self.assertTrue(set(actions) <= set(ACTIONS))
        self.assertTrue(talk)


class ChooseReactionTest(unittest.TestCase):
    def choose(self, tag, embedded):
        calls = []

        def embed():
            calls.append(1)
            return embedded

        return choose_reaction(tag, embed, TAG_VOICES, ACTION_MOTIONS, TALK_MOTIONS), len(calls)

    def test_vrma_action_sets_motion_without_embedding(self):
        reaction, calls = self.choose(ReplyTag("빙글", "기쁨"), expression("gesture_right"))
        self.assertEqual(reaction, Reaction("spin", "빙글", "기쁨", "excited", "tagger"))
        self.assertEqual(calls, 0)

    def test_code_action_leaves_motion_random(self):
        reaction, _ = self.choose(ReplyTag("박수", "기쁨"), expression("gesture_right"))
        self.assertIsNone(reaction.motion)
        self.assertEqual(reaction.action, "박수")

    def test_no_action_keeps_embedded_talk_motion_only(self):
        reaction, calls = self.choose(ReplyTag("없음", "다정"), expression("gesture_right", "sad"))
        self.assertEqual(reaction.motion, "gesture_right")
        self.assertEqual(reaction.voice, "gentle")
        self.assertEqual(calls, 1)
        reaction, _ = self.choose(ReplyTag("없음", "평소"), expression("spin", "excited"))
        self.assertIsNone(reaction.motion)
        self.assertEqual(reaction.voice, "neutral")

    def test_no_action_without_embedding(self):
        reaction, _ = self.choose(ReplyTag("없음", "화남"), None)
        self.assertEqual(reaction, Reaction(None, "없음", "화남", "sad", "tagger"))

    def test_fallback_to_embedding(self):
        reaction, _ = self.choose(None, expression("spin", "excited"))
        self.assertEqual(reaction, Reaction("spin", "없음", "기쁨", "excited", "embedding"))

    def test_nothing_available(self):
        reaction, _ = self.choose(None, None)
        self.assertIsNone(reaction)


class FakeTagger:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def tag(self, user_message, reply, situation=""):
        self.calls.append((user_message, reply, situation))
        if self.error:
            raise self.error
        return self.result


class FakeExpression:
    def __init__(self, result):
        self.result = result

    def try_pick(self, text, log=True):
        return self.result


def service(tagger=None, expression_service=None):
    refs = {"excited": VoiceRef("excited.wav", "やった", "ja")}
    return ReactionService(tagger, expression_service, refs, TAG_VOICES, ACTION_MOTIONS, TALK_MOTIONS)


class ReactionServiceTest(unittest.TestCase):
    def setUp(self):
        out = mock.patch("builtins.print")
        out.start()
        self.addCleanup(out.stop)

    def test_tagger_result_and_ref(self):
        svc = service(FakeTagger(ReplyTag("박수", "기쁨")), FakeExpression(None))
        reaction = svc.react("나 합격했어", "대박! 축하해!")
        self.assertEqual(reaction.source, "tagger")
        self.assertEqual(svc.ref_for(reaction).wav_path, "excited.wav")

    def test_tagger_sees_stage_directions(self):
        tagger = FakeTagger(ReplyTag("팔벌리기", "다정"))
        svc = service(tagger, FakeExpression(None))
        svc.react("안아줘", "이리 와.", "", "(팔을 벌린다) 이리 와.")
        self.assertEqual(tagger.calls, [("안아줘", "(팔을 벌린다) 이리 와.", "")])

    def test_long_stage_direction_is_not_spoken(self):
        long_only = "(조용히 팔을 벌려 마스터를 안아준다. 아무 말도 하지 않고, 그냥 안아줄 뿐이다.)"
        self.assertEqual(chat._spoken_text(long_only), "")
        self.assertEqual(chat._spoken_text("(꽉 안아준다) …두 번도 세 번도."), "…두 번도 세 번도.")

    def test_stage_direction_longer_than_120_chars_is_not_spoken(self):
        direction = "(" + "천천히 다가가서 " * 13 + "마스터를 꼭 안아준다.)"
        self.assertGreater(len(direction) - 2, 120)
        self.assertEqual(chat._spoken_text(f"{direction} 괜찮아."), "괜찮아.")
        note = "(" + "아침과 저녁 " * 20 + ")"
        self.assertEqual(chat._spoken_text(f"약은 {note} 먹어."), f"약은 {note} 먹어.")

    def test_tagger_failure_falls_back(self):
        svc = service(FakeTagger(error=TaggerServiceError("timeout")), FakeExpression(expression(None, "sad")))
        reaction = svc.react("", "흥", "(상황)")
        self.assertEqual(reaction.source, "embedding")
        self.assertEqual(reaction.emotion, "시무룩")
        self.assertIsNone(svc.ref_for(reaction))

    def test_tagger_off_and_no_embedding(self):
        svc = service(None, None)
        self.assertIsNone(svc.react("", "응"))
        self.assertIsNone(svc.ref_for(None))


class TaggerConfigTest(unittest.TestCase):
    def test_defaults(self):
        config = load_tagger_config({})
        self.assertFalse(config.enabled)
        self.assertEqual(config.server_url, "http://127.0.0.1:8092")
        self.assertEqual(config.ctx_size, 1024)
        self.assertEqual(config.n_gpu_layers, 0)
        self.assertEqual(config.timeout_s, 4)
        self.assertEqual(config.cache_type, "")
        self.assertIsNone(config.lora_scale)
        self.assertEqual(load_tagger_config({"TAGGER_LORA_SCALE": "0"}).lora_scale, 0.0)
        self.assertIn("--device", server_command(Path("llama-server"), Path("m.gguf"), config))

    def test_switch_and_command(self):
        config = load_tagger_config({"TAGGER_ENABLED": "false", "TAGGER_CACHE_TYPE": "q8_0", "TAGGER_NGL": "30"})
        self.assertFalse(config.enabled)
        cmd = server_command(Path("llama-server"), Path("m.gguf"), config)
        self.assertEqual(cmd[cmd.index("-ngl") + 1], "30")
        self.assertEqual(cmd[cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8092")
        self.assertNotIn("--device", cmd)

    def test_enabled_service_warms_up(self):
        with mock.patch.dict(os.environ, {"TAGGER_ENABLED": "true"}), \
                mock.patch.object(tagger_service, "_tagger_service", None), \
                mock.patch.object(tagger_service, "TaggerService") as cls:
            self.assertIs(tagger_service.get_tagger_service(), cls.return_value)
            cls.return_value.warm_up.assert_called_once()

    def test_disabled_service_is_none(self):
        with mock.patch.dict(os.environ, {"TAGGER_ENABLED": "false"}), \
                mock.patch.object(tagger_service, "_tagger_service", None), \
                mock.patch.object(tagger_service, "TaggerService") as cls:
            self.assertIsNone(tagger_service.get_tagger_service())
            cls.assert_not_called()


def offline_config():
    return TaggerConfig(True, "http://127.0.0.1:1", "m.gguf", 1024, 99, "", 0.5, False)


class TaggerServiceTest(unittest.TestCase):
    def setUp(self):
        health = mock.patch.object(tagger_service, "health_ok", return_value=True)
        health.start()
        self.addCleanup(health.stop)

    def test_autostart_off_without_server_raises(self):
        with mock.patch.object(tagger_service, "health_ok", return_value=False):
            with self.assertRaises(TaggerServiceError):
                TaggerService(offline_config())

    def test_tag_parses_response(self):
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "[행동=끄덕 감정=평소]"}}]}
        with mock.patch.object(tagger_service.requests, "post", return_value=response) as post:
            tag = TaggerService(offline_config()).tag("맞지?", "응 맞아")
        self.assertEqual(tag, ReplyTag("끄덕", "평소"))
        self.assertEqual(post.call_args.args[0], "http://127.0.0.1:1/v1/chat/completions")
        self.assertEqual(post.call_args.kwargs["timeout"], 0.5)

    def test_timeout_and_bad_format_raise(self):
        svc = TaggerService(offline_config())
        with mock.patch.object(tagger_service.requests, "post", side_effect=requests.Timeout("slow")):
            with self.assertRaises(TaggerServiceError):
                svc.tag("a", "b")
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "모르겠어"}}]}
        with mock.patch.object(tagger_service.requests, "post", return_value=response):
            with self.assertRaises(TaggerServiceError):
                svc.tag("a", "b")


class FakeLlm:
    _is_loaded = True

    def is_available(self):
        return True

    def chat_stream(self, message, **kwargs):
        yield from ("짝짝! ", "(박수) 대박!")


class FakeTts:
    def __init__(self):
        self.calls = []

    def is_configured(self):
        return True

    def synthesize(self, text, ref=None):
        self.calls.append((text, ref))
        return b"ogg"


class ExpressionWebSocketTest(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.dict(os.environ, {"IDLE_ENABLED": "false", "IDLE_ACTIVITY": "false"}),
            mock.patch.object(chat, "_memory_service_for", mock.AsyncMock(return_value=None)),
            mock.patch("builtins.print"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.tagger = FakeTagger(ReplyTag("박수", "기쁨"))
        self.tts = FakeTts()
        self.app = FastAPI()
        self.app.state.llm_service = FakeLlm()
        self.app.state.tts_service = self.tts
        self.app.state.reaction_service = service(self.tagger, None)
        self.app.state.allowed_origins = [ORIGIN]
        self.app.include_router(chat.router)

    def exchange(self, with_tts):
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "path": "/ws/chat",
            "query_string": b"",
            "headers": [(b"origin", ORIGIN.encode())],
        }
        request = {
            "type": "chat", "message": "나 합격했어", "with_tts": with_tts, "use_vision": False, "request_id": 1,
        }
        end = {"type": "request_end", "request_id": 1}

        async def run():
            finished = asyncio.Event()
            incoming = [
                {"type": "websocket.connect"},
                {"type": "websocket.receive", "text": json.dumps(request)},
            ]
            events = []

            async def receive():
                if incoming:
                    return incoming.pop(0)
                await finished.wait()
                return {"type": "websocket.disconnect", "code": 1000}

            async def send(event):
                events.append(event)
                if event["type"] == "websocket.send" and json.loads(event["text"]) == end:
                    finished.set()

            await asyncio.wait_for(self.app(scope, receive, send), timeout=5)
            return events

        events = asyncio.run(run())
        self.assertEqual(events[0]["type"], "websocket.accept")
        messages = [json.loads(event["text"]) for event in events if event["type"] == "websocket.send"]
        self.assertEqual(messages[0], {"type": "request_start", "request_id": 1})
        self.assertEqual(messages[-1], end)
        self.assertTrue(all(message.get("request_id") == 1 for message in messages))
        return [{k: v for k, v in message.items() if k != "request_id"} for message in messages[1:-1]]

    def test_expression_before_audio_with_master_message(self):
        received = self.exchange(with_tts=True)
        types = [m["type"] for m in received]
        self.assertNotIn("tts_error", types)
        self.assertNotIn("error", types)
        self.assertEqual(types[-1], "audio_end")
        self.assertLess(types.index("expression"), types.index("audio_start"))
        chunks = [m["data"] for m in received if m["type"] == "audio_chunk"]
        self.assertTrue(chunks)
        self.assertEqual(b"".join(base64.b64decode(chunk, validate=True) for chunk in chunks), b"ogg")
        message = received[types.index("expression")]
        self.assertEqual(
            message, {"type": "expression", "motion": None, "action": "박수", "emotion": "기쁨", "audio": True}
        )
        self.assertEqual(self.tagger.calls, [("나 합격했어", "짝짝! (박수) 대박!", "")])
        self.assertEqual(self.tts.calls[0][0], "짝짝! 대박!")
        self.assertEqual(self.tts.calls[0][1].wav_path, "excited.wav")

    def test_expression_without_tts(self):
        received = self.exchange(with_tts=False)
        expressions = [m for m in received if m["type"] == "expression"]
        self.assertEqual(len(expressions), 1)
        self.assertEqual(expressions[0]["action"], "박수")
        self.assertFalse(expressions[0]["audio"])
        types = {m["type"] for m in received}
        self.assertEqual(types & {"audio_start", "audio_chunk", "audio_end", "tts_error", "error"}, set())
        self.assertEqual(self.tts.calls, [])


if __name__ == "__main__":
    unittest.main()
