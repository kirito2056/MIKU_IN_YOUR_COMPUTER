import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from services.memory_service import Conversation


class FakeService:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=2)
        self._conv_lock = threading.Lock()
        self._conversations = set()
        self.miku_turns = []
        self.user_turns = []
        self.facts = [{"content": "마스터의 좋아하는 음식: 초밥", "heard_day": date(2026, 10, 12)}]

    def _start_session(self):
        return "session-1"

    def _end_session(self, session_id):
        pass

    def query_vector(self, text):
        return "[0]"

    def retrieve_facts(self, query, qvec=None, top_k=None):
        return self.facts

    def retrieve_episodes(self, query, session_id=None, qvec=None):
        return []

    def store_miku_turn(self, conv, message, metadata):
        self.miku_turns.append((message, metadata))

    def store_turns(self, conv, user_message, miku_response, emotion):
        self.user_turns.append((user_message, miku_response))

    def extract_and_store_facts(self, *args):
        return []

    def summarize_and_store(self, *args):
        return None


class ProactiveMemoryTest(unittest.TestCase):
    def setUp(self):
        self.service = FakeService()
        self.conv = Conversation(self.service, l1_max_turns=10)

    def tearDown(self):
        self.conv.close()
        self.service._pool.shutdown()

    def test_prepare_proactive_uses_cue_not_l1(self):
        messages = self.conv.prepare_proactive(date(2026, 10, 13), "좋아하는 음식 점심", "[상황]\n- 점심", "(큐)")
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("초밥", messages[0]["content"])
        self.assertTrue(messages[0]["content"].endswith("[상황]\n- 점심"))
        self.assertIn("2026년 10월 13일", messages[0]["content"])
        self.assertEqual(messages[-1], {"role": "user", "content": "(큐)"})
        self.assertEqual(self.conv.l1, [])

    def test_after_proactive_keeps_only_miku_turn(self):
        self.conv.after_proactive("마스터, 밥은?", "lunch")
        self.conv.after_exchange("아직", "얼른 먹어")
        self.conv.close()
        self.assertEqual(
            self.conv.l1,
            [
                {"role": "assistant", "content": "마스터, 밥은?"},
                {"role": "user", "content": "아직"},
                {"role": "assistant", "content": "얼른 먹어"},
            ],
        )
        self.assertEqual(self.service.miku_turns, [("마스터, 밥은?", {"proactive": "lunch"})])
        self.assertEqual(self.service.user_turns, [("아직", "얼른 먹어")])


if __name__ == "__main__":
    unittest.main()
