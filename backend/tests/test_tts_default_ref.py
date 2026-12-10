import tempfile
import unittest
from pathlib import Path
from unittest import mock

from services import expression_service, tts_service
from services.tts_service import TTSService, VoiceRef


class DefaultRefTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.sliced_list = self.folder / "sliced.list"
        patches = [
            mock.patch.object(tts_service, "SLICED_LIST", self.sliced_list),
            mock.patch.object(expression_service, "load_emotions", return_value=({}, {})),
            mock.patch("builtins.print"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def assert_tts_disabled(self):
        self.assertEqual(tts_service.get_default_ref(), (None, None))
        service = TTSService()
        self.assertFalse(service.is_configured())
        with mock.patch.object(service, "check_api_reachable", return_value=False):
            self.assertEqual(service.health_status()["configured"], False)

    def test_reads_first_existing_reference(self):
        wav = self.folder / "ref.wav"
        wav.touch()
        self.sliced_list.write_text(f"missing.wav|miku|ja|없는 줄\n{wav}|miku|ja|こんにちは\n", encoding="utf-8")
        self.assertEqual(tts_service.get_default_ref(), (str(wav), "こんにちは"))

    def test_missing_list_disables_tts(self):
        self.assert_tts_disabled()

    def test_undecodable_list_disables_tts_instead_of_raising(self):
        self.sliced_list.write_bytes(b"\xff\xfe\xfa|miku|ja|x\n")
        self.assert_tts_disabled()

    def test_unreadable_list_disables_tts_instead_of_raising(self):
        self.sliced_list.touch()
        with mock.patch("builtins.open", side_effect=PermissionError("권한 없음")):
            self.assert_tts_disabled()

    def test_health_uses_one_reference_snapshot_when_list_disappears(self):
        service = TTSService()
        with mock.patch.object(
            tts_service, "_read_manifest_ref", side_effect=[VoiceRef("ref.wav", "こんにちは", "ja"), None]
        ):
            with mock.patch.object(service, "check_api_reachable", return_value=False):
                status = service.health_status()
        self.assertTrue(status["configured"])
        self.assertEqual(status["ref_wav"], "ref.wav")


if __name__ == "__main__":
    unittest.main()
