import tempfile
import unittest
from pathlib import Path
from unittest import mock

from finetuning import train_lora_gemma4
from finetuning.train_lora_gemma4 import next_output_dir, remove_if_empty


class NextOutputDirTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.backend_dir = Path(folder.name)
        self.outputs_dir = self.backend_dir / "models" / "outputs"
        register = mock.patch.object(train_lora_gemma4.atexit, "register")
        self.register = register.start()
        self.addCleanup(register.stop)

    def test_reserves_the_directory_so_the_next_run_gets_another_version(self):
        first = next_output_dir(self.backend_dir)
        second = next_output_dir(self.backend_dir)
        self.assertEqual(first, self.outputs_dir / "miku_gemma4_v1")
        self.assertEqual(second, self.outputs_dir / "miku_gemma4_v2")
        self.assertTrue(first.is_dir() and second.is_dir())
        self.register.assert_called_with(remove_if_empty, second)

    def test_continues_after_the_highest_existing_version(self):
        (self.outputs_dir / "miku_gemma4_v6").mkdir(parents=True)
        self.assertEqual(next_output_dir(self.backend_dir).name, "miku_gemma4_v7")

    def test_moves_on_when_the_version_was_taken_meanwhile(self):
        self.outputs_dir.mkdir(parents=True)
        (self.outputs_dir / "miku_gemma4_v1").touch()
        self.assertEqual(next_output_dir(self.backend_dir).name, "miku_gemma4_v2")

    def test_remove_if_empty_keeps_directories_with_output(self):
        empty = next_output_dir(self.backend_dir)
        used = next_output_dir(self.backend_dir)
        (used / "adapter_model.safetensors").touch()
        remove_if_empty(empty)
        remove_if_empty(used)
        self.assertFalse(empty.exists())
        self.assertTrue(used.is_dir())


if __name__ == "__main__":
    unittest.main()
