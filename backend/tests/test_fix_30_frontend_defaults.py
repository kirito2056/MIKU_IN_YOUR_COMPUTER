import json
import re
import shlex
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest import mock

from main import DEFAULT_ALLOWED_ORIGINS
from services.llamacpp_service import LlamaCppService

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


class DocumentLanguageParser(HTMLParser):
    language = None

    def handle_starttag(self, tag, attrs):
        if tag == "html":
            self.language = dict(attrs).get("lang")


class FrontendDefaultsTest(unittest.TestCase):
    def test_document_language_is_korean(self):
        parser = DocumentLanguageParser()
        parser.feed((FRONTEND / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(parser.language, "ko")

    def test_preview_uses_allowed_origin(self):
        package = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))
        args = shlex.split(package["scripts"]["serve"])
        self.assertIn("--port", args)
        port = args[args.index("--port") + 1]
        self.assertIn(f"http://localhost:{port}", DEFAULT_ALLOWED_ORIGINS)
        self.assertIn("--strictPort", args)

    def test_request_idle_timeout_outlasts_llama_stream_read(self):
        config = (FRONTEND / "src" / "config.ts").read_text(encoding="utf-8")
        timeout = re.search(r"\bWS_REQUEST_IDLE_TIMEOUT_MS\s*=\s*([\d_]+)\b", config)
        self.assertIsNotNone(timeout)
        with mock.patch("services.llamacpp_service.health_ok", return_value=False):
            llm = LlamaCppService(autostart=False)
        with (
            mock.patch("services.llamacpp_service.requests.get") as get,
            mock.patch("services.llamacpp_service.requests.post") as post,
        ):
            get.return_value.json.return_value = {"default_generation_settings": {"n_ctx": 8192}}
            list(llm.chat_stream("안녕"))
        read_timeout_seconds = post.call_args.kwargs["timeout"]
        self.assertGreater(int(timeout[1]), read_timeout_seconds * 1000)
