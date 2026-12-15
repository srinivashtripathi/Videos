import json
import os
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from unittest.mock import patch
from urllib.error import HTTPError

from check_gemini import check_gemini


class GeminiCheckTests(unittest.TestCase):
    def test_missing_secret_fails_without_network_call(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("check_gemini.urlopen") as send,
            self.assertRaisesRegex(RuntimeError, "GEMINI_API_KEY"),
        ):
            check_gemini()
        send.assert_not_called()

    def test_real_generation_request_uses_header_and_reports_success(self):
        result = {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch(
                "check_gemini.urlopen",
                return_value=BytesIO(json.dumps(result).encode()),
            ) as send,
            redirect_stdout(StringIO()) as output,
        ):
            check_gemini()
        request = send.call_args.args[0]
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        self.assertEqual(request.get_method(), "POST")
        self.assertIn("succeeded", output.getvalue())
        self.assertNotIn("test-key", output.getvalue())

    def test_api_error_fails_and_redacts_key(self):
        error = HTTPError(
            "https://generativelanguage.googleapis.com",
            429,
            "Quota exceeded",
            {},
            BytesIO(b'{"error":{"message":"Quota exceeded for test-key"}}'),
        )
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("check_gemini.urlopen", side_effect=error),
            self.assertRaisesRegex(RuntimeError, "HTTP 429") as caught,
        ):
            check_gemini()
        self.assertNotIn("test-key", str(caught.exception))

    def test_empty_or_blocked_generation_is_not_reported_as_success(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
            patch("check_gemini.urlopen", return_value=BytesIO(b"{}")),
            self.assertRaisesRegex(RuntimeError, "no generated text"),
        ):
            check_gemini()


if __name__ == "__main__":
    unittest.main()
