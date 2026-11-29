import json
import tempfile
import unittest
from pathlib import Path

from youtube_uploader import load_metadata, make_video_body


class YouTubeUploaderTests(unittest.TestCase):
    def test_video_body_always_uses_private_visibility(self):
        body = make_video_body(
            {"title": "Short #Shorts", "description": "Description", "tags": ["shorts"]}
        )

        self.assertEqual(body["status"], {"privacyStatus": "private"})
        self.assertEqual(body["snippet"]["title"], "Short #Shorts")

    def test_load_metadata_normalizes_fields_for_youtube_api(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video_meta.json"
            path.write_text(
                json.dumps(
                    {
                        "youtube_title": "  A Short #Shorts  ",
                        "youtube_description": "Description",
                        "youtube_tags": ["shorts"],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                load_metadata(path),
                {
                    "title": "A Short #Shorts",
                    "description": "Description",
                    "tags": ["shorts"],
                },
            )

    def test_load_metadata_rejects_titles_over_youtube_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video_meta.json"
            path.write_text(
                json.dumps({"youtube_title": "x" * 101}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "100 characters"):
                load_metadata(path)


if __name__ == "__main__":
    unittest.main()
