import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from youtube_uploader import (
    YOUTUBE_SCOPES,
    credentials_from_environment,
    load_metadata,
    make_video_body,
    publish_video,
)


class YouTubeUploaderTests(unittest.TestCase):
    def test_video_body_uses_public_visibility(self):
        body = make_video_body(
            {"title": "Short #Shorts", "description": "Description", "tags": ["shorts"]}
        )

        self.assertEqual(body["status"], {"privacyStatus": "public"})
        self.assertEqual(body["snippet"]["title"], "Short #Shorts")

    def test_credentials_include_scope_for_changing_existing_video_privacy(self):
        with patch.dict(
            os.environ,
            {
                "YOUTUBE_CLIENT_ID": "client-id",
                "YOUTUBE_CLIENT_SECRET": "client-secret",
                "YOUTUBE_REFRESH_TOKEN": "refresh-token",
            },
        ):
            credentials = credentials_from_environment()

        self.assertEqual(tuple(credentials.scopes), YOUTUBE_SCOPES)

    def test_publish_video_updates_only_status_to_public(self):
        with (
            patch("youtube_uploader.credentials_from_environment", return_value=object()),
            patch("googleapiclient.discovery.build") as build,
        ):
            publish_video("video-id")

        build.return_value.videos.return_value.update.assert_called_once_with(
            part="status",
            body={"id": "video-id", "status": {"privacyStatus": "public"}},
        )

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
