import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from youtube_uploader import (
    credentials_from_environment,
    load_metadata,
    make_video_body,
    publish_video,
    upload_video,
)


class YouTubeUploaderTests(unittest.TestCase):
    def test_video_body_uses_private_visibility(self):
        body = make_video_body(
            {"title": "Short #Shorts", "description": "Description", "tags": ["shorts"]}
        )

        self.assertEqual(body["status"], {"privacyStatus": "private"})
        self.assertEqual(body["snippet"]["title"], "Short #Shorts")

    def test_upload_sends_private_status_and_reports_private_visibility(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "short.mp4"
            video_path.write_bytes(b"video")
            metadata_path = Path(directory) / "video_meta.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "youtube_title": "Short #Shorts",
                        "youtube_description": "Description",
                        "youtube_tags": ["shorts"],
                    }
                ),
                encoding="utf-8",
            )
            request = Mock()
            request.next_chunk.return_value = (None, {"id": "video-id"})
            output = StringIO()

            with (
                patch("youtube_uploader.credentials_from_environment", return_value=object()),
                patch("googleapiclient.discovery.build") as build,
                patch("googleapiclient.http.MediaFileUpload"),
                redirect_stdout(output),
            ):
                build.return_value.videos.return_value.insert.return_value = request
                result = upload_video(video_path, metadata_path)

        self.assertEqual(result, "video-id")
        self.assertEqual(
            build.return_value.videos.return_value.insert.call_args.kwargs["body"]["status"],
            {"privacyStatus": "private"},
        )
        request.next_chunk.assert_called_once_with(num_retries=5)
        self.assertIn("Uploaded private YouTube video", output.getvalue())

    def test_credentials_use_scopes_granted_to_refresh_token(self):
        with patch.dict(
            os.environ,
            {
                "YOUTUBE_CLIENT_ID": "client-id",
                "YOUTUBE_CLIENT_SECRET": "client-secret",
                "YOUTUBE_REFRESH_TOKEN": "refresh-token",
            },
        ):
            credentials = credentials_from_environment()

        self.assertIsNone(credentials.scopes)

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
