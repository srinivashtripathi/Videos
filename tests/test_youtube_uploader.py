import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from get_refresh_token import main as authorize_youtube
from youtube_uploader import (
    check_auth,
    credentials_from_environment,
    load_metadata,
    main,
    make_video_body,
    publish_video,
    upload_video,
)


class YouTubeUploaderTests(unittest.TestCase):
    def test_authorization_requests_fresh_offline_consent(self):
        with (
            patch("get_refresh_token.InstalledAppFlow") as flow_type,
            redirect_stdout(StringIO()),
        ):
            authorize_youtube()

        flow_type.from_client_secrets_file.return_value.run_local_server.assert_called_once_with(
            port=0, access_type="offline", prompt="consent"
        )

    def test_authorization_rejects_missing_refresh_token(self):
        with (
            patch("get_refresh_token.InstalledAppFlow") as flow_type,
            redirect_stdout(StringIO()) as output,
        ):
            flow = flow_type.from_client_secrets_file.return_value
            flow.run_local_server.return_value.refresh_token = None
            with self.assertRaisesRegex(RuntimeError, "did not return a refresh token"):
                authorize_youtube()

        self.assertNotIn("YOUR YOUTUBE_REFRESH_TOKEN IS", output.getvalue())

    def test_check_auth_refreshes_without_uploading(self):
        credentials = Mock()
        with (
            patch("youtube_uploader.credentials_from_environment", return_value=credentials),
            patch("google.auth.transport.requests.Request") as request,
            patch("googleapiclient.discovery.build") as build,
            redirect_stdout(StringIO()) as output,
        ):
            check_auth()

        credentials.refresh.assert_called_once_with(request.return_value)
        build.assert_not_called()
        self.assertIn("OAuth refresh succeeded", output.getvalue())

    def test_check_auth_explains_how_to_replace_revoked_token(self):
        from google.auth.exceptions import RefreshError

        credentials = Mock()
        credentials.refresh.side_effect = RefreshError("invalid_grant")
        with (
            patch("youtube_uploader.credentials_from_environment", return_value=credentials),
            patch("google.auth.transport.requests.Request"),
            self.assertRaisesRegex(RuntimeError, "replace YOUTUBE_REFRESH_TOKEN") as caught,
        ):
            check_auth()

        self.assertIsInstance(caught.exception.__cause__, RefreshError)

    def test_check_auth_cli_does_not_upload_or_publish(self):
        with (
            patch("sys.argv", ["youtube_uploader.py", "--check-auth"]),
            patch("youtube_uploader.check_auth") as check,
            patch("youtube_uploader.upload_video") as upload,
            patch("youtube_uploader.publish_video") as publish,
        ):
            main()

        check.assert_called_once_with()
        upload.assert_not_called()
        publish.assert_not_called()

    def test_video_body_uses_public_visibility(self):
        body = make_video_body(
            {"title": "Short #Shorts", "description": "Description", "tags": ["shorts"]}, made_for_kids=True
        )

        self.assertEqual(body["status"], {"privacyStatus": "public", "selfDeclaredMadeForKids": True})
        self.assertEqual(body["snippet"]["title"], "Short #Shorts")

    def test_upload_sends_public_status_and_reports_public_visibility(self):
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
            request.next_chunk.return_value = (None, {"id": "video-id", "status": {"privacyStatus": "public"}})
            output = StringIO()

            with (
                patch("youtube_uploader.credentials_from_environment", return_value=object()),
                patch("googleapiclient.discovery.build") as build,
                patch("googleapiclient.http.MediaFileUpload"),
                redirect_stdout(output),
            ):
                build.return_value.videos.return_value.insert.return_value = request
                result = upload_video(video_path, metadata_path, Path(directory) / "receipt.json", made_for_kids=True)
                receipt = json.loads((Path(directory) / "receipt.json").read_text())

        self.assertEqual(result, "video-id")
        self.assertEqual(
            build.return_value.videos.return_value.insert.call_args.kwargs["body"]["status"],
            {"privacyStatus": "public", "selfDeclaredMadeForKids": True},
        )
        request.next_chunk.assert_called_once_with(num_retries=5)
        self.assertEqual(receipt["video_id"], "video-id")
        self.assertEqual(receipt["privacy_status"], "public")
        self.assertIn("Uploaded public YouTube video", output.getvalue())

    def test_unconfirmed_visibility_saves_receipt_and_blocks_repeat_upload(self):
        for privacy in ("private", None):
            with self.subTest(privacy=privacy), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                video, metadata, receipt = root / "video.mp4", root / "meta.json", root / "receipt.json"
                video.write_bytes(b"video")
                metadata.write_text(json.dumps({"youtube_title": "Title"}), encoding="utf-8")
                with (
                    patch("youtube_uploader.credentials_from_environment", return_value=object()),
                    patch("googleapiclient.discovery.build") as build,
                    patch("googleapiclient.http.MediaFileUpload"),
                    redirect_stdout(StringIO()) as output,
                ):
                    build.return_value.videos.return_value.insert.return_value.next_chunk.return_value = (
                        None, {"id": "video-id", "status": {"privacyStatus": privacy}},
                    )
                    with self.assertRaisesRegex(RuntimeError, "privacy status"):
                        upload_video(video, metadata, receipt)
                    self.assertEqual(json.loads(receipt.read_text())["video_id"], "video-id")
                    self.assertIn("video-id", output.getvalue())
                    with self.assertRaisesRegex(RuntimeError, "receipt already exists"):
                        upload_video(video, metadata, receipt)
                    build.return_value.videos.return_value.insert.assert_called_once()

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
            build.return_value.videos.return_value.update.return_value.execute.return_value = {
                "status": {"privacyStatus": "public"},
            }
            publish_video("video-id")

        build.return_value.videos.return_value.update.assert_called_once_with(
            part="status",
            body={"id": "video-id", "status": {"privacyStatus": "public"}},
        )

    def test_publish_video_rejects_unconfirmed_visibility(self):
        with (
            patch("youtube_uploader.credentials_from_environment", return_value=object()),
            patch("googleapiclient.discovery.build") as build,
        ):
            build.return_value.videos.return_value.update.return_value.execute.return_value = {
                "status": {"privacyStatus": "private"},
            }
            with self.assertRaisesRegex(RuntimeError, "did not confirm public"):
                publish_video("video-id")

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
