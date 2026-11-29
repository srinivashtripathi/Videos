import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from instagram_uploader import (
    CloudinaryTemporaryVideo,
    InstagramReelsPublisher,
    cloudinary_signature,
    cloudinary_credentials_from_environment,
    load_instagram_caption,
    main,
)


class FakeResponse:
    def __init__(self, data=None, content=b""):
        self.data = data or {}
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class InstagramUploaderTests(unittest.TestCase):
    def test_cloudinary_signature_sorts_fields_and_appends_secret(self):
        self.assertEqual(
            cloudinary_signature({"timestamp": "123", "public_id": "clip"}, "secret"),
            hashlib.sha1(b"public_id=clip&timestamp=123secret").hexdigest(),
        )

    def test_cloudinary_credentials_parse_cloudinary_url_secret(self):
        with patch.dict(
            "os.environ",
            {"CLOUDINARY_URL": "cloudinary://123%40key:s%2Fcret@my-cloud"},
            clear=True,
        ):
            self.assertEqual(
                cloudinary_credentials_from_environment(),
                ("my-cloud", "123@key", "s/cret"),
            )

    def test_cloudinary_credentials_fall_back_to_individual_secrets(self):
        with patch.dict(
            "os.environ",
            {
                "CLOUDINARY_CLOUD_NAME": "my-cloud",
                "CLOUDINARY_API_KEY": "api-key",
                "CLOUDINARY_API_SECRET": "api-secret",
            },
            clear=True,
        ):
            self.assertEqual(
                cloudinary_credentials_from_environment(),
                ("my-cloud", "api-key", "api-secret"),
            )

    def test_cloudinary_url_rejects_malformed_secret_value(self):
        with patch.dict("os.environ", {"CLOUDINARY_URL": "https://not-cloudinary"}, clear=True):
            with self.assertRaisesRegex(ValueError, "CLOUDINARY_URL must use"):
                cloudinary_credentials_from_environment()

    def test_caption_combines_title_and_description_and_caps_length(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "video_meta.json"
            metadata.write_text(
                json.dumps(
                    {
                        "youtube_title": "A story #Shorts",
                        "youtube_description": "A description",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                load_instagram_caption(metadata),
                "A story #Shorts\n\nA description",
            )

            metadata.write_text(
                json.dumps(
                    {
                        "youtube_title": "A title",
                        "youtube_description": "x" * 2300,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(len(load_instagram_caption(metadata)), 2200)

    def test_publish_uploads_cloudinary_creates_processes_and_publishes_reel(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "short.mp4"
            video.write_bytes(b"mp4-data")
            metadata = Path(directory) / "video_meta.json"
            metadata.write_text(
                json.dumps(
                    {
                        "youtube_title": "A story #Shorts",
                        "youtube_description": "The caption",
                    }
                ),
                encoding="utf-8",
            )

            cloudinary = CloudinaryTemporaryVideo("cloud", "api-key", "api-secret")
            publisher = InstagramReelsPublisher(
                "instagram-token",
                cloudinary,
                poll_interval=0,
            )
            get_responses = [
                FakeResponse(data={"user_id": "ig-user-id", "username": "storytellers"}),
                FakeResponse(data={"status_code": "IN_PROGRESS", "status": "Processing"}),
                FakeResponse(data={"status_code": "FINISHED", "status": "Finished"}),
            ]
            post_responses = [
                FakeResponse(data={"secure_url": "https://res.cloudinary.com/cloud/video/upload/short.mp4"}),
                FakeResponse(data={"id": "container-id"}),
                FakeResponse(data={"id": "published-media-id"}),
                FakeResponse(data={"result": "ok"}),
            ]

            with (
                patch("instagram_uploader.requests.get", side_effect=get_responses) as get,
                patch("instagram_uploader.requests.post", side_effect=post_responses) as post,
                patch("instagram_uploader.time.sleep"),
            ):
                media_id = publisher.publish(video, metadata, run_id="workflow-123")

        self.assertEqual(media_id, "published-media-id")
        self.assertEqual(get.call_count, 3)
        self.assertEqual(post.call_count, 4)
        self.assertIn("/video/upload", post.call_args_list[0].args[0])
        self.assertEqual(post.call_args_list[1].kwargs["data"]["media_type"], "REELS")
        self.assertEqual(post.call_args_list[1].kwargs["data"]["video_url"],
                         "https://res.cloudinary.com/cloud/video/upload/short.mp4")
        self.assertEqual(post.call_args_list[1].kwargs["data"]["caption"],
                         "A story #Shorts\n\nThe caption")
        self.assertEqual(
            post.call_args_list[2].kwargs["data"],
            {"creation_id": "container-id"},
        )
        self.assertIn("/video/destroy", post.call_args_list[3].args[0])

    def test_publish_rejects_invalid_instagram_token_before_hosting_video(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "short.mp4"
            video.write_bytes(b"mp4-data")
            metadata = Path(directory) / "video_meta.json"
            metadata.write_text(
                json.dumps({"youtube_title": "A story #Shorts"}),
                encoding="utf-8",
            )
            publisher = InstagramReelsPublisher(
                "invalid-token",
                CloudinaryTemporaryVideo("cloud", "api-key", "api-secret"),
            )
            with (
                patch(
                    "instagram_uploader.requests.get",
                    side_effect=RuntimeError("Instagram token rejected"),
                ),
                patch("instagram_uploader.requests.post") as post,
            ):
                with self.assertRaisesRegex(RuntimeError, "token rejected"):
                    publisher.publish(video, metadata)

        post.assert_not_called()

    def test_main_checks_saved_token_even_when_cloudinary_is_not_configured(self):
        output = StringIO()
        with (
            patch.dict(
                "os.environ",
                {"INSTAGRAM_ACCESS_TOKEN": "do-not-print-this-token"},
                clear=True,
            ),
            patch(
                "instagram_uploader.requests.get",
                return_value=FakeResponse(
                    data={"user_id": "ig-user-id", "username": "storytellers"}
                ),
            ) as get,
            patch("instagram_uploader.requests.post") as post,
            redirect_stdout(output),
        ):
            main([])

        self.assertIn("Instagram access token is valid for @storytellers.", output.getvalue())
        self.assertIn("CLOUDINARY_CLOUD_NAME", output.getvalue())
        self.assertNotIn("do-not-print-this-token", output.getvalue())
        self.assertEqual(get.call_args.args[0], "https://graph.instagram.com/v27.0/me")
        self.assertEqual(
            get.call_args.kwargs["params"],
            {"fields": "user_id,username"},
        )
        post.assert_not_called()

    def test_load_caption_supports_retry_artifact_without_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_metadata = Path(directory) / "video_meta.json"
            self.assertEqual(
                load_instagram_caption(missing_metadata, "Dinosaur extinction #Reels"),
                "Dinosaur extinction #Reels",
            )


if __name__ == "__main__":
    unittest.main()
