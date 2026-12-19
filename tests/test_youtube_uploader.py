import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from youtube_uploader import make_video_body, upload_video


class YouTubeUploaderTests(unittest.TestCase):
    def test_public_video_body_contains_metadata_and_language(self):
        body = make_video_body({"title": "Title", "description": "Desc", "tags": ["shorts"]})
        self.assertEqual(body["status"], {"privacyStatus": "public", "selfDeclaredMadeForKids": False})
        self.assertEqual(body["snippet"]["categoryId"], "27")  # Education
        self.assertEqual(body["snippet"]["defaultAudioLanguage"], "en")

    def test_upload_requests_public_and_attaches_srt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, metadata, receipt = root / "video.mp4", root / "meta.json", root / "receipt.json"
            video.write_bytes(b"video")
            metadata.write_text(json.dumps({"youtube_title": "Title", "youtube_tags": ["shorts"], "language": "en", "srt_file": "subs.srt"}), encoding="utf-8")
            request = Mock()
            request.next_chunk.return_value = (None, {"id": "video-id", "status": {"privacyStatus": "public"}})
            with patch("youtube_uploader.credentials_from_environment", return_value=object()), patch("googleapiclient.discovery.build") as build, patch("googleapiclient.http.MediaFileUpload"), patch("youtube_uploader.attach_captions", return_value=True) as captions:
                build.return_value.videos.return_value.insert.return_value = request
                result = upload_video(video, metadata, receipt)
        self.assertEqual(result, "video-id")
        self.assertEqual(build.return_value.videos.return_value.insert.call_args.kwargs["body"]["status"]["privacyStatus"], "public")
        captions.assert_called_once_with(build.return_value, "video-id", Path("subs.srt"), "en")

    def test_private_response_saves_receipt_and_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, metadata, receipt = root / "video.mp4", root / "meta.json", root / "receipt.json"
            video.write_bytes(b"video")
            metadata.write_text(json.dumps({"youtube_title": "Title"}), encoding="utf-8")
            request = Mock()
            request.next_chunk.return_value = (None, {"id": "video-id", "status": {"privacyStatus": "private"}})
            with patch("youtube_uploader.credentials_from_environment", return_value=object()), patch("googleapiclient.discovery.build") as build, patch("googleapiclient.http.MediaFileUpload"):
                build.return_value.videos.return_value.insert.return_value = request
                with self.assertRaisesRegex(RuntimeError, "instead of 'public'"):
                    upload_video(video, metadata, receipt)
                self.assertEqual(json.loads(receipt.read_text())["video_id"], "video-id")
                with self.assertRaisesRegex(RuntimeError, "receipt already exists"):
                    upload_video(video, metadata, receipt)
                request.next_chunk.assert_called_once()


if __name__ == "__main__":
    unittest.main()
