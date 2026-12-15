import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import engine


class CaptionRendererTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for caption layout.")
    def test_portrait_captions_remain_inside_bottom_safe_area(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "portrait.mp4"
            subtitle_path = Path(directory) / "subs.srt"
            subtitle_path.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nA surprising space story\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=1080x1920:r=1:d=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video_path),
                ],
                capture_output=True, check=True, timeout=30,
            )
            engine.Assembler._burn_subtitles(str(video_path), str(subtitle_path))
            result = subprocess.run(
                [
                    "ffmpeg", "-i", str(video_path), "-vf", "bbox=min_val=32",
                    "-frames:v", "1", "-f", "null", "-",
                ],
                capture_output=True, text=True, check=True, timeout=30,
            )
            bounds = re.search(r"x1:(\d+) x2:(\d+) y1:(\d+) y2:(\d+)", result.stderr)

        self.assertIsNotNone(bounds, result.stderr)
        x1, x2, y1, y2 = map(int, bounds.groups())
        self.assertGreaterEqual(x1, 90)
        self.assertLess(x2, 990)
        self.assertGreater(y1, 1400)
        self.assertLess(y2, 1700)

    def test_caption_preparation_groups_word_timed_hindi_cues(self):
        source = (
            "1\n00:00:00,000 --> 00:00:00,180\nयह\n\n"
            "2\n00:00:00,180 --> 00:00:00,360\nएक\n\n"
            "3\n00:00:00,360 --> 00:00:00,540\nरहस्यमयी\n\n"
            "4\n00:00:00,540 --> 00:00:00,720\nविज्ञान\n\n"
            "5\n00:00:00,720 --> 00:00:00,900\nकहानी।\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            subtitle_path = Path(directory) / "subs_hi.srt"
            subtitle_path.write_text(source, encoding="utf-8")

            count = engine.prepare_caption_srt("ignored fallback", 2, str(subtitle_path))
            result = subtitle_path.read_text(encoding="utf-8")

        self.assertEqual(count, 1)
        self.assertIn("यह एक रहस्यमयी विज्ञान कहानी।", result)
        self.assertIn("00:00:00,000 --> 00:00:00,900", result)

    def test_caption_preparation_builds_timed_fallback_when_tts_has_no_cues(self):
        with tempfile.TemporaryDirectory() as directory:
            subtitle_path = Path(directory) / "subs_hi.srt"
            subtitle_path.write_text("", encoding="utf-8")

            count = engine.prepare_caption_srt(
                "यह एक रोचक विज्ञान कहानी है और यह बहुत अद्भुत है।",
                10,
                str(subtitle_path),
            )
            result = subtitle_path.read_text(encoding="utf-8")

        self.assertEqual(count, 3)
        self.assertIn("यह एक रोचक विज्ञान कहानी", result)
        self.assertIn("00:00:10,000", result)

    def test_caption_burn_uses_ffmpeg_hindi_font_and_replaces_video(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "final.mp4"
            subtitle_path = Path(directory) / "subs_hi.srt"
            video_path.write_bytes(b"original video")
            subtitle_path.write_text("1\n00:00:00,000 --> 00:00:01,000\nनमस्ते\n", encoding="utf-8")

            def fake_run(command, **kwargs):
                Path(command[-1]).write_bytes(b"captioned video" * 100)
                return SimpleNamespace(returncode=0, stderr="", stdout="")

            with (
                patch("engine.shutil.which", return_value="ffmpeg"),
                patch("engine.subprocess.run", side_effect=fake_run) as run,
            ):
                engine.Assembler._burn_subtitles(str(video_path), str(subtitle_path))

            command = run.call_args.args[0]
            self.assertIn("Noto Sans Devanagari", command[command.index("-vf") + 1])
            self.assertEqual(video_path.read_bytes(), b"captioned video" * 100)
            self.assertFalse(Path(f"{video_path}.captioned.mp4").exists())

    def test_caption_burn_reports_ffmpeg_failure_without_replacing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "final.mp4"
            subtitle_path = Path(directory) / "subs_hi.srt"
            video_path.write_bytes(b"original video")
            subtitle_path.write_text("caption", encoding="utf-8")

            with (
                patch("engine.shutil.which", return_value="ffmpeg"),
                patch(
                    "engine.subprocess.run",
                    return_value=SimpleNamespace(
                        returncode=1,
                        stderr="libass unavailable",
                        stdout="",
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "libass unavailable"):
                    engine.Assembler._burn_subtitles(str(video_path), str(subtitle_path))

            self.assertEqual(video_path.read_bytes(), b"original video")


if __name__ == "__main__":
    unittest.main()
