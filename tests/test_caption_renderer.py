import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import engine


class CaptionRendererTests(unittest.TestCase):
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
