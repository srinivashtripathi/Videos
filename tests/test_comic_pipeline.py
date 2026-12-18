import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from engines.comic_dialogue_renderer import PAGE
from scripts import build_comic_short as builder
from scripts.local_llm import _extract_json, _validate_plan, generate_banter_plan


class LocalLLMTests(unittest.TestCase):
    def test_extracts_json_after_thinking_and_prose(self):
        value = _extract_json('<think>reasoning</think>Here: {"lines": [], "topic": "x"} trailing')
        self.assertEqual(value["topic"], "x")

    def test_plan_preserves_six_lines_and_youtube_limits(self):
        plan = _validate_plan({
            "topic": "test", "youtube_title": "A" * 99,
            "youtube_tags": ["comedy", "comedy", "animation"],
            "lines": [{"text": f"Line {index}"} for index in range(6)],
        }, "red_car_sunset", "hi")
        self.assertEqual(len(plan["lines"]), 6)
        self.assertLessEqual(len(plan["youtube_title"]), 100)
        self.assertTrue(plan["youtube_title"].endswith("#Shorts"))
        self.assertEqual(plan["youtube_tags"], ["comedy", "animation"])

    def test_retries_invalid_inference_and_disables_thinking(self):
        llm = Mock()
        valid = json.dumps({"topic": "fresh", "lines": [{"text": "Hello"}] * 6})
        llm.create_chat_completion.side_effect = [{"choices": [{"message": {"content": "bad"}}]}, {"choices": [{"message": {"content": valid}}]}]
        with patch("scripts.local_llm.load_local_llm", return_value=llm):
            plan = generate_banter_plan("en", "red_car_sunset", [], preset_key="1.7b")
        self.assertEqual(plan["topic"], "fresh")
        self.assertEqual(llm.create_chat_completion.call_count, 2)
        self.assertIn("/no_think", llm.create_chat_completion.call_args.kwargs["messages"][1]["content"])


class ComicTimelineTests(unittest.TestCase):
    def test_timeline_separates_speakers_and_writes_non_overlapping_srt(self):
        plan = {
            "theme": "red_car_sunset", "pov_text": "Pov: test 😂", "sign_text": "HIGHWAY|ST",
            "lines": [
                {"speaker": "left", "text": "one two three four five six", "gap_after": -0.15, "rate": "bad"},
                {"speaker": "right", "text": "अब क्या करोगे", "gap_after": "bad", "camera": "closeup_right"},
            ],
        }
        audio = np.ones(16000, dtype=np.float32) * 0.1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("scripts.build_comic_short.synth_line_mp3") as synth, patch("scripts.build_comic_short.decode_mono_pcm", return_value=audio):
                async def save(*args):
                    Path(args[-1]).write_bytes(b"speech")
                synth.side_effect = save
                spec, wav, captions = builder.build_audio_and_timeline(plan, "hi", True, root)
            srt = root / "subs.srt"
            builder.write_srt(captions, srt)
            self.assertTrue(wav.is_file())
            self.assertIn("00:00:00,080 -->", srt.read_text(encoding="utf-8"))
            self.assertEqual(len(spec["amp_left"]), spec["total_frames"])
            self.assertEqual(len(captions), 3)
            self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(captions, captions[1:])))
            self.assertGreater(max(spec["amp_left"]), 0)
            self.assertGreater(max(spec["amp_right"]), 0)
            self.assertEqual(synth.await_args_list[0].args[2], "+8%")

    def test_no_audio_fails_instead_of_generating_empty_video(self):
        async def empty_clips(*args):
            return []
        with tempfile.TemporaryDirectory() as directory, patch("scripts.build_comic_short._synthesize_clips", side_effect=empty_clips):
            with self.assertRaisesRegex(ValueError, "no non-empty"):
                builder.build_audio_and_timeline({"lines": []}, "en", True, Path(directory))


class ComicRendererTests(unittest.TestCase):
    def test_page_contains_captions_and_both_themes(self):
        self.assertIn('id="caption-box"', PAGE)
        self.assertIn("window.renderFrame", PAGE)
        self.assertIn("SPEC.theme==='cafe_booth'", PAGE)
        self.assertIn("Noto Sans Devanagari", PAGE)

    def test_inset_argument_does_not_silently_drop_video(self):
        with self.assertRaises(NotImplementedError):
            from engines.comic_dialogue_renderer import render_comic_dialogue_video
            render_comic_dialogue_video({"total_frames": 1, "beats": [{}]}, Path("missing.wav"), Path("out.mp4"), Path("inset.mp4"))


if __name__ == "__main__":
    unittest.main()
