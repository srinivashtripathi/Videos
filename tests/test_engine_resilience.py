import asyncio
import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import edge_tts
from PIL import Image

import engine


class EngineResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_topic_classifier_covers_history_science_and_internet_domains(self):
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("Ancient Roman ruins uncovered"), "history")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("NASA reports a new planet"), "science")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("Award-winning science experiment"), "science")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("A viral Reddit creator trend"), "internet_culture")

    def test_topic_shortlist_prefers_distinct_domains(self):
        candidates = [
            {"title": "Science 1", "domain": "science"},
            {"title": "Science 2", "domain": "science"},
            {"title": "History", "domain": "history"},
            {"title": "Internet", "domain": "internet_culture"},
            {"title": "Culture", "domain": "arts_and_culture"},
            {"title": "Science 3", "domain": "science"},
        ]

        shortlist = engine.PeakTrendCrawler._diverse_shortlist(candidates, limit=4)

        self.assertEqual(
            [item["domain"] for item in shortlist],
            ["science", "history", "internet_culture", "arts_and_culture"],
        )

    def test_video_generation_rejects_landscape_model_output_and_fails_over(self):
        class FakeVideoClip:
            def __init__(self, path, width, height):
                self.duration = 5
                self.w = width
                self.h = height
                self.closed = False

            def close(self):
                self.closed = True

        rejected_clip = FakeVideoClip("unused", 1920, 1080)
        accepted_clip = FakeVideoClip("unused", 720, 1280)
        poll = object.__new__(engine.PollinationsHub)
        poll.catalog = {"video": ["first-model", "second-model"]}
        poll.headers = {}
        response = SimpleNamespace(
            content=b"x" * 30000,
            headers={"Content-Type": "video/mp4"},
            raise_for_status=lambda: None,
        )

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.mp4"
            with (
                patch("engine.requests.get", return_value=response) as get,
                patch(
                    "engine.VideoFileClip",
                    side_effect=[rejected_clip, accepted_clip],
                ),
            ):
                result = poll.generate_video("explorer runs", str(output_path), [])

            self.assertEqual(result, str(output_path))
            self.assertEqual(output_path.read_bytes(), response.content)
            self.assertEqual(get.call_count, 2)
            self.assertTrue(rejected_clip.closed)
            self.assertFalse((Path(directory) / "scene.part.mp4").exists())

    def test_image_generation_validates_and_normalizes_image_payload(self):
        image_bytes = BytesIO()
        Image.effect_noise((512, 768), 80).convert("RGB").save(image_bytes, format="PNG")
        response = SimpleNamespace(
            content=image_bytes.getvalue(),
            headers={"Content-Type": "image/png"},
            raise_for_status=lambda: None,
        )
        poll = object.__new__(engine.PollinationsHub)
        poll.catalog = {"image": ["image-model"]}
        poll.headers = {}

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "scene.jpg"
            with patch("engine.requests.get", return_value=response):
                result = poll.generate_image("3D animated forest", str(output_path), [])

            self.assertEqual(result, str(output_path))
            with Image.open(output_path) as generated_image:
                self.assertEqual(generated_image.format, "JPEG")
                self.assertEqual(generated_image.size, (512, 768))

    def test_anthropic_response_skips_thinking_blocks(self):
        response = SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"script": "A story"}'),
            ]
        )

        self.assertEqual(engine.anthropic_response_text(response), '{"script": "A story"}')

    def test_anthropic_response_reads_mapping_blocks(self):
        response = {
            "content": [
                {"type": "thinking", "thinking": "draft"},
                {"type": "text", "text": "  A story  "},
            ]
        }

        self.assertEqual(engine.anthropic_response_text(response), "A story")

    def test_anthropic_response_requires_a_text_block(self):
        response = SimpleNamespace(
            content=[SimpleNamespace(type="thinking")],
            stop_reason="max_tokens",
        )

        with self.assertRaisesRegex(ValueError, "stop_reason='max_tokens'.*block_types"):
            engine.anthropic_response_text(response)

    def test_tts_rate_calibration_targets_duration_and_enforces_safe_bounds(self):
        self.assertEqual(engine.calibrated_tts_rate("+10%", 66.96, 60.5), "+22%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 100, 60.5), "+35%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 40, 60.5), "-20%")
        with self.assertRaisesRegex(ValueError, "Unsupported Hindi voice rate"):
            engine.calibrated_tts_rate("fast", 60, 60)

    async def test_voiceover_retries_and_uses_fallback_voice(self):
        requested_voices = []

        class FakeCommunicate:
            def __init__(self, *, voice, **kwargs):
                self.voice = voice

            async def stream(self):
                requested_voices.append(self.voice)
                if self.voice == "hi-IN-MadhurNeural":
                    raise edge_tts.exceptions.NoAudioReceived("temporary service failure")
                yield {"type": "audio", "data": b"audio"}

        class FakeSubMaker:
            def feed(self, chunk):
                pass

            def get_srt(self):
                return ""

        settings = SimpleNamespace(
            hindi_voice="hi-IN-MadhurNeural",
            hindi_rate="+10%",
            hindi_pitch="+2Hz",
        )
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                audio_path = Path(directory) / "audio_hi.mp3"
                with (
                    patch("engine.edge_tts.Communicate", FakeCommunicate),
                    patch("engine.edge_tts.SubMaker", FakeSubMaker),
                    patch("engine.asyncio.sleep", new=AsyncMock()),
                ):
                    result_path, _ = await engine.MediaEngine.generate_hindi_voiceover(
                        "एक रहस्यमयी कहानी।", settings, str(audio_path)
                    )

                self.assertEqual(Path(result_path).read_bytes(), b"audio")
                self.assertEqual(
                    requested_voices,
                    ["hi-IN-MadhurNeural", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural"],
                )
            finally:
                os.chdir(previous_directory)


if __name__ == "__main__":
    unittest.main()
