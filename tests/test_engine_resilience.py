import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import edge_tts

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

    def test_anthropic_response_skips_thinking_blocks(self):
        response = SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"script": "A story"}'),
            ]
        )

        self.assertEqual(engine.anthropic_response_text(response), '{"script": "A story"}')

    def test_anthropic_response_requires_a_text_block(self):
        response = SimpleNamespace(content=[SimpleNamespace(type="thinking")])

        with self.assertRaisesRegex(ValueError, "did not contain a text block"):
            engine.anthropic_response_text(response)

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
