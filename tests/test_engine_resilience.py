import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import edge_tts
import engine


class EngineResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_api_safeguards_only_require_claude(self):
        environment = {
            "CLAUDE_API_KEY": "claude-key",
            "NVIDIA_API_KEY": "ignored",
            "KIMI_API_KEY": "ignored",
            "FLUX_API_KEY": "ignored",
            "WAN_API_KEY": "ignored",
            "FAL_KEY": "ignored",
        }
        with (
            patch.dict(os.environ, environment, clear=True),
            patch("engine.ClaudeHealer", return_value=object()) as healer,
        ):
            safeguards = engine.APISafeguardManager()

        self.assertEqual(safeguards.claude_model, "claude-sonnet-5-5")
        self.assertEqual(safeguards.claude_key, "claude-key")
        healer.assert_called_once_with("claude-key", "claude-sonnet-5-5")
        self.assertFalse(any(key in safeguards.__dict__ for key in ("nvidia", "kimi", "flux", "wan")))

    def test_api_safeguards_fail_when_claude_key_is_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "CLAUDE_API_KEY"):
                engine.APISafeguardManager()

    def test_blender_scene_render_is_routed_through_renderer_and_validated(self):
        class FakeVideoClip:
            duration = 5
            w = 720
            h = 1280

            def __init__(self, path):
                self.path = path
                self.closed = False

            def get_frame(self, timestamp):
                value = int(timestamp * 40)
                return engine.np.full((64, 64, 3), value, dtype=engine.np.uint8)

            def close(self):
                self.closed = True

        clip = FakeVideoClip("scene_1.mp4")
        scene = {"image_prompt": "A planet", "motion_prompt": "A moon orbits", "scene_index": 1}
        with (
            patch("blender_renderer.render_blender_scene", return_value="scene_1.mp4") as render,
            patch("engine.VideoFileClip", return_value=clip),
        ):
            result = engine.MediaEngine.generate_animated_scene(scene, 1)

        self.assertEqual(result, ("video", "scene_1.mp4"))
        render.assert_called_once_with(scene, "scene_1.mp4", duration=5)
        self.assertTrue(clip.closed)

    def test_blender_scene_rejects_motionless_render(self):
        clip = SimpleNamespace(
            duration=5,
            w=720,
            h=1280,
            get_frame=lambda timestamp: engine.np.zeros((64, 64, 3), dtype=engine.np.uint8),
            close=Mock(),
        )
        with (
            patch("blender_renderer.render_blender_scene", return_value="scene_1.mp4"),
            patch("engine.VideoFileClip", return_value=clip),
        ):
            with self.assertRaisesRegex(ValueError, "no discernible motion"):
                engine.MediaEngine.generate_animated_scene({"image_prompt": "A planet"}, 1)

        clip.close.assert_called_once()

    def test_formula_scene_uses_manim_without_invoking_blender(self):
        with (
            patch("manim_renderer.render_formula_scene", return_value="scene_2.mp4") as manim,
            patch("blender_renderer.render_blender_scene") as blender,
        ):
            result = engine.MediaEngine.generate_animated_scene(
                {"math_formula": r"E = mc^2"},
                2,
            )

        self.assertEqual(result, ("video", "scene_2.mp4"))
        manim.assert_called_once_with(r"E = mc^2", "scene_2.mp4")
        blender.assert_not_called()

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

    def test_claude_enrichment_preserves_draft_if_response_json_is_malformed(self):
        draft = {
            "script": "यह एक मौलिक हिंदी विज्ञान कहानी है।",
            "scenes": [{"image_prompt": "a planet", "motion_prompt": "rotates slowly"}],
            "youtube_title": "समय का रहस्य #Shorts",
            "youtube_description": "समय कैसे बदलता है? #Shorts",
            "youtube_tags": ["विज्ञान"],
        }
        claude = SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    content=[SimpleNamespace(type="text", text='{"broken": true,}')]
                )
            )
        )
        safeguards = SimpleNamespace(
            claude_key="claude-key",
            claude_model="claude-sonnet-5-5",
            target_scenes=1,
        )

        with patch("engine.anthropic.Anthropic", return_value=claude):
            result = engine.IntelligenceCore(safeguards).enrich_cinematics(draft)

        self.assertEqual(result, draft)

    def test_claude_json_repair_surfaces_api_failure(self):
        claude = SimpleNamespace(
            messages=SimpleNamespace(create=Mock(side_effect=RuntimeError("Claude unavailable")))
        )
        with patch("engine.anthropic.Anthropic", return_value=claude):
            healer = engine.ClaudeHealer("claude-key", "claude-sonnet-5-5")

        with self.assertRaisesRegex(RuntimeError, "could not repair the failed generated JSON"):
            healer.fix_error("generated JSON", "requested topic", "invalid JSON")

    def test_duration_calibration_preserves_story_when_claude_returns_malformed_json(self):
        data = {"script": "मौजूदा हिंदी कहानी।", "scenes": [{"image_prompt": "planet"}]}
        claude = SimpleNamespace(
            messages=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        content=[SimpleNamespace(type="text", text='{"script": "broken",}')]
                    )
                )
            )
        )
        with patch("engine.anthropic.Anthropic", return_value=claude):
            healer = engine.ClaudeHealer("claude-key", "claude-sonnet-5-5")

        with patch("builtins.print") as log:
            result = healer.calibrate_hindi_duration(data, 67, 57, 64, 11)

        self.assertIs(result, data)
        self.assertTrue(
            any("preserving the existing story" in str(call) for call in log.call_args_list)
        )

    def test_duration_calibration_preserves_story_when_claude_api_fails(self):
        data = {"script": "मौजूदा हिंदी कहानी।", "scenes": [{"image_prompt": "planet"}]}
        claude = SimpleNamespace(
            messages=SimpleNamespace(create=Mock(side_effect=RuntimeError("Claude unavailable")))
        )
        with patch("engine.anthropic.Anthropic", return_value=claude):
            healer = engine.ClaudeHealer("claude-key", "claude-sonnet-5-5")

        with patch("builtins.print") as log:
            result = healer.calibrate_hindi_duration(data, 67, 57, 64, 11)

        self.assertIs(result, data)
        self.assertTrue(
            any("Claude unavailable" in str(call) for call in log.call_args_list)
        )

    async def test_saturated_tts_rate_skips_another_claude_call_for_valid_short(self):
        data = {
            "script": "एक मौजूदा कहानी।",
            "scenes": [{"image_prompt": "planet", "motion_prompt": "orbit"}],
        }
        healer = SimpleNamespace(calibrate_hindi_duration=Mock())
        safeguards = SimpleNamespace(
            min_duration=57,
            max_duration=64,
            hindi_rate="+35%",
            hindi_pitch="+2Hz",
            target_scenes=11,
            healer=healer,
            safe_call=Mock(side_effect=[data, data]),
        )
        audio_clip = SimpleNamespace(duration=66.6, close=Mock())

        with (
            patch("sys.argv", ["engine.py", "--prepare-render-package", "package"]),
            patch("engine.APISafeguardManager", return_value=safeguards),
            patch("engine.IntelligenceCore"),
            patch.object(engine.PeakTrendCrawler, "get_best_viral_topic", return_value="topic"),
            patch(
                "engine.MediaEngine.generate_hindi_voiceover",
                new=AsyncMock(return_value=("voice.mp3", [])),
            ) as voiceover,
            patch("engine.AudioFileClip", return_value=audio_clip),
            patch("engine.save_youtube_metadata"),
            patch("engine.build_render_package") as build_package,
        ):
            await engine.main()

        self.assertEqual(voiceover.await_count, 1)
        healer.calibrate_hindi_duration.assert_not_called()
        build_package.assert_called_once_with(data, "topic", "voice.mp3", 66.6, "package")

    def test_video_generation_rejects_motionless_clips(self):
        clip = SimpleNamespace(
            duration=5,
            w=720,
            h=1280,
            get_frame=lambda timestamp: engine.np.zeros((64, 64, 3), dtype=engine.np.uint8),
        )

        with self.assertRaisesRegex(ValueError, "no discernible motion"):
            engine.validate_video_clip(clip)

    def test_topic_classifier_covers_requested_educational_domains(self):
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("Ancient Roman ruins uncovered"), "history")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("NASA reports a new planet"), "science")
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("A new proof in number theory"), "mathematics")
        self.assertEqual(
            engine.PeakTrendCrawler._infer_domain("New research in behavioral economics"),
            "social_sciences",
        )
        self.assertEqual(engine.PeakTrendCrawler._infer_domain("An unexpected fact about bridges"), "general_knowledge")
        self.assertEqual(
            engine.PeakTrendCrawler._infer_domain("A funny astronaut story from the space station"),
            "space_exploration",
        )
        self.assertEqual(
            engine.PeakTrendCrawler._infer_domain("The hilarious history behind an ancient invention"),
            "history",
        )

    def test_scheduled_topic_domain_rotates_across_ten_subjects(self):
        first_run = datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}):
            domains = [
                engine.PeakTrendCrawler._scheduled_topic_domain(
                    first_run + timedelta(hours=12 * slot)
                )
                for slot in range(10)
            ]

        self.assertEqual(
            set(domains),
            set(engine.PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS),
        )

    def test_manual_runs_do_not_force_scheduled_subject(self):
        with patch.dict(os.environ, {"GITHUB_EVENT_NAME": "workflow_dispatch"}):
            self.assertIsNone(
                engine.PeakTrendCrawler._scheduled_topic_domain(
                    datetime(2026, 1, 1, 8, tzinfo=timezone.utc)
                )
            )

    def test_scheduled_run_uses_evergreen_fallback_when_all_sources_are_empty(self):
        safeguards = SimpleNamespace(claude_key="claude-key", claude_model="claude-sonnet-5-5")
        with (
            patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}),
            patch.object(engine.PeakTrendCrawler, "_load_used_topics", return_value=set()),
            patch.object(engine.PeakTrendCrawler, "_fetch_google_trends", return_value=[]),
            patch.object(engine.PeakTrendCrawler, "_fetch_google_news_global", return_value=[]),
            patch.object(engine.PeakTrendCrawler, "_fetch_reddit_velocity", return_value=[]),
            patch.object(
                engine.PeakTrendCrawler,
                "_scheduled_topic_domain",
                return_value="mathematics",
            ),
            patch.object(engine.PeakTrendCrawler, "_save_used_topic") as save_topic,
        ):
            topic = engine.PeakTrendCrawler.get_best_viral_topic(safeguards)

        self.assertEqual(
            topic,
            engine.PeakTrendCrawler.SCHEDULED_FALLBACK_TOPICS["mathematics"],
        )
        save_topic.assert_called_once_with(topic)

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

    def test_scheduled_topic_preference_does_not_exclude_other_fresh_topics(self):
        safeguards = SimpleNamespace(claude_key="claude-key", claude_model="claude-sonnet-5-5")
        candidate = {
            "title": "A funny historical story about an unexpected invention",
            "source": "GoogleNews-GB-history",
            "domain": "history",
            "base_score": 80,
        }
        selector = SimpleNamespace(
            messages=SimpleNamespace(
                create=Mock(
                    return_value=SimpleNamespace(
                        content=[
                            SimpleNamespace(
                                type="text",
                                text='{"chosen_index": 1, "viral_hindi_angle": "A funny historical angle"}',
                            )
                        ]
                    )
                )
            )
        )
        with (
            patch.dict(os.environ, {"GITHUB_EVENT_NAME": "schedule"}),
            patch.object(engine.PeakTrendCrawler, "_load_used_topics", return_value=set()),
            patch.object(engine.PeakTrendCrawler, "_fetch_google_trends", return_value=[candidate]),
            patch.object(engine.PeakTrendCrawler, "_fetch_google_news_global", return_value=[]),
            patch.object(engine.PeakTrendCrawler, "_fetch_reddit_velocity", return_value=[]),
            patch.object(engine.PeakTrendCrawler, "_scheduled_topic_domain", return_value="mathematics"),
            patch.object(engine.PeakTrendCrawler, "_save_used_topic"),
            patch("engine.anthropic.Anthropic", return_value=selector),
        ):
            topic = engine.PeakTrendCrawler.get_best_viral_topic(safeguards)

        self.assertIn(candidate["title"], topic)

    def test_global_news_sources_cover_multiple_regions_and_interest_queries(self):
        response = SimpleNamespace(
            content=b"<rss><channel><item><title>A sample story - Publisher</title></item></channel></rss>",
            raise_for_status=Mock(),
        )
        with patch("engine.requests.get", return_value=response) as get:
            candidates = engine.PeakTrendCrawler._fetch_google_news_global()

        self.assertGreaterEqual(get.call_count, 15)
        self.assertEqual(len(candidates), get.call_count)
        sources = {candidate["source"] for candidate in candidates}
        self.assertTrue(any("US" in source for source in sources))
        self.assertTrue(any("IN" in source for source in sources))
        self.assertTrue(any("GB" in source for source in sources))
        self.assertTrue(any("JP" in source for source in sources))
        self.assertTrue(any("DE" in source for source in sources))
        self.assertTrue(
            any(candidate.get("domain") == "space_exploration" for candidate in candidates)
        )
        self.assertTrue(any(candidate.get("domain") == "history" for candidate in candidates))
        queries = [
            call.kwargs.get("params", {}).get("q", "")
            for call in get.call_args_list
            if call.kwargs.get("params")
        ]
        self.assertTrue(any("funny history" in query for query in queries))
        self.assertTrue(any("astronaut" in query for query in queries))

    def test_google_trends_scan_nine_global_regions(self):
        response = SimpleNamespace(content=b"<rss />", raise_for_status=Mock())
        with patch("engine.requests.get", return_value=response) as get:
            engine.PeakTrendCrawler._fetch_google_trends()

        self.assertEqual(
            {call.kwargs["params"]["geo"] for call in get.call_args_list},
            {"IN", "US", "GB", "CA", "AU", "JP", "DE", "BR", "MX"},
        )

    def test_story_prompts_request_original_anime_claymation_style(self):
        prompt_texts = []
        output = {
            "script": "एक दिलचस्प कहानी।",
            "scenes": [{"image_prompt": "anime claymation", "motion_prompt": "stop motion action"}],
            "youtube_title": "दिलचस्प कहानी #Shorts",
            "youtube_description": "एक दिलचस्प कहानी #Shorts",
            "youtube_tags": ["विज्ञान"],
        }

        def create_message(**kwargs):
            prompt_texts.append(kwargs["messages"][0]["content"])
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=json.dumps(output, ensure_ascii=False))]
            )

        safeguards = SimpleNamespace(
            claude_key="claude-key",
            claude_model="claude-sonnet-5-5",
            target_scenes=1,
        )
        with patch(
            "engine.anthropic.Anthropic",
            return_value=SimpleNamespace(messages=SimpleNamespace(create=create_message)),
        ):
            intelligence = engine.IntelligenceCore(safeguards)
            intelligence.draft_hindi_viral("एक मज़ेदार अंतरिक्ष कहानी")
            intelligence.enrich_cinematics(output)

        self.assertTrue(all("claymation" in prompt.lower() for prompt in prompt_texts))
        self.assertTrue(all("anime-inspired" in prompt.lower() for prompt in prompt_texts))
        self.assertTrue(all("fingerprints" in prompt.lower() for prompt in prompt_texts))
        self.assertTrue(all("do not imitate" in prompt.lower() for prompt in prompt_texts))

    def test_tts_rate_calibration_targets_duration_and_enforces_safe_bounds(self):
        self.assertEqual(engine.calibrated_tts_rate("+10%", 66.96, 60.5), "+22%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 100, 60.5), "+35%")
        self.assertEqual(engine.calibrated_tts_rate("+10%", 40, 60.5), "-20%")
        with self.assertRaisesRegex(ValueError, "Unsupported Hindi voice rate"):
            engine.calibrated_tts_rate("fast", 60, 60)

    def test_short_duration_accepts_calibration_drift_but_enforces_youtube_limit(self):
        self.assertTrue(engine.is_youtube_short_duration(66.96))
        self.assertTrue(engine.is_youtube_short_duration(180))
        self.assertFalse(engine.is_youtube_short_duration(0))
        self.assertFalse(engine.is_youtube_short_duration(180.01))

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
