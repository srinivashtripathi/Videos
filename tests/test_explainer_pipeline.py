"""Tests for the 3D explainer pipeline."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_explainer_short import (
    _load_fact_pack, _load_episode, _validate_episode,
    _chunk_caption_line, fmt_srt_time, _load_used_topics
)


class FactPackTests(unittest.TestCase):
    def test_mdi_inhaler_fact_pack_loads(self):
        fact_pack = _load_fact_pack("mdi_inhaler")
        self.assertEqual(fact_pack["topic_id"], "mdi_inhaler")
        self.assertEqual(fact_pack["niche"], "biology")
        self.assertGreater(len(fact_pack["sources"]), 0)
        for source in fact_pack["sources"]:
            self.assertIn("claim_id", source)
            self.assertIn("source_url", source)
            self.assertIn("publisher", source)

    def test_earth_seasons_fact_pack_loads(self):
        fact_pack = _load_fact_pack("earth_seasons")
        self.assertEqual(fact_pack["topic_id"], "earth_seasons")
        self.assertEqual(fact_pack["niche"], "space")

    def test_cell_biology_fact_pack_loads(self):
        fact_pack = _load_fact_pack("cell_biology")
        self.assertEqual(fact_pack["topic_id"], "cell_biology")
        self.assertEqual(fact_pack["niche"], "biology")


class EpisodeTests(unittest.TestCase):
    def test_mdi_inhaler_episode_loads(self):
        episode = _load_episode("mdi_inhaler")
        self.assertEqual(episode["episode_id"], "mdi_inhaler")
        self.assertEqual(episode["aspect"], [9, 16])
        self.assertEqual(episode["fps"], 30)
        self.assertGreater(len(episode["assets"]), 0)
        self.assertGreater(len(episode["beats"]), 0)

    def test_earth_seasons_episode_loads(self):
        episode = _load_episode("earth_seasons")
        self.assertEqual(episode["episode_id"], "earth_seasons")

    def test_cell_biology_episode_loads(self):
        episode = _load_episode("cell_biology")
        self.assertEqual(episode["episode_id"], "cell_biology")

    def test_episode_validates_against_fact_pack(self):
        fact_pack = _load_fact_pack("mdi_inhaler")
        episode = _load_episode("mdi_inhaler")
        validated = _validate_episode(episode, fact_pack)
        self.assertEqual(validated["episode_id"], "mdi_inhaler")

    def test_invalid_claim_id_raises(self):
        fact_pack = _load_fact_pack("mdi_inhaler")
        episode = _load_episode("mdi_inhaler")
        episode["beats"][0]["claim_ids"] = ["nonexistent_claim"]
        with self.assertRaises(ValueError):
            _validate_episode(episode, fact_pack)

    def test_invalid_action_type_raises(self):
        fact_pack = _load_fact_pack("mdi_inhaler")
        episode = _load_episode("mdi_inhaler")
        episode["beats"][0]["actions"][0]["type"] = "invalid_action"
        with self.assertRaises(ValueError):
            _validate_episode(episode, fact_pack)


class CaptionTests(unittest.TestCase):
    def test_fmt_srt_time(self):
        self.assertEqual(fmt_srt_time(0), "00:00:00,000")
        self.assertEqual(fmt_srt_time(1.5), "00:00:01,500")
        self.assertEqual(fmt_srt_time(65.25), "00:01:05,250")
        self.assertEqual(fmt_srt_time(3661), "01:01:01,000")

    def test_chunk_caption_line_basic(self):
        chunks = _chunk_caption_line("Hello world this is a test", 0.0, 2.0, max_words=3)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["text"], "Hello world this")
        self.assertEqual(chunks[1]["text"], "is a test")
        self.assertLessEqual(chunks[0]["end"], 2.0)

    def test_chunk_caption_line_empty(self):
        chunks = _chunk_caption_line("", 0.0, 1.0)
        self.assertEqual(chunks, [])

    def test_chunk_caption_line_timing_monotonic(self):
        chunks = _chunk_caption_line("word " * 20, 0.0, 10.0)
        for i in range(len(chunks) - 1):
            self.assertLessEqual(chunks[i]["end"], chunks[i + 1]["start"])


class UsedTopicsTests(unittest.TestCase):
    def test_load_used_topics_empty(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "used.json"
            topics = _load_used_topics(path)
            self.assertEqual(topics, [])

    def test_load_used_topics_existing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "used.json"
            path.write_text(json.dumps(["topic1", "topic2"]))
            topics = _load_used_topics(path)
            self.assertEqual(topics, ["topic1", "topic2"])

    def test_load_used_topics_invalid_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "used.json"
            path.write_text("not json")
            with self.assertRaises(ValueError):
                _load_used_topics(path)


class AssetGenerationTests(unittest.TestCase):
    def test_asset_generation_scripts_exist(self):
        self.assertTrue(Path("scripts/generate_assets.py").exists())
        self.assertTrue(Path("engines/blender_explainer_renderer.py").exists())


if __name__ == "__main__":
    unittest.main()