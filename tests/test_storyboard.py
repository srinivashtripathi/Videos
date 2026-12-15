import unittest

from storyboard import direct_storyboard, gesture_beats


class StoryboardTests(unittest.TestCase):
    def test_poster_and_orbital_beats_get_different_matching_sets(self):
        scenes = direct_storyboard([
            {"image_prompt": "An illustrator misreads a solar system poster", "environment": "Studio"},
            {"image_prompt": "Venus and a quasi-satellite orbit the Sun", "environment": "History"},
        ], "Zoozve")
        self.assertEqual(
            [(s["visual_subject"], s["environment"]) for s in scenes],
            [("poster", "Study"), ("venus_orbit", "Space")],
        )
        self.assertTrue(all(s["shot_type"] == "subject" for s in scenes))

    def test_model_cannot_fill_entire_story_with_same_presenter_shot(self):
        scenes = direct_storyboard([
            {
                "visual_subject": "asteroid", "shot_type": "presenter",
                "camera_shot": "wide", "gesture_sequence": ["Talking", "Talking"],
            }
            for _ in range(8)
        ])
        self.assertLessEqual(sum(s["shot_type"] == "presenter" for s in scenes), 2)
        self.assertTrue(all(a["camera_shot"] != b["camera_shot"] for a, b in zip(scenes, scenes[1:])))
        self.assertTrue(all(len(set(s["gesture_sequence"])) >= 2 for s in scenes))
        presenters = [s for s in scenes if s["shot_type"] == "presenter"]
        self.assertNotEqual(presenters[0]["gesture_sequence"], presenters[1]["gesture_sequence"])

    def test_supported_explicit_direction_and_unrelated_fields_survive(self):
        scene = direct_storyboard([{
            "visual_subject": "poster", "shot_type": "subject", "camera_shot": "detail",
            "gesture_sequence": ["Thinking", "Pointing"], "mouth_amplitudes": [0.2],
        }])[0]
        self.assertEqual(scene["camera_shot"], "detail")
        self.assertEqual(scene["gesture_sequence"], ["Thinking", "Pointing"])
        self.assertEqual(scene["mouth_amplitudes"], [0.2])

    def test_gesture_beats_cover_whole_scene_once_with_short_blends(self):
        beats = gesture_beats(["Thinking", "Pointing", "Surprised"], 72)
        self.assertEqual(beats, [
            ("Thinking", 1, 28), ("Pointing", 25, 52), ("Surprised", 49, 72),
        ])
        self.assertEqual(
            {f for _, start, end in beats for f in range(start, end + 1)},
            set(range(1, 73)),
        )

    def test_empty_gesture_timeline_is_rejected(self):
        with self.assertRaises(ValueError):
            gesture_beats([], 72)


if __name__ == "__main__":
    unittest.main()
