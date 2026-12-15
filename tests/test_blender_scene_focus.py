import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def load_blender_scene():
    bpy_stub = types.ModuleType("bpy")
    mathutils_stub = types.ModuleType("mathutils")
    mathutils_stub.Vector = object
    script_path = Path(__file__).resolve().parents[1] / "blender_scene.py"
    spec = importlib.util.spec_from_file_location("blender_scene_test_target", script_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"bpy": bpy_stub, "mathutils": mathutils_stub}):
        spec.loader.exec_module(module)
    return module


class BlenderSceneFocusTests(unittest.TestCase):
    def test_prompt_focus_labels_match_subject_renderer_names(self):
        scene = load_blender_scene()
        examples = {
            "gravity": "Gravity bends an orbit around a planet",
            "atomic": "An electron moves around an atom",
            "neural": "Neurons form a human brain",
            "ocean": "A wave moves across the ocean",
            "prehistory": "A dinosaur fossil reveals extinction",
            "history": "An ancient empire builds a temple",
            "mathematics": "A geometry equation explains a number",
        }

        for expected, prompt in examples.items():
            with self.subTest(expected=expected):
                kind, _ = scene.focus_for_prompt(prompt)
                self.assertEqual(kind, expected)

    def test_gravity_prompt_uses_the_gravity_scene_builder(self):
        scene = load_blender_scene()
        marker = object()
        with (
            patch.object(scene, "build_gravity_subject", return_value=marker) as builder,
            patch.object(scene, "animate_rotation"),
        ):
            result = scene.build_subject("gravity", [None] * 5, 60)

        self.assertIs(result, marker)
        builder.assert_called_once()

    def test_dinosaur_prompt_uses_the_prehistory_scene_builder(self):
        scene = load_blender_scene()
        marker = object()
        with (
            patch.object(scene, "build_prehistory_subject", return_value=marker) as builder,
            patch.object(scene, "animate_rotation"),
        ):
            result = scene.build_subject("prehistory", [None] * 5, 60)

        self.assertIs(result, marker)
        builder.assert_called_once()


if __name__ == "__main__":
    unittest.main()
