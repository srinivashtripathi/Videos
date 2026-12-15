import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_engine import select_render_engine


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

    def test_workbench_request_falls_back_to_available_eevee(self):
        scene_module = load_blender_scene()
        scene = SimpleNamespace(
            render=SimpleNamespace(
                bl_rna=SimpleNamespace(
                    properties={
                        "engine": SimpleNamespace(
                            enum_items=[SimpleNamespace(identifier="BLENDER_EEVEE")]
                        )
                    }
                ),
                engine=None,
            ),
            eevee=None,
        )
        with (
            patch.dict("os.environ", {"BLENDER_RENDER_ENGINE": "WORKBENCH"}),
            patch("builtins.print") as print_message,
        ):
            result = scene_module.configure_render_engine(scene)

        self.assertEqual(result, "Eevee")
        self.assertEqual(scene.render.engine, "BLENDER_EEVEE")
        print_message.assert_called_once()

    def test_workbench_request_falls_back_to_cpu_cycles(self):
        scene_module = load_blender_scene()
        scene = SimpleNamespace(
            render=SimpleNamespace(
                bl_rna=SimpleNamespace(
                    properties={
                        "engine": SimpleNamespace(
                            enum_items=[SimpleNamespace(identifier="CYCLES")]
                        )
                    }
                ),
                engine=None,
            ),
            cycles=SimpleNamespace(device=None, samples=None, use_denoising=None),
        )
        with patch.dict("os.environ", {"BLENDER_RENDER_ENGINE": "WORKBENCH"}):
            result = scene_module.configure_render_engine(scene)

        self.assertEqual(result, "Cycles CPU")
        self.assertEqual(scene.render.engine, "CYCLES")
        self.assertEqual(scene.cycles.device, "CPU")
        self.assertEqual(scene.cycles.samples, 16)
        self.assertTrue(scene.cycles.use_denoising)

    def test_workbench_is_selected_when_available(self):
        self.assertEqual(
            select_render_engine(
                {"BLENDER_WORKBENCH", "BLENDER_EEVEE_NEXT"}, "WORKBENCH"
            ),
            "BLENDER_WORKBENCH",
        )

    def test_workbench_request_errors_when_no_renderer_is_available(self):
        with self.assertRaisesRegex(RuntimeError, "none of Workbench, Eevee, or Cycles"):
            select_render_engine(set(), "WORKBENCH")


if __name__ == "__main__":
    unittest.main()
