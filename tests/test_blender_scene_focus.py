import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from blender_engine import activate_cycles_cpu, configure_cycles_cpu, select_render_engine


def load_blender_script(script_name):
    bpy_stub = types.ModuleType("bpy")
    mathutils_stub = types.ModuleType("mathutils")
    mathutils_stub.Vector = object
    script_path = Path(__file__).resolve().parents[1] / script_name
    repository_path = script_path.parent.resolve()
    module_name = f"{script_path.stem}_test_target"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    module = importlib.util.module_from_spec(spec)
    original_engine = sys.modules.pop("blender_engine", None)
    search_path = [
        entry
        for entry in sys.path
        if Path(entry or Path.cwd()).resolve() != repository_path
    ]
    try:
        with (
            patch.object(sys, "path", search_path),
            patch.dict(sys.modules, {"bpy": bpy_stub, "mathutils": mathutils_stub}),
        ):
            spec.loader.exec_module(module)
    finally:
        if original_engine is not None:
            sys.modules["blender_engine"] = original_engine
    return module


def load_blender_scene():
    return load_blender_script("blender_scene.py")


class BlenderSceneFocusTests(unittest.TestCase):
    def test_legacy_action_slot_is_bound_for_animation_and_nla(self):
        scene = load_blender_scene()
        slot = object()
        action = SimpleNamespace(name="Talking", slots=[slot])
        for owner in (SimpleNamespace(action=None), SimpleNamespace(action=None)):
            scene.bind_action(owner, action)
            self.assertIs(owner.action, action)
            self.assertIs(owner.action_slot, slot)

    def test_worker_uses_scene_frame_bounds_and_skips_completed_frames(self):
        class RenderSettings:
            __slots__ = (
                "engine", "use_persistent_data", "image_settings",
                "resolution_percentage", "filepath", "use_file_extension",
            )

        worker = load_blender_script("blender_render_worker.py")
        settings = RenderSettings()
        settings.image_settings = SimpleNamespace()
        rendered = []
        scene = SimpleNamespace(
            render=settings, cycles=SimpleNamespace(),
            frame_set=rendered.append,
        )
        with tempfile.TemporaryDirectory() as directory:
            prefix = str(Path(directory) / "frame_")
            Path(f"{prefix}0013.jpg").write_bytes(b"completed frame")

            def render(write_still):
                self.assertTrue(write_still)
                Path(settings.filepath).write_bytes(b"new frame")

            worker.bpy.context = SimpleNamespace(scene=scene)
            worker.bpy.ops = SimpleNamespace(render=SimpleNamespace(render=render))
            with patch.object(sys, "argv", [
                "blender", "--", "--output", prefix, "--start", "13", "--end", "14",
            ]):
                worker.main()
            self.assertEqual(rendered, [14])
            self.assertEqual(scene.frame_start, 13)
            self.assertEqual(scene.frame_end, 14)
            self.assertEqual(Path(f"{prefix}0013.jpg").read_bytes(), b"completed frame")

    def test_storyboard_selects_available_library_assets(self):
        scene = load_blender_scene()
        self.assertEqual(scene.storyboard_assets({
            "environment": "History", "character_action": "Walking",
        }), ("History", "Walking"))
        self.assertEqual(scene.storyboard_assets({
            "image_prompt": "A shocked explorer orbits a planet",
        }), ("Space", "Surprised"))

    def test_blender_entry_scripts_import_adjacent_modules_without_repo_path(self):
        for script_name in ("blender_scene.py", "blender_render_worker.py"):
            with self.subTest(script=script_name):
                module = load_blender_script(script_name)
                self.assertEqual(module.activate_cycles_cpu.__module__, "blender_engine")

    def test_registered_cycles_is_selected_without_static_rna_enum(self):
        scene = SimpleNamespace(render=SimpleNamespace(), cycles=SimpleNamespace())
        activate_cycles_cpu(scene)
        self.assertEqual(scene.render.engine, "CYCLES")
        self.assertEqual(scene.cycles.device, "CPU")

    def test_unavailable_cycles_is_reported_from_actual_engine_assignment(self):
        class RenderWithoutCycles:
            @property
            def engine(self):
                return "BLENDER_WORKBENCH"

            @engine.setter
            def engine(self, value):
                raise TypeError("enum CYCLES not found")

        with self.assertRaisesRegex(RuntimeError, "does not provide the Cycles"):
            activate_cycles_cpu(SimpleNamespace(render=RenderWithoutCycles()))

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

    def test_cycles_configuration_never_selects_another_engine(self):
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
            cycles=SimpleNamespace(
                device=None,
                samples=None,
                use_adaptive_sampling=None,
                adaptive_threshold=None,
                use_denoising=None,
                max_bounces=None,
                diffuse_bounces=None,
                glossy_bounces=None,
                transmission_bounces=None,
                volume_bounces=None,
                transparent_max_bounces=None,
                denoiser=None,
                denoising_input_passes=None,
            ),
        )
        with (
            patch.dict("os.environ", {"BLENDER_RENDER_ENGINE": "CYCLES"}),
        ):
            result = scene_module.configure_render_engine(scene)

        self.assertEqual(result, "Cycles CPU")
        self.assertEqual(scene.render.engine, "CYCLES")
        self.assertEqual(scene.cycles.device, "CPU")
        self.assertEqual(scene.cycles.samples, 16)
        self.assertTrue(scene.cycles.use_adaptive_sampling)
        self.assertEqual(scene.cycles.adaptive_threshold, 0.05)
        self.assertTrue(scene.cycles.use_denoising)
        self.assertEqual(scene.cycles.denoiser, "OPENIMAGEDENOISE")
        self.assertEqual(scene.cycles.max_bounces, 2)
        self.assertTrue(scene.render.use_persistent_data)

    def test_cycles_is_the_only_supported_render_engine(self):
        self.assertEqual(
            select_render_engine({"CYCLES", "BLENDER_EEVEE_NEXT"}, "CYCLES"),
            "CYCLES",
        )

    def test_eevee_is_rejected_even_when_available(self):
        with self.assertRaisesRegex(ValueError, "only supports the Blender Cycles"):
            select_render_engine({"BLENDER_EEVEE_NEXT", "CYCLES"}, "EEVEE")

    def test_missing_cycles_support_fails_instead_of_falling_back(self):
        with self.assertRaisesRegex(RuntimeError, "does not provide the Cycles"):
            select_render_engine({"BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"}, "CYCLES")

    def test_cycles_settings_are_configured_for_cpu_cartoon_rendering(self):
        cycles = SimpleNamespace(
            device=None,
            samples=None,
            use_adaptive_sampling=None,
            adaptive_threshold=None,
            use_denoising=None,
            max_bounces=None,
            diffuse_bounces=None,
            glossy_bounces=None,
            transmission_bounces=None,
            volume_bounces=None,
            transparent_max_bounces=None,
        )
        scene = SimpleNamespace(
            cycles=cycles,
            render=SimpleNamespace(use_persistent_data=False),
        )

        configure_cycles_cpu(scene)

        self.assertEqual(cycles.device, "CPU")
        self.assertEqual(cycles.samples, 16)
        self.assertTrue(cycles.use_adaptive_sampling)
        self.assertEqual(cycles.adaptive_threshold, 0.05)
        self.assertTrue(cycles.use_denoising)
        self.assertEqual(cycles.max_bounces, 2)
        self.assertEqual(cycles.diffuse_bounces, 1)
        self.assertEqual(cycles.glossy_bounces, 1)
        self.assertEqual(cycles.transmission_bounces, 0)
        self.assertEqual(cycles.volume_bounces, 0)
        self.assertEqual(cycles.transparent_max_bounces, 2)
        self.assertTrue(scene.render.use_persistent_data)


if __name__ == "__main__":
    unittest.main()
