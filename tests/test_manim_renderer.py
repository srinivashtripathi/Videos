import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manim_renderer import render_formula_scene, validate_formula


class ManimRendererTests(unittest.TestCase):
    def test_formula_validation_accepts_math_and_rejects_latex_file_commands(self):
        self.assertEqual(validate_formula(r"\frac{a}{b} = \sqrt{c^2}"), r"\frac{a}{b} = \sqrt{c^2}")

        with self.assertRaisesRegex(ValueError, "not allow-listed"):
            validate_formula(r"\input{/etc/passwd}")

        with self.assertRaisesRegex(ValueError, "unbalanced braces"):
            validate_formula(r"\frac{a}{b")

    def test_formula_scene_renders_through_fixed_manim_template(self):
        rendered_template = []

        def fake_manim(command, **kwargs):
            rendered_template.append(Path(command[-2]).read_text(encoding="utf-8"))
            media_dir = Path(command[command.index("--media_dir") + 1])
            output = media_dir / "videos" / "MathFormulaScene.mp4"
            output.parent.mkdir(parents=True)
            output.write_bytes(b"m" * 6000)
            return SimpleNamespace(returncode=0, stderr="", stdout="")

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "math.mp4"
            with patch("manim_renderer.subprocess.run", side_effect=fake_manim) as run:
                result = render_formula_scene("E = mc^2", str(output_path))

            self.assertEqual(Path(result).read_bytes(), b"m" * 6000)
            self.assertEqual(run.call_args.kwargs["timeout"], 300)
            self.assertIn("--disable_caching", run.call_args.args[0])
            self.assertIn('config.background_color = "#100C2C"', rendered_template[0])
            self.assertIn('set_color_by_gradient("#65F4FF", "#FFF2A6", "#FF68B2")', rendered_template[0])


if __name__ == "__main__":
    unittest.main()
