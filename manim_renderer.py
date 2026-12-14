import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


ALLOWED_LATEX_MACROS = {
    "alpha", "approx", "beta", "cdot", "cos", "Delta", "frac", "gamma", "ge", "infty",
    "int", "lambda", "le", "left", "ln", "log", "mu", "neq", "omega", "pi", "pm",
    "right", "sin", "sqrt", "sum", "sigma", "tan", "theta", "times",
}
ALLOWED_FORMULA_CHARS = re.compile(r"^[A-Za-z0-9\s+\-*/=().,^_{}|<>\\]+$")
LATEX_MACRO = re.compile(r"\\([A-Za-z]+)")


def validate_formula(formula: str) -> str:
    if not isinstance(formula, str):
        raise ValueError("A Manim formula must be a string.")
    formula = formula.strip()
    if not formula or len(formula) > 160 or not ALLOWED_FORMULA_CHARS.fullmatch(formula):
        raise ValueError("Manim formula is empty, too long, or contains unsupported characters.")

    macros = LATEX_MACRO.findall(formula)
    if any(macro not in ALLOWED_LATEX_MACROS for macro in macros):
        raise ValueError("Manim formula contains a LaTeX command that is not allow-listed.")
    if formula.count("{") != formula.count("}"):
        raise ValueError("Manim formula contains unbalanced braces.")
    return formula


def render_formula_scene(formula: str, output_path: str) -> str:
    formula = validate_formula(formula)
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="manim-math-") as directory:
        work_dir = Path(directory)
        media_dir = work_dir / "media"
        script_path = work_dir / "math_scene.py"
        script_path.write_text(
            f"""from manim import *


class MathFormulaScene(Scene):
    def construct(self):
        config.background_color = "#100C2C"
        heading = Text("THE SECRET FORMULA", font_size=36, color="#FF68B2", weight=BOLD)
        heading.to_edge(UP, buff=1.5)
        equation = MathTex({formula!r}, font_size=72)
        equation.set_color_by_gradient("#65F4FF", "#FFF2A6", "#FF68B2")
        equation.scale_to_fit_width(config.frame_width - 1)
        equation.move_to(ORIGIN)
        self.play(FadeIn(heading, shift=DOWN * 0.2), run_time=0.8)
        self.play(Write(equation), run_time=2.5)
        self.play(Circumscribe(equation, color="#65F4FF"), run_time=1.2)
        self.wait(1.5)
""",
            encoding="utf-8",
        )
        command = [
            sys.executable,
            "-m",
            "manim",
            "-qm",
            "--disable_caching",
            "--resolution",
            "720,1280",
            "--format",
            "mp4",
            "--media_dir",
            str(media_dir),
            str(script_path),
            "MathFormulaScene",
        ]
        result = subprocess.run(
            command,
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "No renderer output")[-3000:]
            raise RuntimeError(f"Manim formula render failed: {detail}")

        rendered_files = list(media_dir.rglob("MathFormulaScene.mp4"))
        if not rendered_files or rendered_files[0].stat().st_size < 5000:
            raise RuntimeError("Manim completed without a usable formula video.")
        temp_output = output.with_name(f"{output.stem}.part{output.suffix}")
        try:
            temp_output.write_bytes(rendered_files[0].read_bytes())
            os.replace(temp_output, output)
        finally:
            if temp_output.exists():
                temp_output.unlink()

    print(f"[Manim/LaTeX] Rendered formula animation: {output}")
    return str(output)
