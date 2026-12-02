"""Python helper for invoking the reusable mascot beat renderer headlessly."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLEND = ROOT / "assets" / "characters" / "mascot_rig.blend"
RENDER_SCRIPT = ROOT / "engines" / "blender_scripts" / "render_mascot_beat.py"


def find_blender(executable: str | None = None) -> str:
    """Resolve Blender from an explicit path, BLENDER_EXECUTABLE, or PATH."""
    candidate = executable or os.environ.get("BLENDER_EXECUTABLE") or "blender"
    resolved = shutil.which(candidate) if not Path(candidate).is_file() else candidate
    if not resolved:
        raise FileNotFoundError("Blender executable not found; set BLENDER_EXECUTABLE or add blender to PATH.")
    return str(Path(resolved).resolve())


def render_mascot_scene(*, directive: dict[str, Any] | None = None,
                        output_path: str | Path = "mascot_beat.mp4",
                        blend_path: str | Path = DEFAULT_BLEND,
                        blender_executable: str | None = None,
                        duration: float = 4.0, emotion: str = "neutral",
                        action: str = "idle_explain", camera: str = "explainer_medium",
                        transparent: bool = False, rms_json: str | Path | None = None,
                        timeout_seconds: int = 900) -> Path:
    """Render one beat and return the output path; no shell interpolation is used."""
    blend = Path(blend_path).resolve()
    script = RENDER_SCRIPT.resolve()
    output = Path(output_path).resolve()
    if not blend.is_file():
        raise FileNotFoundError(f"Mascot .blend file not found: {blend}. Build it with assets/characters/build_mascot.py.")
    if not script.is_file():
        raise FileNotFoundError(f"Mascot render script not found: {script}")
    output.parent.mkdir(parents=True, exist_ok=True)
    directive_file: Path | None = None
    args = [find_blender(blender_executable), "--background", str(blend), "--python", str(script), "--"]
    if directive is not None:
        directive_file = output.with_suffix(".directive.json")
        directive_file.write_text(json.dumps(directive, ensure_ascii=False), encoding="utf-8")
        args += ["--directive", str(directive_file)]
    args += ["--output", str(output), "--duration", str(max(0.1, duration)),
             "--emotion", emotion, "--action", action, "--camera", camera]
    if transparent:
        args.append("--transparent")
    if rms_json:
        args += ["--rms-json", str(Path(rms_json).resolve())]
    try:
        completed = subprocess.run(args, cwd=str(ROOT), text=True, capture_output=True,
                                   timeout=max(1, int(timeout_seconds)), check=False)
        if completed.stdout:
            print(completed.stdout)
        if completed.returncode:
            raise RuntimeError(f"Blender renderer exited {completed.returncode}:\n{completed.stderr[-6000:]}")
        if not output.is_file() or output.stat().st_size < 2048:
            raise RuntimeError(f"Blender returned successfully but output is absent or invalid: {output}")
        return output
    finally:
        if directive_file and directive_file.exists():
            directive_file.unlink()


__all__ = ["find_blender", "render_mascot_scene"]
