import json
import os
import shutil
import subprocess
from pathlib import Path


def render_blender_scene(
    scene: dict | str,
    output_path: str,
    duration: int = 5,
) -> str:
    blender = os.getenv("BLENDER_EXECUTABLE") or shutil.which("blender")
    if not blender:
        raise RuntimeError("Blender is required; install it or set BLENDER_EXECUTABLE.")

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("blender_scene.py")
    input_path = output.with_name(f"{output.stem}.scene.json")
    temp_output = output.with_name(f"{output.stem}.part{output.suffix}")
    scene_data = scene if isinstance(scene, dict) else {"image_prompt": str(scene)}
    scene_data = {
        "image_prompt": str(scene_data.get("image_prompt", "")),
        "motion_prompt": str(scene_data.get("motion_prompt", "")),
    }

    try:
        input_path.write_text(json.dumps(scene_data), encoding="utf-8")
        command = [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            "--input-json",
            str(input_path),
            "--output",
            str(temp_output),
            "--duration",
            str(max(3, min(8, int(duration)))),
        ]
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "No Blender output")[-4000:]
            raise RuntimeError(f"Blender scene render failed: {detail}")
        if not temp_output.is_file() or temp_output.stat().st_size < 25000:
            raise RuntimeError("Blender completed without producing a usable video.")
        os.replace(temp_output, output)
    finally:
        for temporary_path in (input_path, temp_output):
            if temporary_path.exists():
                temporary_path.unlink()

    return str(output)
