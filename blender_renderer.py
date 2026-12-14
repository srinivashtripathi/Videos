import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def render_blender_scene(
    scene: dict | str,
    output_path: str,
    duration: int = 5,
) -> str:
    blender = os.getenv("BLENDER_EXECUTABLE") or shutil.which("blender")
    if not blender:
        raise RuntimeError("Blender is required; install it or set BLENDER_EXECUTABLE.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to encode the Blender-rendered frames.")

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).with_name("blender_scene.py")
    input_path = output.with_name(f"{output.stem}.scene.json")
    temp_output = output.with_name(f"{output.stem}.part{output.suffix}")
    frame_count = max(72, max(3, min(8, int(duration))) * 24)
    scene_data = scene if isinstance(scene, dict) else {"image_prompt": str(scene)}
    scene_data = {
        "image_prompt": str(scene_data.get("image_prompt", "")),
        "motion_prompt": str(scene_data.get("motion_prompt", "")),
        "scene_index": int(scene_data.get("scene_index", 1)),
    }

    try:
        input_path.write_text(json.dumps(scene_data), encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix=f"{output.stem}-frames-", dir=output.parent) as frame_dir:
            frame_prefix = str(Path(frame_dir) / "frame_")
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
                frame_prefix,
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

            first_frame = Path(frame_dir) / "frame_0001.png"
            rendered_frames = list(Path(frame_dir).glob("frame_*.png"))
            if not first_frame.is_file() or len(rendered_frames) < frame_count:
                raise RuntimeError(
                    f"Blender rendered {len(rendered_frames)} frames; expected {frame_count}."
                )

            encode_result = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-framerate",
                    "24",
                    "-i",
                    str(Path(frame_dir) / "frame_%04d.png"),
                    "-frames:v",
                    str(frame_count),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-preset",
                    "medium",
                    "-crf",
                    "18",
                    str(temp_output),
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if encode_result.returncode:
                detail = (encode_result.stderr or encode_result.stdout or "No FFmpeg output")[-4000:]
                raise RuntimeError(f"FFmpeg video encoding failed: {detail}")
            if not temp_output.is_file() or temp_output.stat().st_size < 25000:
                raise RuntimeError("FFmpeg completed without producing a usable video.")
            os.replace(temp_output, output)
    finally:
        for temporary_path in (input_path, temp_output):
            if temporary_path.exists():
                temporary_path.unlink()

    return str(output)
