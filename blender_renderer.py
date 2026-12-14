import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests


STUDIO_HDRI_URL = (
    "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_03_1k.hdr"
)
STUDIO_HDRI_MD5 = "74e6ef69ea9024c2cc25b3a7de8ec2f7"
_STUDIO_HDRI_LOOKED_UP = False
_STUDIO_HDRI_CACHED_PATH = None


def _studio_hdri_path() -> str | None:
    global _STUDIO_HDRI_LOOKED_UP, _STUDIO_HDRI_CACHED_PATH
    if _STUDIO_HDRI_LOOKED_UP:
        return _STUDIO_HDRI_CACHED_PATH

    cache_path = Path(tempfile.gettempdir()) / "videos-studio-small-03-1k.hdr"
    if cache_path.is_file():
        digest = hashlib.md5(cache_path.read_bytes()).hexdigest()
        if digest == STUDIO_HDRI_MD5:
            _STUDIO_HDRI_CACHED_PATH = str(cache_path)
            _STUDIO_HDRI_LOOKED_UP = True
            return _STUDIO_HDRI_CACHED_PATH
        cache_path.unlink()

    try:
        response = requests.get(STUDIO_HDRI_URL, timeout=(15, 90))
        response.raise_for_status()
        if hashlib.md5(response.content).hexdigest() != STUDIO_HDRI_MD5:
            raise ValueError("Poly Haven studio HDRI checksum did not match.")
    except (requests.RequestException, ValueError) as error:
        print(f"[Blender] Studio HDRI unavailable; using local area lighting only: {error}")
        _STUDIO_HDRI_LOOKED_UP = True
        return None

    temporary_path = cache_path.with_suffix(".part")
    try:
        temporary_path.write_bytes(response.content)
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    _STUDIO_HDRI_CACHED_PATH = str(cache_path)
    _STUDIO_HDRI_LOOKED_UP = True
    return _STUDIO_HDRI_CACHED_PATH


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
    scene_duration = max(3, min(8, int(duration)))
    render_frame_count = scene_duration * 12
    output_frame_count = scene_duration * 24
    scene_data = scene if isinstance(scene, dict) else {"image_prompt": str(scene)}
    scene_data = {
        "image_prompt": str(scene_data.get("image_prompt", "")),
        "motion_prompt": str(scene_data.get("motion_prompt", "")),
        "scene_index": int(scene_data.get("scene_index", 1)),
    }
    hdri_path = _studio_hdri_path()
    if hdri_path:
        scene_data["hdri_path"] = hdri_path
    render_environment = os.environ.copy()
    render_environment.setdefault("BLENDER_RENDER_ENGINE", "EEVEE")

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
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                    env=render_environment,
                )
            except subprocess.TimeoutExpired as error:
                detail = (error.stderr or error.stdout or "No Blender output")[-2000:]
                raise RuntimeError(
                    f"Blender Eevee exceeded the 600-second scene render limit "
                    f"for scene {scene_data['scene_index']}; reduced render settings "
                    f"and the 12-fps stop-motion frame rate are active. Output: {detail}"
                ) from error
            if result.returncode:
                eevee_detail = (result.stderr or result.stdout or "No Blender output")[-3000:]
                if render_environment["BLENDER_RENDER_ENGINE"].strip().upper() != "CYCLES":
                    print(
                        "[Blender] Eevee render failed; retrying the scene with the Cycles CPU renderer."
                    )
                    render_environment["BLENDER_RENDER_ENGINE"] = "CYCLES"
                    for partial_frame in Path(frame_dir).glob("frame_*.png"):
                        partial_frame.unlink()
                    try:
                        result = subprocess.run(
                            command,
                            capture_output=True,
                            text=True,
                            timeout=900,
                            check=False,
                            env=render_environment,
                        )
                    except subprocess.TimeoutExpired as error:
                        raise RuntimeError(
                            f"Blender Cycles CPU exceeded the 900-second scene render "
                            f"limit for scene {scene_data['scene_index']}."
                        ) from error
                    if result.returncode:
                        cycles_detail = (
                            result.stderr or result.stdout or "No Blender output"
                        )[-3000:]
                        raise RuntimeError(
                            "Blender scene render failed with both Eevee and Cycles CPU. "
                            f"Eevee: {eevee_detail} Cycles: {cycles_detail}"
                        )
                else:
                    raise RuntimeError(f"Blender scene render failed: {eevee_detail}")

            first_frame = Path(frame_dir) / "frame_0001.png"
            rendered_frames = list(Path(frame_dir).glob("frame_*.png"))
            if not first_frame.is_file() or len(rendered_frames) < render_frame_count:
                raise RuntimeError(
                    f"Blender rendered {len(rendered_frames)} frames; "
                    f"expected {render_frame_count}."
                )

            encode_result = subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-framerate",
                    "12",
                    "-i",
                    str(Path(frame_dir) / "frame_%04d.png"),
                    "-vf",
                    "fps=24,scale=720:1280:flags=lanczos",
                    "-frames:v",
                    str(output_frame_count),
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
