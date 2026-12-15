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
RENDER_FPS = 12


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


def _blender_executable() -> str:
    blender = os.getenv("BLENDER_EXECUTABLE") or shutil.which("blender")
    if not blender:
        raise RuntimeError("Blender is required; install it or set BLENDER_EXECUTABLE.")
    return blender


def _scene_data(scene: dict | str) -> dict:
    source = scene if isinstance(scene, dict) else {"image_prompt": str(scene)}
    return {
        "image_prompt": str(source.get("image_prompt", "")),
        "motion_prompt": str(source.get("motion_prompt", "")),
        "scene_index": int(source.get("scene_index", 1)),
    }


def _blender_environment() -> dict:
    environment = os.environ.copy()
    environment.setdefault("BLENDER_RENDER_ENGINE", "WORKBENCH")
    return environment


def _process_detail(error, limit: int = 3000) -> str:
    detail = getattr(error, "stderr", None) or getattr(error, "stdout", None)
    if isinstance(detail, bytes):
        detail = detail.decode("utf-8", errors="replace")
    return (detail or "No Blender output")[-limit:]


def prepare_blender_scene(
    scene: dict | str,
    output_path: str,
    duration: int = 5,
) -> str:
    blender = _blender_executable()
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    input_path = output.with_name(f"{output.stem}.scene.json")
    temporary_output = output.with_name(f"{output.stem}.part.blend")
    script = Path(__file__).with_name("blender_scene.py")
    scene_duration = max(3, min(8, int(duration)))
    scene_data = _scene_data(scene)
    hdri_path = _studio_hdri_path()
    if hdri_path:
        scene_data["hdri_path"] = hdri_path

    try:
        input_path.write_text(json.dumps(scene_data), encoding="utf-8")
        command = [
            blender,
            "--background",
            "--factory-startup",
            "--threads",
            "1",
            "--python-exit-code",
            "1",
            "--python",
            str(script),
            "--",
            "--input-json",
            str(input_path),
            "--output",
            str(temporary_output),
            "--duration",
            str(scene_duration),
            "--build-only",
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
                env=_blender_environment(),
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"Blender scene preparation exceeded 180 seconds for scene "
                f"{scene_data['scene_index']}: {_process_detail(error)}"
            ) from error
        if result.returncode:
            detail = (result.stderr or result.stdout or "No Blender output")[-3000:]
            raise RuntimeError(
                f"Blender scene preparation failed for scene "
                f"{scene_data['scene_index']}: {detail}"
            )
        if not temporary_output.is_file() or temporary_output.stat().st_size < 1000:
            raise RuntimeError(
                f"Blender did not produce a usable scene file for scene "
                f"{scene_data['scene_index']}."
            )
        os.replace(temporary_output, output)
    finally:
        for path in (input_path, temporary_output):
            if path.exists():
                path.unlink()
    return str(output)


def render_prepared_scene(
    blend_path: str,
    output_prefix: str,
    frame_count: int,
    timeout: int | None = None,
) -> list[str]:
    blender = _blender_executable()
    blend = Path(blend_path).resolve()
    if not blend.is_file():
        raise FileNotFoundError(f"Prepared Blender scene is missing: {blend}")
    if frame_count < 1:
        raise ValueError("frame_count must be positive.")
    prefix = Path(output_prefix).resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("blender_render_worker.py")
    render_timeout = timeout or int(os.getenv("BLENDER_RENDER_TIMEOUT_SECONDS", "600"))
    environment = _blender_environment()
    xvfb_run = shutil.which("xvfb-run")
    last_error = None

    for resolution in (100, 65):
        expected = [Path(f"{prefix}{frame:04d}.jpg") for frame in range(1, frame_count + 1)]
        for frame_path in expected:
            if frame_path.exists():
                frame_path.unlink()
        command = [
            blender,
            "--background",
            str(blend),
            "--threads",
            "1",
            "--python-exit-code",
            "1",
            "--python",
            str(worker),
            "--",
            "--output",
            str(prefix),
            "--start",
            "1",
            "--end",
            str(frame_count),
            "--resolution",
            str(resolution),
        ]
        if xvfb_run:
            command = [xvfb_run, "-a", *command]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=render_timeout,
                check=False,
                env=environment,
            )
        except subprocess.TimeoutExpired as error:
            last_error = (
                f"Workbench render exceeded {render_timeout} seconds at {resolution}% "
                f"resolution: {_process_detail(error)}"
            )
        else:
            if result.returncode == 0:
                missing = [path.name for path in expected if not path.is_file()]
                if not missing:
                    return [str(path) for path in expected]
                last_error = (
                    "Blender completed without expected frames: "
                    + ", ".join(missing[:5])
                )
            else:
                last_error = (
                    result.stderr or result.stdout or "No Blender output"
                )[-3000:]
        if resolution != 65:
            print(
                f"[Blender] Scene render failed at {resolution}% resolution; "
                "retrying with reduced resolution."
            )
    raise RuntimeError(f"Blender Workbench scene render failed: {last_error}")


def encode_scene_frames(
    output_prefix: str,
    output_path: str,
    duration: int,
    fps: int = RENDER_FPS,
) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to encode the Blender-rendered frames.")
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(f"{output.stem}.part{output.suffix}")
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                str(fps),
                "-start_number",
                "1",
                "-i",
                f"{output_prefix}%04d.jpg",
                "-vf",
                "fps=24,scale=720:1280:flags=lanczos",
                "-frames:v",
                str(duration * 24),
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
                str(temporary_output),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if result.returncode:
            detail = (result.stderr or result.stdout or "No FFmpeg output")[-4000:]
            raise RuntimeError(f"FFmpeg video encoding failed: {detail}")
        if not temporary_output.is_file() or temporary_output.stat().st_size < 25000:
            raise RuntimeError("FFmpeg completed without producing a usable video.")
        os.replace(temporary_output, output)
    finally:
        if temporary_output.exists():
            temporary_output.unlink()
    return str(output)


def render_blender_scene(
    scene: dict | str,
    output_path: str,
    duration: int = 5,
) -> str:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required to encode the Blender-rendered frames.")
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    scene_duration = max(3, min(8, int(duration)))
    frame_count = scene_duration * RENDER_FPS
    scene_data = _scene_data(scene)
    with tempfile.TemporaryDirectory(
        prefix=f"{output.stem}-render-",
        dir=output.parent,
    ) as directory:
        temporary_dir = Path(directory)
        blend_path = temporary_dir / "scene.blend"
        frame_prefix = str(temporary_dir / "frame_")
        prepare_blender_scene(scene_data, str(blend_path), duration=scene_duration)
        render_prepared_scene(str(blend_path), frame_prefix, frame_count)
        return encode_scene_frames(frame_prefix, str(output), scene_duration)
