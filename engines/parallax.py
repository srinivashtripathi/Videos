"""Depth-weighted camera movement without a neural runtime on animation workers."""

import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageOps


MOTIONS = ("zoom_in", "pan_right", "zoom_out", "pan_left")


class DepthCamera:
    def __init__(self, image, depth, size, motion):
        if motion not in MOTIONS:
            raise ValueError(f"Unknown motion: {motion}")
        if depth.size != image.size or depth.mode != "L" or depth.getextrema()[0] == depth.getextrema()[1]:
            raise ValueError("Expected a matching, non-flat grayscale depth map.")
        self.motion = motion
        self.size = size
        self.rgb = np.asarray(ImageOps.fit(image.convert("RGB"), size, Image.Resampling.LANCZOS))
        near = np.asarray(ImageOps.fit(depth, size, Image.Resampling.BILINEAR), dtype=np.float32) / 255
        # A soft transition avoids tearing at depth boundaries. Brighter pixels are closer.
        self.speed = 0.25 + 0.75 * cv2.GaussianBlur(near, (0, 0), sigmaX=size[0] / 100)
        self.x = np.arange(size[0], dtype=np.float32)[None, :] - (size[0] - 1) / 2
        self.y = np.arange(size[1], dtype=np.float32)[:, None] - (size[1] - 1) / 2

    def frame(self, progress):
        t = (1 - math.cos(math.pi * progress)) / 2
        width, height = self.size
        if self.motion.startswith("pan"):
            direction = 1 if self.motion == "pan_right" else -1
            # Reserve a border on both sides for the full near-plane displacement.
            x = self.x * 0.89 + direction * (2 * t - 1) * width * 0.05 * self.speed
            y = np.broadcast_to(self.y * 0.89, x.shape)
        else:
            travel = t if self.motion == "zoom_in" else 1 - t
            scale = 1 - travel * 0.12 * self.speed
            x, y = self.x * scale, self.y * scale
        pixels = cv2.remap(
            self.rgb, x + (width - 1) / 2, y + (height - 1) / 2, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return Image.fromarray(pixels)


def animate_image_to_clip(img_path, out_mp4, duration=5.0, motion="zoom_in", *, depth_path=None):
    """Render a standalone portrait clip, reusing a depth map when available."""
    import imageio_ffmpeg

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Clip duration must be positive and finite.")
    target = Path(out_mp4)
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(img_path) as image:
        if depth_path is None:
            from engines.local_cpu_gen import estimate_depth
            depth = estimate_depth(image.convert("RGB"))
        else:
            with Image.open(depth_path) as saved:
                depth = saved.copy()
        camera = DepthCamera(image, depth, (1080, 1920), motion)
    frames = max(1, round(duration * 30))
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "1080x1920", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for index in range(frames):
            process.stdin.write(camera.frame(index / max(1, frames - 1)).tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"FFmpeg could not render {target}.")
    return target
