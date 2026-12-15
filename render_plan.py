import argparse
import json
from pathlib import Path


def build_render_chunks(manifest, frames_per_chunk=12):
    if not 1 <= frames_per_chunk <= 60:
        raise ValueError("frames_per_chunk must be between 1 and 60.")
    frame_count = int(manifest["scene_duration"] * manifest["fps"])
    if frame_count < 1:
        raise ValueError("Scenes must contain at least one frame.")
    chunks = [
        {
            "scene_index": int(scene["scene_index"]),
            "start_frame": start,
            "end_frame": min(start + frames_per_chunk - 1, frame_count),
        }
        for scene in manifest["scenes"]
        if not scene.get("math_formula")
        for start in range(1, frame_count + 1, frames_per_chunk)
    ]
    if len(chunks) > 256:
        raise ValueError("Render plan exceeds GitHub's 256-job matrix limit.")
    if not chunks:
        # A formula-only package already contains its Manim clips.
        chunks = [{"scene_index": 0, "start_frame": 1, "end_frame": 1}]
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Export bounded Blender frame ranges.")
    parser.add_argument("--package-dir", type=Path, default=Path("render_package"))
    parser.add_argument("--frames-per-chunk", type=int, default=12)
    args = parser.parse_args()
    manifest = json.loads(
        (args.package_dir / "render_package.json").read_text(encoding="utf-8")
    )
    chunks = build_render_chunks(manifest, args.frames_per_chunk)
    print("render_matrix=" + json.dumps({"include": chunks}, separators=(",", ":")))


if __name__ == "__main__":
    main()
