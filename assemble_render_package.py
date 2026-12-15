import argparse
import json
from pathlib import Path

from blender_renderer import encode_scene_frames
from engine import Assembler


def main():
    parser = argparse.ArgumentParser(description="Assemble rendered scene jobs into a Short.")
    parser.add_argument("--package-dir", type=Path, default=Path("render_package"))
    parser.add_argument("--frames-dir", type=Path, default=Path("frames"))
    parser.add_argument("--output", type=Path, default=Path("final_hindi_short.mp4"))
    args = parser.parse_args()

    package_dir = args.package_dir.resolve()
    frames_dir = args.frames_dir.resolve()
    manifest = json.loads(
        (package_dir / "render_package.json").read_text(encoding="utf-8")
    )
    fps = int(manifest["fps"])
    scene_duration = int(manifest["scene_duration"])
    expected_frames = fps * scene_duration
    assets = []

    for scene in manifest["scenes"]:
        scene_index = int(scene["scene_index"])
        clip_path = package_dir / f"scene_{scene_index}.mp4"
        if not clip_path.is_file():
            prefix = frames_dir / f"scene_{scene_index}_frame_"
            frame_paths = [
                Path(f"{prefix}{frame:04d}.jpg")
                for frame in range(1, expected_frames + 1)
            ]
            missing = [path.name for path in frame_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Scene {scene_index} is missing {len(missing)} of "
                    f"{expected_frames} frames; first missing: {missing[0]}"
                )
            encode_scene_frames(
                str(prefix),
                str(clip_path),
                scene_duration,
                fps=fps,
            )
        assets.append(("video", str(clip_path)))

    if not assets:
        raise RuntimeError("Render package contains no scenes to assemble.")
    Assembler.render(
        str(package_dir / manifest["audio_file"]),
        assets,
        output_path=str(args.output.resolve()),
        subtitle_path=str(package_dir / manifest["subtitle_file"]),
    )


if __name__ == "__main__":
    main()
