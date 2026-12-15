import argparse
import json
from pathlib import Path

from blender_renderer import render_prepared_scene


def main():
    parser = argparse.ArgumentParser(description="Render one prepared Blender scene.")
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--scene-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("frames"))
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument("--end-frame", type=int)
    args = parser.parse_args()

    manifest_path = args.package_dir / "render_package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.scene_index == 0 and all(
        scene.get("math_formula") for scene in manifest["scenes"]
    ):
        print("[Render farm] Formula-only package; no Blender frames needed.")
        return
    scene = next(
        (
            item
            for item in manifest["scenes"]
            if item["scene_index"] == args.scene_index
        ),
        None,
    )
    if scene is None:
        raise ValueError(f"Scene {args.scene_index} is missing from the render package.")
    blend_path = args.package_dir / f"scene_{args.scene_index}.blend"
    if not blend_path.is_file():
        if scene.get("math_formula"):
            print(f"[Render farm] Scene {args.scene_index} uses its prepared Manim clip.")
            return
        raise FileNotFoundError(f"Prepared Blender scene is missing: {blend_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / f"scene_{args.scene_index}_frame_"
    render_prepared_scene(
        str(blend_path),
        str(prefix),
        frame_count=int(manifest["scene_duration"] * manifest["fps"]),
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )


if __name__ == "__main__":
    main()
