import argparse
import os
import sys
import time
from pathlib import Path

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from blender_engine import activate_cycles_cpu


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--resolution", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    scene = bpy.context.scene
    requested = os.environ.get("BLENDER_RENDER_ENGINE", "CYCLES").strip().upper()
    activate_cycles_cpu(scene, requested)
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    scene.render.resolution_percentage = max(40, min(100, args.resolution))
    scene.frame_start = args.start
    scene.frame_end = args.end
    scene.render.filepath = args.output
    scene.render.use_file_extension = True
    if not 1 <= args.start <= args.end:
        raise ValueError("Invalid render frame range.")
    for frame in range(args.start, args.end + 1):
        output = Path(f"{args.output}{frame:04d}.jpg")
        if output.is_file() and output.stat().st_size > 0:
            print(f"[Blender] Keeping completed frame {frame}.")
            continue
        scene.frame_set(frame)
        temporary = output.with_name(f"{output.stem}.part.jpg")
        scene.render.filepath = str(temporary)
        started = time.monotonic()
        try:
            bpy.ops.render.render(write_still=True)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"Blender did not write frame {frame}.")
            os.replace(temporary, output)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(f"[Frame] {frame}: {time.monotonic() - started:.2f}s", flush=True)


if __name__ == "__main__":
    main()
