import argparse
import sys

import bpy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--resolution", type=int, default=100)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    scene = bpy.context.scene
    available = {
        item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items
    }
    if "BLENDER_WORKBENCH" not in available:
        raise RuntimeError("This Blender build does not provide the Workbench engine.")
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    scene.render.resolution_percentage = max(40, min(100, args.resolution))
    scene.render.frame_start = args.start
    scene.render.frame_end = args.end
    scene.render.filepath = args.output
    scene.render.use_file_extension = True
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
