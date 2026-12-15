import argparse
import os
import sys

import bpy

from blender_engine import select_render_engine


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
    requested = os.environ.get("BLENDER_RENDER_ENGINE", "WORKBENCH").strip().upper()
    selected = select_render_engine(available, requested)
    if requested == "WORKBENCH" and selected != "BLENDER_WORKBENCH":
        print(f"[Blender] Workbench is unavailable; using {selected} for rendering.")
    scene.render.engine = selected
    if selected == "CYCLES":
        scene.cycles.device = "CPU"
        scene.cycles.samples = 16
        scene.cycles.use_denoising = True
    elif selected == "BLENDER_WORKBENCH":
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "MATERIAL"
        scene.display.shading.show_shadows = True
        scene.display.shading.show_cavity = True
        scene.display.shading.show_specular_highlight = True
        scene.display.shading.show_outline = True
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
