import argparse
import hashlib
import os
import subprocess
from pathlib import Path

import requests

from blender_renderer import _blender_executable


SOURCE_URL = (
    "https://github.com/gdquest-demos/godot-3d-mannequin/releases/"
    "download/v0.4.0/mannequiny-0.4.0.blend"
)
SOURCE_SHA256 = "1a1ed14c176e5e60e69f52f517c88627554e517b4548aab504d92a67c6e9ce0c"
LIBRARY_PATH = Path(__file__).parent / "assets" / "cache" / "cartoon_library.blend"
ASSET_CREDIT = (
    "Character: Mannequiny by GDQuest and contributors (https://www.gdquest.com/), "
    "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). "
    "Adapted materials, mouth shape keys, gesture clips and staging."
)


def main():
    parser = argparse.ArgumentParser(description="Prepare the pinned reusable Blender library.")
    parser.add_argument("--output", type=Path, default=LIBRARY_PATH)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild an outdated local asset library.")
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.parent / "mannequiny-0.4.0.blend"
    if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        response = requests.get(SOURCE_URL, timeout=(20, 120))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SOURCE_SHA256:
            raise RuntimeError("Character source checksum mismatch; refusing to load it.")
        source.write_bytes(response.content)
    command = [
        _blender_executable(), "--background", "--factory-startup",
        "--python-exit-code", "1", "--python",
        str(Path(__file__).with_name("build_asset_library.py")),
        "--", "--source", str(source), "--output", str(output),
    ]
    if output.is_file() and not args.rebuild:
        command.append("--verify-only")
    environment = os.environ.copy()
    environment["BLENDER_RENDER_ENGINE"] = "CYCLES"
    subprocess.run(command, check=True, timeout=240, env=environment)


if __name__ == "__main__":
    main()
