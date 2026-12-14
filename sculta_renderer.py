import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path


FPS = 12
RENDER_SIZE = (480, 854)
OUTPUT_SIZE = (720, 1280)
ENGINE_TIMEOUT_SECONDS = 600

SCULTA_FUNCTIONS = {
    "add",
    "align",
    "align_z0",
    "arc_tube",
    "array",
    "bevel",
    "box",
    "ceil",
    "clamp",
    "color",
    "cone",
    "cos",
    "cut",
    "cyl",
    "extrude",
    "extrude2d",
    "gear",
    "icosphere",
    "inset",
    "intersect",
    "loft",
    "mat",
    "max",
    "min",
    "mirror",
    "move",
    "on",
    "pipe",
    "pow",
    "rad",
    "radial",
    "round",
    "revolve",
    "rot",
    "scale",
    "shell",
    "sin",
    "sphere",
    "sqrt",
    "subsurf",
    "sum",
    "sweep",
    "tan",
    "text3d",
    "torus",
    "tube",
}
BONEDRY_FUNCTIONS = {"actuate", "animate", "joint", "lint", "rig_from_parts"}
FORBIDDEN_SOURCE_TOKENS = re.compile(
    r"\b(load|import|export|read|write|open|exec|eval|include|system|http|https)\b",
    re.IGNORECASE,
)
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SceneSourceValidationError(ValueError):
    """Claude returned scene DSL that is unsafe or cannot form a rigid assembly."""


def _function_calls(source: str) -> set[str]:
    return set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", source))


def validate_scene_sources(scene: dict, duration: int = 5, fps: int = FPS) -> None:
    if not isinstance(scene, dict):
        raise SceneSourceValidationError("scene must be a JSON object")

    geometry = scene.get("sculta_geometry")
    motion = scene.get("bonedry_motion")
    if not isinstance(geometry, str) or not geometry.strip():
        raise SceneSourceValidationError("missing Sculta-Pipe source in sculta_geometry")
    if not isinstance(motion, str) or not motion.strip():
        raise SceneSourceValidationError("missing BoneDry-Pipe source in bonedry_motion")
    if len(geometry) > 16000 or len(motion) > 10000:
        raise SceneSourceValidationError("scene source exceeds the size limit")
    if FORBIDDEN_SOURCE_TOKENS.search(geometry) or FORBIDDEN_SOURCE_TOKENS.search(motion):
        raise SceneSourceValidationError("file, import, or process operations are not allowed")

    assignments = re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", geometry, re.MULTILINE)
    if len(assignments) < 2 or len(assignments) > 32:
        raise SceneSourceValidationError("geometry must define 2 to 32 named parts")
    if len(assignments) != len(set(assignments)):
        raise SceneSourceValidationError("geometry part names must be unique")
    if "stage" not in assignments:
        raise SceneSourceValidationError("geometry must define a part named stage")
    if any(not IDENTIFIER.fullmatch(name) for name in assignments):
        raise SceneSourceValidationError("geometry contains an invalid part name")

    unknown_geometry = _function_calls(geometry) - SCULTA_FUNCTIONS
    if unknown_geometry:
        raise SceneSourceValidationError(
            "unsupported Sculta-Pipe operations: " + ", ".join(sorted(unknown_geometry))
        )

    unknown_motion = _function_calls(motion) - BONEDRY_FUNCTIONS
    if unknown_motion:
        raise SceneSourceValidationError(
            "unsupported BoneDry-Pipe operations: " + ", ".join(sorted(unknown_motion))
        )
    root_match = re.search(r"\brig_from_parts\s*\([^)]*\broot\s*=\s*\"([^\"]+)\"", motion)
    if not root_match or root_match.group(1) != "stage":
        raise SceneSourceValidationError('motion must rig the assembly with root="stage"')
    if not re.search(r"^\s*rig\s*=.*\brig_from_parts\s*\(", motion, re.MULTILINE):
        raise SceneSourceValidationError("motion must assign rig_from_parts to rig")
    if not re.search(r"^\s*clip\s*=.*\banimate\s*\(", motion, re.MULTILINE):
        raise SceneSourceValidationError("motion must assign an animate operation to clip")

    joint_names = set()
    parents_by_child = {}
    hinge_names = set()
    actuated = set()
    for line in motion.splitlines():
        if re.search(r"\bjoint\s*\(", line):
            name_match = re.search(r'\bjoint\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"', line)
            parent_match = re.search(r'\bparent\s*=\s*"([A-Za-z_][A-Za-z0-9_]*)"', line)
            child_match = re.search(r'\bchild\s*=\s*"([A-Za-z_][A-Za-z0-9_]*)"', line)
            type_match = re.search(r'\btype\s*=\s*"(fixed|hinge)"', line)
            if not all((name_match, parent_match, child_match, type_match)):
                raise SceneSourceValidationError(
                    "each joint must name its parent, child, and fixed or hinge type on one line"
                )
            name, parent, child = (
                name_match.group(1),
                parent_match.group(1),
                child_match.group(1),
            )
            if name in joint_names:
                raise SceneSourceValidationError("joint names must be unique")
            if parent not in assignments or child not in assignments or child == "stage":
                raise SceneSourceValidationError("joints must connect named parts to the stage")
            if child in parents_by_child:
                raise SceneSourceValidationError("each part must have exactly one parent joint")
            joint_names.add(name)
            parents_by_child[child] = parent
            if type_match.group(1) == "hinge":
                hinge_names.add(name)
        if re.search(r"\bactuate\s*\(", line):
            name_match = re.search(r'\bactuate\s*\(\s*"([A-Za-z_][A-Za-z0-9_]*)"', line)
            if not name_match:
                raise SceneSourceValidationError("actuate must name a joint")
            actuated.add(name_match.group(1))

    unconnected = set(assignments) - {"stage"} - set(parents_by_child)
    if unconnected:
        raise SceneSourceValidationError(
            "every geometry part must be connected by a joint: "
            + ", ".join(sorted(unconnected))
        )
    if not joint_names or not hinge_names or not actuated.intersection(hinge_names):
        raise SceneSourceValidationError("motion must actuate at least one hinge joint")
    if not actuated.issubset(joint_names):
        raise SceneSourceValidationError("actuate references an unknown joint")

    for child in parents_by_child:
        visited = set()
        current = child
        while current != "stage":
            if current in visited or current not in parents_by_child:
                raise SceneSourceValidationError("joint hierarchy must connect every part to stage")
            visited.add(current)
            current = parents_by_child[current]

    if not re.search(
        rf"\banimate\s*\([^)]*\bduration\s*=\s*{duration}\b[^)]*\bfps\s*=\s*{fps}\b",
        motion,
    ):
        raise SceneSourceValidationError(
            f"animation must use duration={duration} and fps={fps}"
        )


class McpProcessClient:
    def __init__(self, command: list[str], cwd: Path, timeout: int = ENGINE_TIMEOUT_SECONDS):
        self.command = command
        self.timeout = timeout
        self._responses = queue.Queue()
        self._stderr_lines = []
        self._stderr_lock = threading.Lock()
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as error:
            raise RuntimeError(f"Could not start {Path(command[0]).name}: {error}") from error
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self.sequence = 0
        try:
            self.request(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "videos-sculta-renderer", "version": "1"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except Exception:
            self.close()
            raise

    def _read_stdout(self):
        for line in self.process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in message:
                self._responses.put(message)
        self._responses.put(None)

    def _read_stderr(self):
        for line in self.process.stderr:
            with self._stderr_lock:
                self._stderr_lines.append(line.rstrip())
                del self._stderr_lines[:-80]

    def _send(self, message):
        if self.process.poll() is not None:
            raise RuntimeError(
                f"{Path(self.command[0]).name} exited with code {self.process.returncode}: "
                f"{self._stderr()}"
            )
        try:
            self.process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise RuntimeError(
                f"Could not communicate with {Path(self.command[0]).name}: {self._stderr()}"
            ) from error

    def request(self, method, params):
        self.sequence += 1
        request_id = self.sequence
        self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{Path(self.command[0]).name} timed out after {self.timeout}s: "
                    f"{self._stderr()}"
                )
            try:
                response = self._responses.get(timeout=min(1, remaining))
            except queue.Empty:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"{Path(self.command[0]).name} exited with code "
                        f"{self.process.returncode}: {self._stderr()}"
                    )
                continue
            if response is None:
                raise RuntimeError(
                    f"{Path(self.command[0]).name} closed its MCP connection: {self._stderr()}"
                )
            if response.get("id") != request_id:
                continue
            if "error" in response:
                raise RuntimeError(
                    f"{Path(self.command[0]).name} MCP error: {response['error']}"
                )
            return response["result"]

    def call(self, name, **arguments):
        result = self.request(
            "tools/call", {"name": name, "arguments": arguments}
        )
        content = result.get("content", [])
        body = "\n".join(
            item.get("text", "") for item in content if item.get("type") == "text"
        )
        if result.get("isError"):
            raise RuntimeError(f"{Path(self.command[0]).name} {name} failed: {body}")
        return body

    def _stderr(self):
        with self._stderr_lock:
            return "\n".join(self._stderr_lines)[-4000:]

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.close()
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        self.process.stdout.close()
        self.process.stderr.close()


def _load_engine_helpers():
    repositories = Path(
        os.environ.get(
            "STACK_REPOS",
            Path(__file__).resolve().parent / ".3d-stack",
        )
    )
    rigid_stack = repositories / "sculta" / "examples" / "rigid-stack"
    if not rigid_stack.is_dir():
        raise RuntimeError(
            "Sculta's rigid-stack example is required; set STACK_REPOS to the "
            "directory containing the pinned Sculta, Hullyeah, BoneDry, and Jolteon checkouts."
        )

    import sys

    sys.path.insert(0, str(rigid_stack))
    try:
        from rigid_glb import bind_clip, pose_code
        from stack import CONDITION, LIGHTS, command_for, validate_animated_asset
    except ImportError as error:
        raise RuntimeError(f"Could not load Sculta's rigid-stack helpers: {error}") from error
    finally:
        sys.path.remove(str(rigid_stack))
    return {
        "bind_clip": bind_clip,
        "pose_code": pose_code,
        "condition": CONDITION,
        "lights": LIGHTS,
        "command_for": command_for,
        "validate_animated_asset": validate_animated_asset,
    }


def _verify_png(path: Path):
    with path.open("rb") as image:
        header = image.read(24)
    if len(header) != 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"Jolteon did not export a valid PNG frame: {path.name}")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    if (width, height) != RENDER_SIZE:
        raise RuntimeError(
            f"Jolteon exported {width}x{height}; expected {RENDER_SIZE[0]}x{RENDER_SIZE[1]}."
        )


def render_sculta_scene(
    scene: dict,
    output_path: str,
    duration: int = 5,
    fps: int = FPS,
) -> str:
    duration = max(1, min(8, int(duration)))
    if not isinstance(fps, int) or fps < 2 or fps > FPS:
        raise ValueError(f"fps must be between 2 and {FPS}")
    validate_scene_sources(scene, duration=duration, fps=fps)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to encode the Jolteon-rendered frames.")

    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output.with_name(f"{output.stem}.part{output.suffix}")
    helpers = _load_engine_helpers()
    scene_data = dict(scene)
    scene_index = int(scene_data.get("scene_index", 1))
    clients = {}

    def client(engine, directory):
        if engine not in clients:
            clients[engine] = McpProcessClient(
                helpers["command_for"](engine),
                directory,
            )
        return clients[engine]

    try:
        with tempfile.TemporaryDirectory(
            prefix=f"scene-{scene_index}-sculta-",
            dir=output.parent,
        ) as directory_name:
            directory = Path(directory_name)
            (directory / "frames").mkdir()

            try:
                sculta = client("sculta", directory)
                sculta.call("tx", action="reset")
                sculta.call(
                    "eval",
                    code=scene_data["sculta_geometry"],
                    strict=True,
                    scene=True,
                    out=["cad.glb"],
                )
                if not (directory / "cad.glb").is_file():
                    sculta.call("export", scene=True, path="cad.glb")

                hullyeah = client("hullyeah", directory)
                hullyeah.call(
                    "eval",
                    code=f'asset = load("cad.glb") {helpers["condition"]}',
                    strict=True,
                )
                hullyeah.call("export", path="visual.glb")

                bonedry = client("bonedry", directory)
                bonedry.call("tx", action="reset")
                bonedry.call(
                    "eval",
                    code=f'assembly = load("visual.glb")\n{scene_data["bonedry_motion"]}',
                    strict=True,
                    out=["motion.glb"],
                )
                tracks, children, times = helpers["bind_clip"](
                    directory / "visual.glb",
                    directory / "motion.glb",
                    directory / "animated.glb",
                )
                expected_frames = duration * fps
                if len(times) not in (expected_frames, expected_frames + 1):
                    raise RuntimeError(
                        f"BoneDry produced {len(times)} animation frames; "
                        f"expected {expected_frames} or {expected_frames + 1}."
                    )
                helpers["validate_animated_asset"](
                    directory / "cad.glb",
                    directory / "animated.glb",
                )

                jolteon = client("jolteon", directory)
                jolteon.call("tx", action="reset")
                setup = (
                    'import("animated.glb",as="stack-visual")\n'
                    'camera(fov=36) | frame(fill=0.65)\n'
                    f'{helpers["lights"]}'
                )
                jolteon.call("eval", code=setup, strict=True)
                jolteon.call("tx", action="checkpoint", tag="rest")

                frame_hashes = set()
                for frame in range(len(times)):
                    jolteon.call("tx", action="rollback", tag="rest")
                    camera_azimuth = ((scene_index * 47) % 360) + (
                        32 * frame / max(1, len(times) - 1)
                    )
                    source = (
                        f'camera(fov=36) | frame(fill=0.65,az={camera_azimuth:.3f},el=25)\n'
                        + helpers["pose_code"](tracks, children, frame)
                        + f'\nrender(engine="fast",res={RENDER_SIZE},tone="agx")'
                    )
                    jolteon.call("eval", code=source, strict=True)
                    relative_path = f"frames/frame_{frame:04d}.png"
                    jolteon.call("export", path=relative_path)
                    frame_path = directory / relative_path
                    _verify_png(frame_path)
                    frame_hashes.add(hashlib.sha256(frame_path.read_bytes()).digest())

                if len(frame_hashes) < 2:
                    raise RuntimeError(
                        f"Jolteon rendered identical frames for scene {scene_index}; "
                        "the scene has no visible motion."
                    )

                output_frames = duration * 24
                encode = subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-framerate",
                        str(fps),
                        "-i",
                        str(directory / "frames" / "frame_%04d.png"),
                        "-vf",
                        f"fps=24,scale={OUTPUT_SIZE[0]}:{OUTPUT_SIZE[1]}:flags=lanczos",
                        "-frames:v",
                        str(output_frames),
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
                    timeout=600,
                    check=False,
                )
                if encode.returncode:
                    detail = (encode.stderr or encode.stdout or "No FFmpeg output")[-4000:]
                    raise RuntimeError(f"FFmpeg video encoding failed: {detail}")
                if not temp_output.is_file() or temp_output.stat().st_size < 25000:
                    raise RuntimeError("FFmpeg completed without producing a usable video.")
                os.replace(temp_output, output)
            except Exception as error:
                raise RuntimeError(
                    f"Sculta/BoneDry/Jolteon rendering failed for scene {scene_index}: {error}"
                ) from error
            finally:
                for process in clients.values():
                    process.close()
                clients.clear()
    finally:
        if temp_output.exists():
            temp_output.unlink()

    return str(output)


def _self_test(output_path: str):
    geometry = (
        'stage = box(0.6,0.6,0.12,z0=-0.12) | mat("stage",color=(0.12,0.18,0.30),roughness=0.9)\n'
        'body = sphere(0.34) | scale(0.78,0.66,1.15) | move(0,0,0.88) | mat("body",color=(0.82,0.36,0.18),roughness=0.88)\n'
        'head = sphere(0.24) | move(0,0,1.43) | mat("head",color=(0.94,0.68,0.48),roughness=0.9)\n'
        'left_arm = sphere(0.13) | scale(0.85,0.85,1.55) | move(-0.34,0,0.96) | mat("left_arm",color=(0.94,0.68,0.48),roughness=0.9)\n'
        'right_arm = sphere(0.13) | scale(0.85,0.85,1.55) | move(0.34,0,0.96) | mat("right_arm",color=(0.94,0.68,0.48),roughness=0.9)\n'
        'left_leg = sphere(0.15) | scale(0.8,0.8,1.4) | move(-0.14,0,0.30) | mat("left_leg",color=(0.12,0.35,0.62),roughness=0.9)\n'
        'right_leg = sphere(0.15) | scale(0.8,0.8,1.4) | move(0.14,0,0.30) | mat("right_leg",color=(0.12,0.35,0.62),roughness=0.9)'
    )
    motion = (
        'rig = assembly | rig_from_parts(root="stage",name="smoke_test")\n'
        '  | joint("body_fixed",parent="stage",child="body",type="fixed",anchor=(0,0,0.45),axis=(0,0,1))\n'
        '  | joint("head_fixed",parent="body",child="head",type="fixed",anchor=(0,0,1.2),axis=(0,0,1))\n'
        '  | joint("left_arm_hinge",parent="body",child="left_arm",type="hinge",anchor=(-0.28,0,1.05),axis=(0,1,0))\n'
        '  | joint("right_arm_hinge",parent="body",child="right_arm",type="hinge",anchor=(0.28,0,1.05),axis=(0,1,0))\n'
        '  | joint("left_leg_fixed",parent="body",child="left_leg",type="fixed",anchor=(-0.14,0,0.2),axis=(0,0,1))\n'
        '  | joint("right_leg_fixed",parent="body",child="right_leg",type="fixed",anchor=(0.14,0,0.2),axis=(0,0,1))\n'
        'clip = rig | animate(name="smoke_test",duration=2,fps=2,loop=false)\n'
        '  | actuate("left_arm_hinge",from=0,to=35) | actuate("right_arm_hinge",from=0,to=-35)\n'
        '  | lint(swept_collision=false)'
    )
    return render_sculta_scene(
        {
            "sculta_geometry": geometry,
            "bonedry_motion": motion,
            "scene_index": 0,
        },
        output_path,
        duration=2,
        fps=2,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sculta/BoneDry/Jolteon renderer")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", default="sculta-smoke-test.mp4")
    options = parser.parse_args()
    if not options.self_test:
        parser.error("--self-test is required")
    print(_self_test(options.output))
