"""Save eagle-eye and wrist RGB views during the marker-and-cap task.

On macOS: uv run mjpython scripts/render_cameras.py
"""

from pathlib import Path
import struct
import zlib

import mujoco

from ik_task import PickAndPlace


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "camera_previews"


def png_chunk(kind: bytes, content: bytes) -> bytes:
    return (struct.pack(">I", len(content)) + kind + content
            + struct.pack(">I", zlib.crc32(kind + content) & 0xFFFFFFFF))


def save_png(path: Path, rgb) -> None:
    height, width, channels = rgb.shape
    if channels != 3:
        raise ValueError("Expected an RGB image")
    rows = b"".join(b"\0" + row.tobytes() for row in rgb)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
                     + png_chunk(b"IDAT", zlib.compress(rows))
                     + png_chunk(b"IEND", b""))


def main() -> None:
    task = PickAndPlace()
    model, data = task.model, task.data
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def render(camera: str) -> None:
        width, height = map(int, model.cam_resolution[model.camera(camera).id])
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera=camera)
            path = OUTPUT / f"{camera}.png"
            save_png(path, renderer.render())
            print(path)

    original_move = task.move

    def capture_move(name, *args, **kwargs):
        original_move(name, *args, **kwargs)
        if name == "cap lift":
            render("eagle_eye")

    task.move = capture_move
    task.run()
    render("robot_wrist_camera")


if __name__ == "__main__":
    main()
