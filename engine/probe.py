"""Render a visual challenge with the system FFmpeg."""

import secrets
import subprocess
import tempfile
from pathlib import Path

ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def new_code() -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(6))


def _pixel_png(png: bytes) -> bytes:
    """Keep only the chunks required for FFmpeg's non-paletted PNG."""
    if not png.startswith(PNG_SIGNATURE):
        raise RuntimeError("FFmpeg returned an invalid PNG")
    chunks = [PNG_SIGNATURE]
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(png):
        size = int.from_bytes(png[offset:offset + 4], "big")
        kind = png[offset + 4:offset + 8]
        end = offset + size + 12
        if end > len(png):
            break
        if kind in (b"IHDR", b"IDAT", b"IEND"):
            chunks.append(png[offset:end])
        if kind == b"IEND":
            return b"".join(chunks)
        offset = end
    raise RuntimeError("FFmpeg returned an incomplete PNG")


def render_png(code: str) -> bytes:
    if len(code) != 6 or any(char not in ALPHABET for char in code):
        raise ValueError("Expected six challenge characters")
    # The filter graph goes through stdin so the code stays out of process arguments.
    graph = (
        f"drawtext=fontfile={FONT}:text={code}:fontsize=52:fontcolor=black:"
        "x=(w-tw)/2:y=(h-th)/2"
    )
    try:
        result = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-v", "error", "-max_alloc", "16777216",
                "-filter_complex_threads", "1",
                "-f", "lavfi", "-i", "color=white:s=320x112:r=1",
                "-/filter_complex", "/dev/stdin", "-frames:v", "1",
                "-an", "-threads", "1", "-c:v", "png", "-pix_fmt", "rgb24",
                "-f", "image2pipe", "pipe:1",
            ],
            input=graph.encode("ascii"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError("FFmpeg could not render the challenge") from None
    return _pixel_png(result.stdout)


def save_png(directory: Path, png: bytes) -> Path:
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix="probe-", suffix=".png", delete=False
    ) as output:
        output.write(png)
        return Path(output.name)
