"""Display geometry and orientation-neutral limits for local video analysis."""

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path

MAX_EDGE = 4096
MAX_PIXELS = 4096 * 2160
MAX_DURATION = 120
INGEST_EDGE = 1920
TILE_EDGE = 352


@dataclass(frozen=True)
class VideoGeometry:
    width: int
    height: int
    sar: Fraction
    rotation: int

    def tile(self) -> tuple[int, int]:
        width, height = self.width * self.sar, Fraction(self.height)
        if self.rotation % 180:
            width, height = height, width
        factor = Fraction(TILE_EDGE, 1) / max(width, height)
        # Round to even square-pixel dimensions for broad JPEG decoder support.
        return tuple(max(2, 2 * round(value * factor / 2)) for value in (width, height))


def probe_geometry(video: Path) -> VideoGeometry:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-max_alloc", "33554432",
        "-protocol_whitelist", "file", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,sample_aspect_ratio:stream_side_data=rotation:format=duration",
        "-of", "json", str(video.resolve(strict=True)),
    ], check=True, capture_output=True, timeout=15)
    document = json.loads(result.stdout)
    if not document["streams"]:
        raise ValueError("Input has no video stream")
    stream = document["streams"][0]
    width, height = stream["width"], stream["height"]
    if min(width, height) < 2 or max(width, height) > MAX_EDGE or width * height > MAX_PIXELS:
        raise ValueError(f"Video exceeds the {MAX_EDGE}-pixel edge or {MAX_PIXELS}-pixel frame limit")
    duration = float(document.get("format", {}).get("duration", "nan"))
    if not isfinite(duration) or not 0 < duration <= MAX_DURATION:
        raise ValueError(f"Video must have a known duration of at most {MAX_DURATION} seconds")
    ratio = stream.get("sample_aspect_ratio", "1:1")
    sar = Fraction(1) if ratio in {"0:1", "0:0", "N/A"} else Fraction(ratio.replace(":", "/"))
    if sar <= 0:
        raise ValueError("Video has an invalid sample aspect ratio")
    rotation = next(
        (item["rotation"] for item in stream.get("side_data_list", []) if "rotation" in item),
        0,
    )
    if rotation % 90:
        raise ValueError("Only right-angle rotation metadata is supported")
    return VideoGeometry(width, height, sar, rotation % 360)
