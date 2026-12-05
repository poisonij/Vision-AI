"""Prepare full-length local media for Rufus's bounded analysis."""

from math import isfinite
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from video_geometry import MAX_DURATION

MAX_VIDEO_BYTES = 30_000_000


def prepare_video(
    source: Path, work: Path, duration: float, *, max_bytes: int = MAX_VIDEO_BYTES,
) -> Path:
    """Keep an in-budget MP4 intact or reduce its video bitrate without trimming."""
    if not isfinite(duration) or not 0 < duration <= MAX_DURATION:
        raise ValueError(f"Video must have a finite duration of at most {MAX_DURATION} seconds")
    if source.stat().st_size <= max_bytes:
        return source

    packets = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-select_streams", "a:0", "-show_entries", "packet=size",
        "-of", "csv=p=0", str(source.resolve(strict=True)),
    ], check=True, capture_output=True, text=True, timeout=15)
    audio_bytes = sum(int(line.split(",")[0]) for line in packets.stdout.splitlines() if line.strip())
    # Reserve container overhead and a one-second encoder buffer.
    video_rate = int((max_bytes * 0.90 - audio_bytes) * 8 / (duration + 1))
    if video_rate <= 0:
        raise ValueError("Audio and container overhead leave no room for video under the byte limit")

    with NamedTemporaryFile(dir=work, prefix="delivery-", suffix=".mp4", delete=False) as file:
        output = Path(file.name)
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "2", "-filter_threads", "1",
            "-protocol_whitelist", "file", "-i", str(source.resolve()),
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", "scale=720:720:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1",
            "-c:v", "libx264", "-preset", "veryfast", "-threads:v", "2", "-crf", "23",
            "-maxrate", str(video_rate), "-bufsize", str(video_rate),
            "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            "-c:a", "copy", str(output),
        ], check=True, capture_output=True, timeout=60)
        if not 0 < output.stat().st_size <= max_bytes:
            raise ValueError("Full-length re-encoded video exceeds the byte limit")
    except Exception:
        output.unlink(missing_ok=True)
        raise
    return output
