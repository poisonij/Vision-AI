"""Whisper.cpp speech helper for the staged private Rufus poller."""

import os
import subprocess
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

MAX_SEGMENTS = 120
MAX_SEGMENT_CHARS = 500
MAX_TRANSCRIPT_CHARS = 4000


def configured_file(name: str, access: int) -> Path:
    path = Path(os.environ.get(name, ""))
    if not path.is_absolute() or not path.is_file() or not os.access(path, access):
        raise RuntimeError(f"{name} must name an accessible absolute file path")
    return path


def transcribe_video(video_path: Path, output_dir: Path, duration: float) -> list[dict]:
    """Return source-relative segment starts and bounded text for the Site result."""
    # The adapter loads these modules from the configured analysis release at job start.
    from audio import extract_audio
    from transcription import transcribe
    from video_geometry import MAX_DURATION

    if not isfinite(duration) or not 0 < duration <= MAX_DURATION:
        raise ValueError(f"Speech duration must be between 0 and {MAX_DURATION} seconds")

    executable = configured_file("VISION_WHISPER_CPP_EXECUTABLE", os.X_OK)
    model = configured_file("VISION_WHISPER_CPP_MODEL_FILE", os.R_OK)

    try:
        with TemporaryDirectory(prefix="speech-", dir=output_dir) as directory:
            wav = Path(directory) / "audio.wav"
            _, start, length = extract_audio(video_path, wav)
            if start is None:
                return []
            segments, _ = transcribe(
                wav, model, start, length, executable=executable,
                language="en" if model.name.endswith(".en.bin") else "auto",
            )
    except subprocess.TimeoutExpired:
        raise TimeoutError("Whisper.cpp speech processing timed out") from None
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, TypeError, KeyError):
        # Whisper output and subprocess errors can contain transcript text.
        raise RuntimeError("Whisper.cpp speech processing failed") from None

    result = []
    remaining = MAX_TRANSCRIPT_CHARS
    for segment in segments:
        stamp = float(segment.start)
        if not 0 <= stamp <= duration:
            continue
        text = segment.text.strip()[:min(MAX_SEGMENT_CHARS, remaining)].rstrip()
        if not text:
            continue
        result.append({"start_seconds": stamp, "text": text})
        remaining -= len(text)
        if remaining == 0 or len(result) == MAX_SEGMENTS:
            break
    return result
