"""Extract a bounded local speech-analysis sample without external services."""

import json
import resource
import re
import subprocess
import time
import wave
from pathlib import Path
from decimal import Decimal

from video_geometry import MAX_DURATION


def extract_audio(video: Path, output: Path) -> tuple[str, Decimal | None, Decimal]:
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-protocol_whitelist", "file",
        "-select_streams", "a:0", "-show_entries", "stream=index", "-of", "json",
        str(video.resolve(strict=True)),
    ], capture_output=True, check=True, timeout=15)
    if not json.loads(probe.stdout)["streams"]:
        return "The input has no audio stream.", None, Decimal(0)
    try:
        decoded = subprocess.run([
            "ffmpeg", "-nostdin", "-v", "info", "-copyts", "-max_alloc", "33554432",
            "-threads", "1", "-filter_threads", "1", "-protocol_whitelist", "file",
            "-i", str(video.resolve()), "-map", "0:a:0", "-vn", "-t", str(MAX_DURATION),
            "-af", "aresample=16000:async=1,aformat=sample_fmts=s16:channel_layouts=mono,ashowinfo",
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-threads", "1",
            "-n", str(output.resolve()),
        ], capture_output=True, check=True, timeout=20)
        match = re.search(rb"ashowinfo[^\n]*? n:0 [^\n]*?pts_time:([^ ]+)", decoded.stderr)
        if not match:
            raise ValueError("Missing first decoded audio timestamp")
        audio_start = Decimal(match.group(1).decode("ascii"))
        with wave.open(str(output), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("Unexpected WAV format")
            duration = Decimal(audio.getnframes()) / audio.getframerate()
            if duration <= 0:
                raise ValueError("Decoded audio is empty")
    except (subprocess.SubprocessError, OSError, ValueError, EOFError, wave.Error) as error:
        output.unlink(missing_ok=True)
        raise ValueError("Could not decode the audio sample") from error
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (
        f"[Audio sample](audio.wav) — {duration:.3f} s, 16 kHz mono PCM16. "
        f"First source PTS {audio_start} s. Wall time {time.perf_counter() - start:.4f} s. "
        f"Child CPU {(after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime):.4f} s."
    ), audio_start, duration
