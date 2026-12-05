"""Bounded, optional offline Whisper.cpp transcription and timeline alignment."""

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    start: Decimal
    end: Decimal
    text: str


def parse_segments(document: dict, audio_start: Decimal, duration: Decimal) -> list[Segment]:
    result = []
    for item in document["transcription"]:
        offsets = item["offsets"]
        start = max(Decimal(0), Decimal(offsets["from"]) / 1000)
        end = min(duration, Decimal(offsets["to"]) / 1000)
        text = item["text"].strip()
        if end > start and text:
            result.append(Segment(audio_start + start, audio_start + end, text))
    return sorted(result, key=lambda segment: (segment.start, segment.end))


def transcribe(
    wav: Path, model: Path, audio_start: Decimal, duration: Decimal, *,
    output_dir: Path | None = None, language: str = "auto", executable: Path | None = None,
) -> tuple[list[Segment], str]:
    command = str(executable.resolve()) if executable else shutil.which("whisper-cli")
    if not command:
        raise RuntimeError("whisper-cli is unavailable on PATH")
    if not model.is_file() or not 0 < model.stat().st_size <= 200 * 1024 * 1024:
        raise ValueError("Supply an existing Tiny or Base model file up to 200 MiB")
    job = output_dir if output_dir is not None else wav.parent
    prefix = job / "whisper"
    metrics = job / "whisper-metrics.txt"
    start = time.perf_counter()
    subprocess.run([
        "/usr/bin/timeout", "--kill-after=5s", "240s",
        "/usr/bin/time", "-f", "user_s=%U system_s=%S peak_rss_kib=%M",
        "-o", str(metrics), "/usr/bin/prlimit", "--as=1610612736", "--cpu=240",
        "--", command, "-m", str(model.resolve()), "-f", str(wav.resolve()),
        "-t", "2", "-ng", "-l", language, "-oj", "-of", str(prefix.resolve()),
    ], capture_output=True, check=True, timeout=250)
    segments = parse_segments(json.loads(prefix.with_suffix(".json").read_text()), audio_start, duration)
    timing = f"Wall time {time.perf_counter() - start:.4f} s. {metrics.read_text().strip()}."
    return segments, timing


def escape_cell(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("|", "&#124;").replace("\n", " "))


def combined_markdown(
    frames: list[str], observations: list[dict], speech: list[Segment], status: str, *,
    references: str = "[Verified frames](contact-sheet.jpg) · [Processing evidence](evidence.md)",
) -> str:
    by_time = {Decimal(item["seconds"]): item for item in observations}
    timeline = []
    for seconds in sorted(set(map(Decimal, frames)) | set(by_time)):
        observation = by_time.get(seconds, {})
        spoken = " / ".join(segment.text for segment in speech if segment.start <= seconds < segment.end)
        timeline.append(
            f"| {seconds:.6f} | {escape_cell(observation.get('visual', '—'))} | "
            f"{escape_cell(observation.get('caption', '—'))} | {escape_cell(spoken or '—')} |"
        )
    narration = "\n".join(
        f"| {segment.start:.3f} | {segment.end:.3f} | {escape_cell(segment.text)} |"
        for segment in speech
    )
    return (
        "# Combined video analysis\n\n"
        f"{references}\n\n"
        f"Speech status: {status}\n\n"
        "Visual observations are keyed to inspected frame timestamps. Blank cells indicate no observation "
        "or no overlapping speech segment.\n\n"
        "| Source time (s) | Visual event | Visible text | Overlapping spoken narration |\n"
        "| ---: | --- | --- | --- |\n"
        + "\n".join(timeline)
        + ("\n\n## Timestamped narration\n\n| Start (s) | End (s) | Speech |\n"
           "| ---: | ---: | --- |\n" + narration if narration else "")
        + "\n"
    )
