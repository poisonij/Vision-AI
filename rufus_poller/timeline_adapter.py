"""Map timestamped Vision evidence to the bounded poller result."""

import base64
import os

from .vision_timeline.pipeline import pipeline

from .speech_transcription import transcribe_video


def analyze(video_path, output, duration):
    # Import lazily so the original processor keeps its existing dependencies.
    from .pipeline_adapter import _shrink_jpeg

    data = pipeline(
        video_path, output, budget=6, balance_coverage=True,
        model=os.environ.get("VISION_TIMELINE_WHISPER_MODEL") or None,
        cli=os.environ.get("VISION_TIMELINE_WHISPER_CLI", "whisper-cli"),
    )
    frames = [
        {
            "timestamp_seconds": frame["timestamp"],
            "data_base64": base64.b64encode(
                _shrink_jpeg(output / frame["image"], output)
            ).decode("ascii"),
        }
        for frame in data["frames"] if frame["timestamp"] <= duration
    ]
    timeline = []
    transcript = []
    remaining = 4000
    for event in data["timeline"]["events"]:
        start = event["start"]
        end = min(event["end"], duration)
        if start is None or start >= end:
            continue
        if event["type"] == "speech" and len(transcript) < 120:
            text = event["text"][:min(500, remaining)].strip()
            if text:
                transcript.append({"start_seconds": start, "end_seconds": end, "text": text})
                remaining -= len(text)
        elif event["type"] in {"visual_change", "audio_activity"} and len(timeline) < 100:
            timeline.append({"type": event["type"], "start_seconds": start, "end_seconds": end})
    if not transcript and data["speech_status"] == "unavailable":
        transcript = transcribe_video(video_path, output, duration)
    return {
        "duration_seconds": duration, "frames": frames,
        "transcript_segments": transcript, "timeline": timeline,
    }
