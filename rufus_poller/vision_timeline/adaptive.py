"""CPU-first, full-frame-rate motion scan with budgeted event-window evidence."""
import argparse
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path

from .vision import run


ANALYSIS_SIDE = 64
FRAME_BYTES = ANALYSIS_SIDE * ANALYSIS_SIDE
MOTION_MEAN_THRESHOLD = 2.2
MOTION_CHANGED_FRACTION_THRESHOLD = 0.025
EVENT_GAP_SECONDS = 0.65
EVENT_PRE_SECONDS = 0.50
EVENT_POST_SECONDS = 0.75
PTS_TIME = re.compile(rb"pts_time:([+-]?(?:\d+(?:\.\d*)?|\.\d+))")


def _read_exact(stream, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            return b"".join(chunks) if chunks else b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _evenly_spaced(values, count):
    if count <= 0 or not values:
        return []
    if count >= len(values):
        return list(values)
    if count == 1:
        return [values[len(values) // 2]]
    return [values[round(i * (len(values) - 1) / (count - 1))] for i in range(count)]


def _motion_windows(src, duration, fps):
    """Compare every decoded frame at 64x64 and retain its source presentation time."""
    vf = (
        f"scale={ANALYSIS_SIDE}:{ANALYSIS_SIDE}:force_original_aspect_ratio=decrease,"
        f"pad={ANALYSIS_SIDE}:{ANALYSIS_SIDE}:(ow-iw)/2:(oh-ih)/2,format=gray,"
        "showinfo@vision=checksum=0"
    )
    cmd = [
        "ffmpeg", "-nostdin", "-loglevel", "info", "-threads", "1", "-i", str(src),
        "-map", "0:v:0", "-an", "-sn", "-t", f"{duration:.6f}",
        "-vf", vf, "-fps_mode", "passthrough", "-pix_fmt", "gray",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.stdout is None or proc.stderr is None:
        proc.kill()
        raise RuntimeError("Could not open FFmpeg frame stream")

    hits = []
    frame_times = []
    previous = None
    frame_index = 0

    def collect_pts():
        for line in proc.stderr:
            match = PTS_TIME.search(line)
            if match:
                try:
                    value = float(match.group(1))
                    if math.isfinite(value):
                        frame_times.append(value)
                except ValueError:
                    pass

    stderr_reader = threading.Thread(target=collect_pts, daemon=True)
    stderr_reader.start()
    try:
        while True:
            current = _read_exact(proc.stdout, FRAME_BYTES)
            if len(current) != FRAME_BYTES:
                break
            if previous is not None:
                absolute_delta = [abs(a - b) for a, b in zip(previous, current)]
                mean_delta = sum(absolute_delta) / FRAME_BYTES
                changed = sum(delta >= 18 for delta in absolute_delta) / FRAME_BYTES
                if (
                    mean_delta >= MOTION_MEAN_THRESHOLD
                    or changed >= MOTION_CHANGED_FRACTION_THRESHOLD
                ):
                    hits.append((frame_index, round(max(mean_delta, changed * 20.0), 3)))
            previous = current
            frame_index += 1
    finally:
        proc.stdout.close()
    return_code = proc.wait()
    stderr_reader.join()
    proc.stderr.close()
    if return_code:
        raise RuntimeError("FFmpeg could not decode the complete video")

    timing_origin = "source_pts"
    if len(frame_times) == frame_index and frame_times:
        first_pts = frame_times[0]
        frame_times = [max(0.0, value - first_pts) for value in frame_times]
    else:
        # Some codecs or FFmpeg builds omit showinfo timestamps. Preserve the
        # previous fallback explicitly instead of pairing partial PTS data.
        frame_times = [i / fps for i in range(frame_index)]
        timing_origin = "estimated_fps"

    grouped = []
    for hit_index, score in hits:
        timestamp = min(duration, frame_times[hit_index])
        if not grouped or timestamp - grouped[-1]["last_time"] > EVENT_GAP_SECONDS:
            grouped.append({
                "first_time": timestamp,
                "last_time": timestamp,
                "peak_time": timestamp,
                "peak_score": score,
            })
        else:
            group = grouped[-1]
            group["last_time"] = timestamp
            if score > group["peak_score"]:
                group["peak_time"] = timestamp
                group["peak_score"] = score

    windows = []
    for group in grouped:
        start = max(0.0, group["first_time"] - EVENT_PRE_SECONDS)
        end = min(max(duration - 0.05, 0.0), group["last_time"] + EVENT_POST_SECONDS)
        if windows and start <= windows[-1]["end"]:
            windows[-1]["end"] = max(windows[-1]["end"], end)
            if group["peak_score"] > windows[-1]["peak_score"]:
                windows[-1]["peak_time"] = group["peak_time"]
                windows[-1]["peak_score"] = group["peak_score"]
        else:
            windows.append({
                "start": round(start, 3),
                "end": round(end, 3),
                "peak_time": round(group["peak_time"], 3),
                "peak_score": round(group["peak_score"], 3),
            })
    return windows, frame_index, timing_origin


def _coverage_times(windows, end, budget):
    """Use evenly spaced anchors, nudging each to a nearby change when possible."""
    spacing = end / (budget - 1)
    times = [0.0]
    for index in range(1, budget - 1):
        anchor = index * spacing
        nearby = [
            window for window in windows
            if abs(window["peak_time"] - anchor) <= spacing * 0.125
        ]
        if nearby:
            event = max(nearby, key=lambda item: (item["peak_score"], -abs(item["peak_time"] - anchor)))
            anchor = event["peak_time"]
        times.append(anchor)
    times.append(end)
    return sorted({round(timestamp, 3) for timestamp in times})


def select_details(src, duration, budget=30, mode="intelligent", fps=30.0, *, balance_coverage=False):
    if mode not in ("eco", "intelligent", "deep") or not 2 <= budget <= 120:
        raise ValueError("Invalid settings")
    fps = fps if math.isfinite(fps) and fps > 0 else 30.0
    windows, scanned, timing_origin = _motion_windows(src, duration, fps)

    end = max(duration - 0.05, 0.0)
    if balance_coverage:
        return _coverage_times(windows, end, budget), scanned, windows, timing_origin

    baseline = min(
        budget,
        max(2, int(duration / {"eco": 8, "intelligent": 4, "deep": 2}[mode]) + 1),
    )
    uniform = [i * end / (baseline - 1) for i in range(baseline)]

    # Keep at least one point from each detected event when the output budget allows.
    peak_slots = max(0, budget - 2)
    chosen_peaks = _evenly_spaced(windows, min(len(windows), peak_slots))
    selected = {0.0, round(end, 3)}
    for window in chosen_peaks:
        selected.add(round(window["peak_time"], 3))

    event_rate = {"eco": 1.0, "intelligent": 4.0, "deep": 8.0}[mode]
    event_candidates = []
    for window in windows:
        count = max(1, int((window["end"] - window["start"]) * event_rate) + 1)
        event_candidates.extend(
            window["start"] + i * (window["end"] - window["start"]) / max(1, count - 1)
            for i in range(count)
        )
    event_candidates = [
        round(t, 3) for t in event_candidates
        if all(abs(t - existing) >= 0.10 for existing in selected)
    ]
    remaining = max(0, budget - len(selected))
    for t in _evenly_spaced(event_candidates, remaining):
        selected.add(t)
    for t in uniform:
        if len(selected) >= budget:
            break
        selected.add(round(t, 3))

    times = sorted(selected)[:budget]
    # If rounding or event peaks consumed the budget, preserve the final endpoint.
    if times and times[-1] < end:
        times[-1] = round(end, 3)
        times = sorted(set(times))
    return times, scanned, windows, timing_origin


def select(src, duration, budget=30, mode="intelligent"):
    """Backward-compatible selector interface."""
    times, scanned, _, _ = select_details(src, duration, budget, mode)
    return times, scanned


def analyze(src, out, budget=30, mode="intelligent", *, balance_coverage=False):
    import shutil

    src = Path(src).resolve()
    out = Path(out).resolve()
    info = json.loads(run(
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(src)
    ))
    duration = float(info["format"]["duration"])
    if not 0 < duration <= 1800:
        raise ValueError("Duration must be 0–1800 seconds")
    out.mkdir(parents=True, exist_ok=False)
    start_time = time.monotonic()
    video_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
    try:
        visual_duration = min(duration, float(video_stream["duration"]))
    except (KeyError, ValueError, TypeError):
        visual_duration = duration
    rate = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "30/1"
    try:
        numerator, denominator = rate.split("/", 1)
        fps = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    times, scanned, events, timing_origin = select_details(
        src, visual_duration, budget, mode, fps, balance_coverage=balance_coverage
    )
    records = []
    for i, timestamp in enumerate(times):
        image = out / f"frame_{i:03}.jpg"
        run(
            "ffmpeg", "-nostdin", "-v", "error", "-ss", str(timestamp), "-i", str(src),
            "-frames:v", "1", "-vf", "scale=640:-2:out_range=full,format=yuvj420p",
            "-threads", "1", str(image),
        )
        if image.exists():
            in_event = any(event["start"] <= timestamp <= event["end"] for event in events)
            records.append({
                "timestamp": timestamp,
                "image": image.name,
                "reason": "motion_event" if in_event else "uniform_context",
            })
    if any(stream["codec_type"] == "audio" for stream in info["streams"]):
        run("ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(out / "audio.wav"))
    result = {
        "mode": mode,
        "duration": duration,
        "source_fps_estimate": round(fps, 3),
        "timing_origin": timing_origin,
        "low_resolution_frames_scanned": scanned,
        "motion_events": events,
        "frames": records,
        "elapsed_seconds": round(time.monotonic() - start_time, 3),
        "transcript": None,
        "limitations": (
            "The motion pass compares every decoded frame after downscaling to 64x64. "
            "It is a cheap event cue, not semantic recognition; subtle or low-contrast actions "
            "can still be missed. Event timestamps use decoded presentation times when FFmpeg "
            "provides them; otherwise they fall back to the stream's average FPS estimate."
        ),
    }
    (out / "evidence.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--budget", type=int, default=30)
    parser.add_argument("--mode", choices=["eco", "intelligent", "deep"], default="intelligent")
    args = parser.parse_args()
    print(json.dumps(analyze(args.video, args.output, args.budget, args.mode), indent=2))
