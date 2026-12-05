"""Create a timestamped JPEG sheet from a short local video."""

import argparse
import json
import re
import resource
import subprocess
import time
from decimal import Decimal
from pathlib import Path

from probe import FONT
from video_geometry import MAX_PIXELS, probe_geometry

TIMESTAMP = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(\S+)")
SCAN_TIMESTAMP = re.compile(r"^\[showinfo@(inventory|cuts) @ [^\]]+\].*?\bn:\s*\d+\s+pts:\s*(-?\d+|NOPTS)\s", re.MULTILINE)
SCAN_TIME_BASE = re.compile(r"^\[showinfo@inventory @ [^\]]+\] config in time_base: (\d+)/(\d+),", re.MULTILINE)


def process(command: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, check=True, timeout=20)


def choose_frames(ordered_pts: list[int], scene_pts: list[int]) -> list[int]:
    """Reserve the endpoints and up to three scene changes; fill with uniform targets."""
    count = min(6, len(ordered_pts))
    first, last = ordered_pts[0], ordered_pts[-1]
    cuts = sorted((set(scene_pts) & set(ordered_pts)) - {first, last})
    if len(cuts) > 3:
        cuts = [cuts[round(i * (len(cuts) - 1) / 2)] for i in range(3)]
    chosen = {first, last, *cuts[:max(0, count - 2)]}
    targets = [first + (last - first) * Decimal(i) / max(1, count - 1) for i in range(count)]
    candidates = {min(ordered_pts, key=lambda pts: abs(pts - target)) for target in targets}
    while len(chosen) < count:
        remaining = (candidates - chosen) or (set(ordered_pts) - chosen)
        chosen.add(max(remaining, key=lambda pts: (min(abs(pts - p) for p in chosen), -pts)))
    return sorted(chosen)


def probe_timestamps(video: Path) -> tuple[int, dict[int, Decimal]]:
    decoded = process([
        "ffprobe", "-v", "error", "-max_alloc", "33554432", "-max_pixels", str(MAX_PIXELS),
        "-threads", "1", "-protocol_whitelist", "file",
        "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp,best_effort_timestamp_time",
        "-of", "json", str(video.resolve(strict=True)),
    ])
    frames = json.loads(decoded.stdout)["frames"]
    timestamps = {
        int(frame["best_effort_timestamp"]): Decimal(frame["best_effort_timestamp_time"])
        for frame in frames if "best_effort_timestamp_time" in frame
    }
    return len(frames), timestamps


def scan_scenes(video: Path) -> tuple[int, dict[int, Decimal], list[int]]:
    graph = (
        "showinfo@inventory=checksum=0,"
        "scale=320:320:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1,"
        r"select=gt(scene\,0.32),showinfo@cuts=checksum=0"
    )
    scan = process([
        "ffmpeg", "-nostdin", "-nostats", "-hide_banner", "-v", "info", "-copyts",
        "-max_alloc", "33554432", "-max_pixels", str(MAX_PIXELS), "-filter_threads", "1", "-threads", "1",
        "-protocol_whitelist", "file", "-i", str(video.resolve()),
        "-map", "0:v:0", "-an", "-vf", graph, "-threads", "1", "-f", "null", "-",
    ])
    log = scan.stderr.decode()
    inventory, cuts = [], []
    for source, pts in SCAN_TIMESTAMP.findall(log):
        (inventory if source == "inventory" else cuts).append(pts)
    time_bases = set(SCAN_TIME_BASE.findall(log))
    # A stream can reconfigure its filters. Use the probe if the scan does not
    # provide a single source clock or leaves any frame without a PTS.
    if len(time_bases) == 1 and inventory and "NOPTS" not in inventory:
        numerator, denominator = map(Decimal, time_bases.pop())
        frame_count = len(inventory)
        timestamps = {int(pts): Decimal(pts) * numerator / denominator for pts in inventory}
    else:
        frame_count, timestamps = probe_timestamps(video)
    return frame_count, timestamps, [int(pts) for pts in cuts if pts != "NOPTS"]


def create_sheet(video: Path, output: Path, *, adaptive: bool = False) -> dict:
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    geometry = probe_geometry(video)
    tile_width, tile_height = geometry.tile()
    scene_pts = []
    if adaptive:
        frame_count, timestamps, scene_pts = scan_scenes(video)
    else:
        frame_count, timestamps = probe_timestamps(video)
    ordered_pts = sorted(timestamps)
    if not ordered_pts:
        raise ValueError("Video has no decoded timestamps")
    if adaptive:
        chosen = choose_frames(ordered_pts, scene_pts)
    else:
        count = min(6, len(ordered_pts))
        first, last = ordered_pts[0], ordered_pts[-1]
        targets = [first + (last - first) * Decimal(i) / max(1, count - 1) for i in range(count)]
        chosen = sorted({min(ordered_pts, key=lambda pts: abs(pts - target)) for target in targets})
    select = "+".join(f"eq(pts\\,{pts})" for pts in chosen)
    graph = (
        f"select={select},"
        f"showinfo,scale={tile_width}:{tile_height},setsar=1,"
        f"drawtext=fontfile={FONT}:text='%{{pts}} s':fontcolor=white:"
        "fontsize=18:box=1:boxcolor=black@0.8:boxborderw=3:x=8:y=h-th-7,"
        "tile=3x2:padding=4:margin=4:color=black"
    )
    encoded = process([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "info", "-copyts",
        "-max_alloc", "33554432", "-max_pixels", str(MAX_PIXELS), "-filter_threads", "1", "-threads", "1",
        "-protocol_whitelist", "file", "-i", str(video.resolve()),
        "-map", "0:v:0", "-an", "-vf", graph, "-frames:v", "1", "-threads", "1",
        "-c:v", "mjpeg", "-q:v", "4", "-f", "image2pipe", "pipe:1",
    ])
    selected = [
        (int(index), int(pts), Decimal(seconds))
        for index, pts, seconds in TIMESTAMP.findall(encoded.stderr.decode())
    ]
    if [pts for _, pts, _ in selected] != chosen or any(
        abs(timestamps[pts] - seconds) > max(Decimal("0.000001"), abs(seconds) * Decimal("0.000005"))
        for _, pts, seconds in selected
    ):
        raise ValueError("Selected FFmpeg timestamps do not agree with the decoded frame inventory")
    if any(a[2] >= b[2] for a, b in zip(selected, selected[1:])):
        raise ValueError("Selected timestamps must increase")
    if not encoded.stdout.startswith(b"\xff\xd8") or not encoded.stdout.endswith(b"\xff\xd9"):
        raise ValueError("FFmpeg did not produce a complete JPEG")
    with output.open("xb") as handle:
        handle.write(encoded.stdout)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "decoded_frames": frame_count,
        "source_dimensions": (geometry.width, geometry.height),
        "rotation_degrees": geometry.rotation,
        "source_sar": str(geometry.sar),
        "tile_dimensions": (tile_width, tile_height),
        "selected_scene_pts": sorted(set(scene_pts) & set(chosen)),
        "selected_pts": [pts for _, pts, _ in selected],
        "selected_seconds": [str(seconds) for _, _, seconds in selected],
        "jpeg_bytes": len(encoded.stdout),
        "elapsed_seconds": round(time.perf_counter() - start, 4),
        "ffmpeg_ffprobe_user_seconds": round(children.ru_utime - before.ru_utime, 4),
        "ffmpeg_ffprobe_system_seconds": round(children.ru_stime - before.ru_stime, 4),
        "max_child_rss_kib": children.ru_maxrss,
        "process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(create_sheet(args.video, args.output), indent=2))
