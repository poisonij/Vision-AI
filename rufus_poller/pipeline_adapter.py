"""Adapt Vision 1.2's bounded TikTok ingest and analyzer to the Site contract.

The Site sends a numeric video ID only. This adapter creates the canonical
TikTok URL itself and calls the release's existing bounded ``ingest`` API in a
job-local registry. Downloading remains disabled unless the Rufus administrator
explicitly enables it in the protected service environment.
"""
from __future__ import annotations

import base64
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any
from .speech_transcription import transcribe_video

MAX_VIDEO_BYTES = 30_000_000
MAX_FRAME_BYTES = 100_000
MAX_FRAME_COUNT = 6
MAX_RESULT_JSON_BYTES = 900_000
_VIDEO_ANALYSIS_LOCK = threading.RLock()


def _load_video_analysis(root: Path) -> Any:
    root = root.resolve()
    module_file = root / "video_analysis.py"
    if not module_file.is_file():
        raise RuntimeError("VISION_VIDEO_ANALYSIS_ROOT must contain video_analysis.py")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    module = importlib.import_module("video_analysis")
    loaded_file = Path(getattr(module, "__file__", "")).resolve()
    if root not in loaded_file.parents:
        raise RuntimeError("video_analysis was imported from outside VISION_VIDEO_ANALYSIS_ROOT")
    if not all(callable(getattr(module, name, None)) for name in ("register", "ingest", "analyze_video")):
        raise RuntimeError("video_analysis must expose register, ingest, and analyze_video")
    if not isinstance(getattr(module, "ROOT", None), Path) or not isinstance(getattr(module, "REGISTRY", None), Path):
        raise RuntimeError("video_analysis must expose Path-valued ROOT and REGISTRY settings")
    return module


def _canonical_tiktok_url(video_id: str) -> str:
    """Build a provider URL from a previously validated numeric ID only."""
    if not isinstance(video_id, str) or not video_id.isdigit() or not 8 <= len(video_id) <= 25:
        raise ValueError("video_id must contain 8–25 digits")
    return f"https://www.tiktok.com/@_/video/{video_id}"


def _ingest_with_vision_release(module: Any, video_id: str, job_dir: Path) -> Path:
    """Use Vision's own bounded yt-dlp ingest, isolated to this temporary job."""
    if os.environ.get("VISION_TIKTOK_INGEST_ENABLED", "").strip().lower() not in {"1", "true", "yes"}:
        raise PermissionError("public TikTok ingest is not enabled in Rufus's protected configuration")
    if not callable(getattr(module, "ingest", None)):
        raise RuntimeError("the configured Vision release does not expose its bounded ingest API")

    root = job_dir.resolve()
    registry = root / "videos.json"
    registry.write_text("{}", encoding="utf-8")
    previous_root, previous_registry = module.ROOT, module.REGISTRY
    # The user initiated analyze_tiktok call authorizes this public-video
    # download. The release's CLI uses --authorized as a confirmation guard;
    # this adapter is the equivalent service entrypoint and adds an admin
    # enable switch above. It never accepts a URL from the Site or user.
    with _VIDEO_ANALYSIS_LOCK:
        module.ROOT, module.REGISTRY = root, registry
        try:
            module.ingest(video_id, _canonical_tiktok_url(video_id), probe_only=False)
            videos = json.loads(registry.read_text(encoding="utf-8"))
            if not isinstance(videos, dict) or set(videos) != {video_id}:
                raise ValueError("Vision ingest returned an unexpected video registry")
            registered = videos[video_id]
            candidate = Path(registered)
            if not candidate.is_absolute():
                candidate = root / candidate
            if candidate.is_symlink():
                raise ValueError("Vision ingest returned a symlinked video")
            resolved = candidate.resolve(strict=True)
            if root not in resolved.parents or not resolved.is_file():
                raise ValueError("Vision ingest returned a video outside its temporary job")
            if resolved.stat().st_size > MAX_VIDEO_BYTES:
                raise ValueError("download exceeds the 30 MB limit")
            return resolved
        finally:
            module.ROOT, module.REGISTRY = previous_root, previous_registry


def _shrink_jpeg(path: Path, work_dir: Path, max_width: int = 512) -> bytes:
    data = path.read_bytes()
    if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9") and len(data) <= MAX_FRAME_BYTES:
        return data
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("ffmpeg is required to fit extracted frames within the Site limit")
    output = work_dir / f"{path.stem}_bounded.jpg"
    for quality in (8, 12, 16, 20, 24):
        try:
            output.unlink(missing_ok=True)
            subprocess.run(
                [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(path), "-frames:v", "1",
                 "-vf", f"scale={max_width}:-2:force_original_aspect_ratio=decrease", "-q:v", str(quality), str(output)],
                check=True, capture_output=True, timeout=20,
            )
        except (subprocess.SubprocessError, OSError):
            continue
        candidate = output.read_bytes() if output.is_file() else b""
        if candidate.startswith(b"\xff\xd8") and candidate.endswith(b"\xff\xd9") and len(candidate) <= MAX_FRAME_BYTES:
            return candidate
    raise ValueError("Could not encode an extracted frame within the 100 KB Site limit")


def _selected_seconds(evidence_path: Path, duration: float) -> list[float]:
    selected: list[float] = []
    try:
        lines = evidence_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return selected
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells:
            continue
        try:
            seconds = float(cells[0])
        except ValueError:
            continue
        if math.isfinite(seconds) and 0 <= seconds <= duration and seconds not in selected:
            selected.append(seconds)
    return sorted(selected)[:MAX_FRAME_COUNT]


def _extract_timestamped_jpeg(video_path: Path, timestamp: float, output_dir: Path, index: int) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to extract timestamped JPEG frames")
    output = output_dir / f"frame_{index:02d}_{timestamp:.3f}.jpg"
    subprocess.run(
        [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(video_path), "-ss", f"{timestamp:.6f}",
         "-frames:v", "1", "-vf", "scale=512:-2:force_original_aspect_ratio=decrease", "-q:v", "3", str(output)],
        check=True, capture_output=True, timeout=20,
    )
    if not output.is_file() or output.is_symlink():
        raise ValueError("ffmpeg did not produce a timestamped JPEG")
    return output


def _vision_12_contract(module: Any, video_id: str, video_path: Path, output_dir: Path, duration: float) -> dict[str, Any]:
    """Register a local file in an isolated registry and map 1.2 artifacts.

    Vision 1.2 returns a timestamp-labelled contact sheet and Markdown report,
    not a frame dictionary. The sheet is the first JPEG block; individual
    timestamps listed in the report are re-extracted as bounded JPEG blocks.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    prior_root, prior_registry = module.ROOT, module.REGISTRY
    job_root = video_path.parent.parent.resolve()
    if job_root not in video_path.resolve().parents:
        raise ValueError("resolved video path is outside its job directory")
    registry_path = job_root / "video_registry.json"
    registry_path.write_text("{}", encoding="utf-8")
    # Keep registry entries and the module's lock file inside this job. The
    # adapter is serialized because the release stores ROOT/REGISTRY as module
    # globals; restore them even if frame analysis fails.
    with _VIDEO_ANALYSIS_LOCK:
        module.ROOT = job_root
        module.REGISTRY = registry_path
        try:
            module.register(video_id, video_path)
            sheet, evidence = module.analyze_video(video_id, output_dir / "analysis", speech_mode="off")
        finally:
            module.ROOT, module.REGISTRY = prior_root, prior_registry

    analysis_root = (output_dir / "analysis").resolve()
    sheet_path = Path(sheet)
    evidence_path = Path(evidence)
    for candidate in (sheet_path, evidence_path):
        if candidate.is_symlink():
            raise ValueError("video_analysis returned a symlinked artifact")
        resolved = candidate.resolve()
        if analysis_root not in resolved.parents or not resolved.is_file():
            raise ValueError("video_analysis returned an artifact outside its job directory")
    if sheet_path.suffix.lower() not in {".jpg", ".jpeg"}:
        raise ValueError("video_analysis did not return a JPEG contact sheet")

    selected_times = _selected_seconds(evidence_path, duration)
    frames: list[dict[str, Any]] = []
    try:
        sheet_bytes = _shrink_jpeg(sheet_path, output_dir, max_width=1024)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("video_analysis contact sheet is not a deliverable JPEG") from exc
    # Anchor the composite image to its earliest tile, rather than assuming
    # every video selector includes a frame at exactly t=0.
    sheet_timestamp = selected_times[0] if selected_times else 0.0
    frames.append({"timestamp_seconds": sheet_timestamp, "data_base64": base64.b64encode(sheet_bytes).decode("ascii")})

    # The contact sheet already contains every selected timestamp. Add up to
    # five individual stills for clearer model inspection, skipping its first
    # tile to avoid duplicating the same timestamp.
    for index, timestamp in enumerate(selected_times, start=1):
        if timestamp == sheet_timestamp or len(frames) >= MAX_FRAME_COUNT:
            continue
        try:
            frame_path = _extract_timestamped_jpeg(video_path, timestamp, output_dir, index)
            image_bytes = _shrink_jpeg(frame_path, output_dir)
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        frames.append({"timestamp_seconds": timestamp, "data_base64": base64.b64encode(image_bytes).decode("ascii")})

    frames.sort(key=lambda frame: frame["timestamp_seconds"])
    transcript_segments = transcribe_video(video_path, output_dir, duration)
    result = {"duration_seconds": float(duration), "transcript_segments": transcript_segments, "frames": frames}
    while len(json.dumps(result, separators=(",", ":")).encode("utf-8")) > MAX_RESULT_JSON_BYTES and len(result["frames"]) > 1:
        result["frames"].pop()
    if len(json.dumps(result, separators=(",", ":")).encode("utf-8")) > MAX_RESULT_JSON_BYTES:
        raise ValueError("normalized video evidence exceeds the D1 result size budget")
    return result


def _probe_duration(path: Path) -> float:
    probe = shutil.which("ffprobe")
    if not probe:
        raise RuntimeError("ffprobe is required by pipeline.py")
    result = subprocess.run(
        [probe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True, timeout=15,
    )
    try:
        duration = float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("download has no valid media duration") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("download has no finite positive media duration")
    return duration


def process_video_id(video_id: str) -> dict[str, Any]:
    """Ingest a numeric TikTok ID through Vision 1.2, then analyze the clip."""
    if not isinstance(video_id, str) or not video_id.isdigit() or not 8 <= len(video_id) <= 25:
        raise ValueError("video_id must contain 8–25 digits")
    engine_root_value = os.environ.get("VISION_VIDEO_ANALYSIS_ROOT", "").strip()
    if not engine_root_value:
        raise RuntimeError("VISION_VIDEO_ANALYSIS_ROOT must point to the Vision 1.2 release directory")
    analysis_module = _load_video_analysis(Path(engine_root_value))
    from delivery_video import prepare_video

    with tempfile.TemporaryDirectory(prefix="vision-job-") as temp:
        job_dir = Path(temp).resolve()
        video_path = _ingest_with_vision_release(analysis_module, video_id, job_dir)
        if video_path.stat().st_size > MAX_VIDEO_BYTES:
            raise ValueError("download exceeds the 30 MB limit")
        duration = _probe_duration(video_path)
        prepared = prepare_video(video_path, video_path.parent, duration, max_bytes=MAX_VIDEO_BYTES)
        if prepared != video_path:
            duration = _probe_duration(prepared)

        if os.getenv("VISION_TIMELINE_ENABLED") == "1" and duration <= 90:
            from .timeline_adapter import analyze
            return analyze(prepared, job_dir / "evidence", duration)
        return _vision_12_contract(analysis_module, video_id, prepared, job_dir / "evidence", duration)
