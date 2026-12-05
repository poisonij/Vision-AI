"""Register authorized videos and produce evidence using decoded frame timestamps."""

import argparse
import fcntl
import hashlib
import http.client
import json
import re
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from urllib.parse import urljoin, urlsplit

from audio import extract_audio
from contact_sheet import create_sheet
from transcription import combined_markdown, transcribe
from speech_profiles import SpeechMode, resolve_profile
from video_geometry import INGEST_EDGE, MAX_DURATION, probe_geometry

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "videos.json"
ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
TIKTOK_SHORT_HOSTS = {"vm.tiktok.com", "vt.tiktok.com"}
TIKTOK_VIDEO_HOSTS = {"tiktok.com", "www.tiktok.com", "m.tiktok.com"}
TIKTOK_VIDEO_PATH = re.compile(r"/@[A-Za-z0-9_.]+/video/[0-9]+/?")


def resolve_tiktok_url(url: str) -> str:
    """Resolve a public TikTok share link without fetching any video data."""
    for _ in range(6):
        target = urlsplit(url)
        host = target.hostname
        if target.scheme != "https" or target.username is not None or target.port is not None:
            raise ValueError("Expected an HTTPS TikTok share or video URL")
        if host in TIKTOK_VIDEO_HOSTS and TIKTOK_VIDEO_PATH.fullmatch(target.path):
            return "https://www.tiktok.com" + target.path.rstrip("/")
        short_path = r"/[A-Za-z0-9_-]+/?" if host in TIKTOK_SHORT_HOSTS else r"/t/[A-Za-z0-9_-]+/?"
        if host not in TIKTOK_SHORT_HOSTS | TIKTOK_VIDEO_HOSTS or not re.fullmatch(short_path, target.path):
            raise ValueError("TikTok share link did not point to a supported video URL")
        connection = http.client.HTTPSConnection(host, timeout=5)
        try:
            connection.request("GET", target.path)
            response = connection.getresponse()
            location = response.getheader("Location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                raise ValueError(f"TikTok did not return a video redirect (HTTP {response.status})")
            url = urljoin(url, location)
        finally:
            connection.close()
    raise ValueError("TikTok share link exceeded the redirect limit")


def registered_id(value: str) -> str:
    if ID_PATTERN.fullmatch(value) is None:
        raise ValueError("Use a lowercase video ID, up to 48 characters")
    return value


def register(video_id: str, path: Path) -> None:
    path = path.resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Expected a local MP4, WebM, MOV, or MKV file")
    registered_id(video_id)
    with (ROOT / ".videos.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        videos = json.loads(REGISTRY.read_text())
        if video_id in videos:
            raise ValueError("Video ID already exists")
        videos[video_id] = str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
        with NamedTemporaryFile("w", dir=ROOT, delete=False) as output:
            pending = Path(output.name)
            try:
                json.dump(videos, output, indent=2)
                output.write("\n")
                output.flush()
                pending.replace(REGISTRY)
            finally:
                pending.unlink(missing_ok=True)


def ingest(video_id: str, url: str, *, probe_only: bool = False) -> None:
    registered_id(video_id)
    target = urlsplit(url)
    host = target.hostname or ""
    allowed = ("youtube.com", "youtu.be", "tiktok.com")
    if (target.scheme != "https" or target.username or target.password or target.port
        or not any(host == domain or host.endswith("." + domain) for domain in allowed)):
        raise ValueError("Use an authorized HTTPS YouTube or TikTok video URL")
    sibling = Path(sys.executable).with_name("yt-dlp")
    executable = str(sibling) if sibling.is_file() else shutil.which("yt-dlp")
    if not executable:
        raise RuntimeError("Optional yt-dlp executable unavailable. Register an authorized local MP4.")
    common = [
        executable, "--ignore-config", "--no-cache-dir", "--no-playlist",
        "--socket-timeout", "10", "--retries", "2", "--extractor-retries", "1",
        "--fragment-retries", "2",
    ]
    if probe_only:
        subprocess.run([*common, "--simulate", "--print", "duration", "--", url],
                       check=True, timeout=30)
        return
    directory = ROOT / "ingested"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as work:
        subprocess.run([
            *common,
            "--max-filesize", "30000000", "--match-filters", f"duration <= {MAX_DURATION}",
            "-f", "b[ext=mp4][protocol=https][width<=720][height<=1280]/b[ext=mp4][protocol=https][width<=1280][height<=720]/b[ext=mp4][protocol=https][width<=1920][height<=1920]",
            "-o", str(Path(work) / "video.mp4"), "--", url,
        ], check=True, timeout=90)
        source = Path(work) / "video.mp4"
        if not source.is_file() or source.stat().st_size > 32 * 1024 * 1024:
            raise RuntimeError("No suitable bounded MP4 was downloaded")
        probe_geometry(source)
        output = directory / f"{video_id}.mp4"
        output.hardlink_to(source)
        try:
            register(video_id, output)
        except Exception:
            output.unlink()
            raise


def analyze_video(
    video_id: str, output: Path, *, whisper_model: Path | None = None,
    speech_mode: SpeechMode = "off"
) -> tuple[Path, Path]:
    video_id = registered_id(video_id)
    videos = json.loads(REGISTRY.read_text())
    if video_id not in videos:
        raise ValueError("Unknown registered video ID")
    video = ROOT / videos[video_id]
    output.mkdir(parents=True, exist_ok=True)
    job = Path(mkdtemp(prefix=f"{video_id}-", dir=output))
    sheet, evidence = job / "contact-sheet.jpg", job / "evidence.md"
    try:
        report = create_sheet(video, sheet, adaptive=True)
        scenes = set(report["selected_scene_pts"])
        rows = "\n".join(
            f"| {seconds} | {pts} | {'Scene change' if pts in scenes else 'Temporal coverage'} |"
            for pts, seconds in zip(report["selected_pts"], report["selected_seconds"])
        )
        wav = job / "audio.wav"
        audio_start, duration = None, Decimal(0)
        try:
            audio_report, audio_start, duration = extract_audio(video, wav)
        except (OSError, subprocess.SubprocessError, ValueError, EOFError) as error:
            audio_report = f"Audio extraction failed ({type(error).__name__})."
        speech = []
        speech_status = "Offline transcription was not requested."
        profile = resolve_profile(ROOT / ".whisper-local", speech_mode) if whisper_model is None else None
        if whisper_model is None and speech_mode != "off" and profile is None:
            speech_status = f"The local {speech_mode} speech profile is unavailable."
        model = whisper_model if whisper_model is not None else (profile.model if profile else None)
        if model is not None:
            if audio_start is None:
                speech_status = "No decoded audio is available for transcription."
            else:
                try:
                    speech, timing = transcribe(
                        wav, model, audio_start, duration,
                        executable=profile.executable if profile else None,
                        language="en" if profile else "auto",
                    )
                    speech_status = f"Whisper.cpp ({model.name}) returned {len(speech)} segments. {timing}"
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError, KeyError, TypeError) as error:
                    reason = str(error) if type(error) in (ValueError, RuntimeError) else type(error).__name__
                    speech_status = f"Offline transcription failed: {reason}."
        observations = []
        notes = ROOT / "observations" / f"{video_id}.json"
        if notes.is_file():
            payload = json.loads(notes.read_text())
            with video.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest == payload["sha256"]:
                observations = payload["observations"]
        (job / "combined.md").write_text(
            combined_markdown(report["selected_seconds"], observations, speech, speech_status)
        )
        width, height = report["source_dimensions"]
        tile_width, tile_height = report["tile_dimensions"]
        evidence.write_text(
            f"# Vision evidence for {video_id}\n\n"
            "[Timestamped contact sheet](contact-sheet.jpg) · [Combined analysis](combined.md)\n\n"
            "| Decoded seconds | PTS | Selection |\n| --- | --- | --- |\n"
            f"{rows}\n\n"
            f"Decoded frames: {report['decoded_frames']}\n\n"
            f"Coded dimensions: {width} × {height}. Sample aspect ratio: {report['source_sar']}. "
            f"Rotation: {report['rotation_degrees']}°. "
            f"Square-pixel tile: {tile_width} × {tile_height}.\n\n"
            f"Wall time: {report['elapsed_seconds']} s\n\n"
            f"Child CPU: {report['ffmpeg_ffprobe_user_seconds']} s user and "
            f"{report['ffmpeg_ffprobe_system_seconds']} s system\n\n"
            f"Peak RSS: {report['max_child_rss_kib']} KiB child and "
            f"{report['process_rss_kib']} KiB Python\n\n"
            f"## Audio\n\n{audio_report}\n\n{speech_status}\n"
        )
    except Exception:
        shutil.rmtree(job)
        raise
    return sheet, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    local = commands.add_parser("register", help="Register an authorized local video")
    local.add_argument("video_id")
    local.add_argument("path", type=Path)
    remote = commands.add_parser("ingest", help="Download an authorized public video")
    remote.add_argument("video_id")
    remote.add_argument("url")
    remote.add_argument("--authorized", action="store_true", required=True)
    remote.add_argument("--probe-only", action="store_true", help="Check metadata access without downloading")
    resolve = commands.add_parser("resolve-tiktok", help="Resolve a TikTok share link to a public video URL")
    resolve.add_argument("url")
    analysis = commands.add_parser("analyze", help="Analyze a registered video ID")
    analysis.add_argument("video_id")
    analysis.add_argument("--output", type=Path, default=ROOT / "evidence")
    analysis.add_argument("--whisper-model", type=Path, help="Run offline Whisper.cpp with this local model")
    analysis.add_argument("--speech-mode", choices=("off", "standard", "accuracy"), default="off")
    args = parser.parse_args()
    try:
        if args.action == "register":
            register(args.video_id, args.path)
        elif args.action == "ingest":
            ingest(args.video_id, args.url, probe_only=args.probe_only)
        elif args.action == "resolve-tiktok":
            print(resolve_tiktok_url(args.url))
        else:
            print(*analyze_video(args.video_id, args.output, whisper_model=args.whisper_model, speech_mode=args.speech_mode), sep="\n")
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, subprocess.SubprocessError) as error:
        parser.exit(1, f"Vision: {error}\n")
