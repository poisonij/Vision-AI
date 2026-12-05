"""Poll Vision's owner-private MCP Site and submit bounded video evidence.

The worker makes outbound HTTPS requests only. It passes a numeric TikTok ID
to a configured processor adapter; URLs supplied by ChatGPT never reach it.
Credentials are read from the process environment and are never logged.
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import re
import signal
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

SITE_HOST = "vision.example.invalid"
MAX_RESULT_BYTES = 950_000
MAX_FRAME_BYTES = 100_000
MAX_TRANSCRIPT_CHARS = 4_000
MAX_FRAMES = 6


class ConfigurationError(RuntimeError):
    pass


class SiteRequestError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    """Never forward private bearer headers to a redirected host."""

    def redirect_request(self, req: Request, fp: Any, code: int, msg: str,
                         headers: Any, newurl: str) -> None:
        return None


@dataclass(frozen=True)
class Config:
    site_url: str
    site_authorization: str
    engine_token: str
    poll_interval: float = 2.0
    request_timeout: float = 20.0

    def __post_init__(self) -> None:
        parsed = urlsplit(self.site_url)
        if (parsed.scheme != "https" or parsed.hostname != SITE_HOST or parsed.port not in (None, 443)
                or parsed.username or parsed.password or parsed.path not in ("", "/")
                or parsed.query or parsed.fragment):
            raise ConfigurationError("Site URL must be the existing private Vision HTTPS origin")
        if not self.site_authorization or not self.engine_token:
            raise ConfigurationError("Site authorization and Vision engine token are required")
        if not 0.25 <= self.poll_interval <= 10 or not 2 <= self.request_timeout <= 60:
            raise ConfigurationError("Poll interval or request timeout is outside its safe bounds")

    @classmethod
    def from_env(cls) -> "Config":
        site_url = os.environ.get("VISION_SITE_URL", f"https://{SITE_HOST}").rstrip("/")
        site_auth = os.environ.get("OAI_SITES_AUTHORIZATION", "").strip()
        engine_token = os.environ.get("VISION_ENGINE_TOKEN", "").strip()
        if not site_auth or not engine_token:
            raise ConfigurationError("Set OAI_SITES_AUTHORIZATION and VISION_ENGINE_TOKEN in Rufus's secret environment")
        try:
            interval = float(os.environ.get("VISION_ENGINE_POLL_INTERVAL_SECONDS", "2"))
            timeout = float(os.environ.get("VISION_ENGINE_REQUEST_TIMEOUT_SECONDS", "20"))
        except ValueError as exc:
            raise ConfigurationError("Poll interval and timeout must be numbers") from exc
        if not 0.25 <= interval <= 10 or not 2 <= timeout <= 60:
            raise ConfigurationError("Poll interval must be 0.25–10 seconds and request timeout 2–60 seconds")
        return cls(site_url, site_auth, engine_token, interval, timeout)


def _header_bearer(value: str) -> str:
    return value if value.lower().startswith("bearer ") else f"Bearer {value}"


class SiteClient:
    def __init__(self, config: Config, opener: Any | None = None):
        self.config = config
        # Redirects are disabled so neither Sites nor engine credentials can
        # escape the existing Site origin if its response ever redirects.
        self.opener = opener or build_opener(NoRedirect())

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = Request(
            self.config.site_url + path,
            data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
            method="POST",
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "OAI-Sites-Authorization": _header_bearer(self.config.site_authorization),
                "Authorization": _header_bearer(self.config.engine_token),
            },
        )
        try:
            with self.opener.open(request, timeout=self.config.request_timeout) as response:
                raw = response.read(1_100_001)
                if len(raw) > 1_100_000:
                    raise SiteRequestError("Site response exceeded the response limit")
                if response.status < 200 or response.status >= 300:
                    raise SiteRequestError(f"Site returned HTTP {response.status}")
        except HTTPError as exc:
            result = payload.get("result", {})
            print(json.dumps({
                "event": "site_http_error",
                "endpoint": path,
                "http_status": exc.code,
                "payload_bytes": len(json.dumps(
                    payload, separators=(",", ":")
                ).encode("utf-8")),
                "duration": result.get("duration_seconds"),
                "frames": len(result.get("frames", [])),
                "segments": len(result.get("transcript_segments", []))
            }), file=sys.stderr, flush=True)
            # Do not include URL, headers, body, or exception repr: these can
            # contain sensitive routing or authentication details.
            raise SiteRequestError(f"Site returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError) as exc:
            raise SiteRequestError(f"Site request failed ({type(exc).__name__})") from None
        try:
            result = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise SiteRequestError("Site returned invalid JSON") from None
        if not isinstance(result, dict):
            raise SiteRequestError("Site returned an invalid response")
        return result

    def claim(self) -> dict[str, str] | None:
        response = self._post("/engine/next", {})
        job = response.get("job")
        if job is None:
            return None
        if (not isinstance(job, dict) or set(job) != {"job_id", "video_id"}
                or not isinstance(job.get("job_id"), str)
                or not re.fullmatch(r"[0-9a-f-]{36}", job["job_id"], re.I)
                or not isinstance(job.get("video_id"), str)
                or not re.fullmatch(r"\d{8,25}", job["video_id"])):
            raise SiteRequestError("Site returned an invalid job; no processor was called")
        return {"job_id": job["job_id"], "video_id": job["video_id"]}

    def submit_success(self, job_id: str, result: dict[str, Any]) -> None:
        self._post("/engine/result", {"job_id": job_id, "status": "complete", "result": result})

    def submit_failure(self, job_id: str, code: str) -> None:
        allowed = {"engine_failure", "unsupported_video", "video_unavailable", "download_denied", "processing_timeout"}
        if code not in allowed:
            code = "engine_failure"
        self._post("/engine/result", {"job_id": job_id, "status": "failed", "error_code": code})


def _normalize_base_result(value: Any) -> dict[str, Any]:
    """Enforce the exact bounded contract expected by the Site Worker."""
    if not isinstance(value, dict):
        raise ValueError("processor must return a JSON object")
    duration = value.get("duration_seconds")
    frames_in = value.get("frames")
    transcript_in = value.get("transcript_segments", [])
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration <= 120:
        raise ValueError("duration must be between 0 and 120 seconds")
    if not isinstance(frames_in, list) or not 1 <= len(frames_in) <= MAX_FRAMES:
        raise ValueError("processor must return one to six frames")
    if not isinstance(transcript_in, list) or len(transcript_in) > 120:
        raise ValueError("invalid transcript segments")
    transcript: list[dict[str, Any]] = []
    transcript_chars = 0
    for segment in transcript_in:
        if not isinstance(segment, dict):
            raise ValueError("invalid transcript segment")
        stamp, phrase = segment.get("start_seconds"), segment.get("text")
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not 0 <= stamp <= duration
                or not isinstance(phrase, str) or not phrase.strip() or len(phrase.strip()) > 500):
            raise ValueError("invalid transcript segment")
        transcript_chars += len(phrase.strip())
        if transcript_chars > MAX_TRANSCRIPT_CHARS:
            raise ValueError("transcript exceeds 4000 characters")
        transcript.append({"start_seconds": float(stamp), "text": phrase.strip()})
    frames: list[dict[str, Any]] = []
    previous = -1.0
    for frame in frames_in:
        if not isinstance(frame, dict):
            raise ValueError("invalid frame")
        stamp, encoded = frame.get("timestamp_seconds"), frame.get("data_base64")
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not previous < stamp <= duration
                or not isinstance(encoded, str) or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded)):
            raise ValueError("frame timestamp or JPEG data is invalid")
        try:
            image = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError("frame is not valid base64") from exc
        if (len(image) < 4 or len(image) > MAX_FRAME_BYTES
                or not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9")):
            raise ValueError("frames must be JPEG images no larger than 100 KB")
        previous = float(stamp)
        frames.append({"timestamp_seconds": previous, "data_base64": encoded})
    normalized = {"duration_seconds": float(duration), "transcript_segments": transcript, "frames": frames}
    if len(json.dumps(normalized, separators=(",", ":")).encode()) > MAX_RESULT_BYTES:
        raise ValueError("normalized result exceeds Site storage limit")
    return normalized


def normalize_result(value):
    result = _normalize_base_result(value)
    duration = result["duration_seconds"]

    def checked_end(start, end):
        if type(end) not in (int, float) or not start < end <= duration:
            raise ValueError("invalid evidence end time")
        return float(end)

    if "timeline" in value:
        timeline = value["timeline"]
        if not isinstance(timeline, list) or len(timeline) > 100:
            raise ValueError("invalid timeline")
        result["timeline"] = []
        for event in timeline:
            if not isinstance(event, dict) or event.get("type") not in ("visual_change", "audio_activity"):
                raise ValueError("invalid timeline event")
            start = event.get("start_seconds")
            if type(start) not in (int, float) or not 0 <= start < duration:
                raise ValueError("invalid timeline start")
            result["timeline"].append({
                "type": event["type"], "start_seconds": float(start),
                "end_seconds": checked_end(start, event.get("end_seconds")),
            })

    for raw, segment in zip(value.get("transcript_segments", []), result["transcript_segments"], strict=True):
        if "end_seconds" in raw:
            if raw["start_seconds"] != segment["start_seconds"]:
                raise ValueError("unexpected transcript order")
            segment["end_seconds"] = checked_end(segment["start_seconds"], raw["end_seconds"])

    if len(json.dumps(result, separators=(",", ":")).encode()) > min(globals().get("MAX_RESULT_BYTES", 900000), 900000):
        raise ValueError("normalized evidence exceeds result size limit")
    return result


def load_processor(spec: str) -> Callable[[str], dict[str, Any]]:
    """Load `module:function` from Rufus's installed engine adapter package."""
    module_name, separator, function_name = spec.partition(":")
    if not separator or not module_name or not function_name:
        raise ConfigurationError("VISION_PROCESSOR must name an installed module:function adapter")
    function = getattr(importlib.import_module(module_name), function_name, None)
    if not callable(function):
        raise ConfigurationError("VISION_PROCESSOR entrypoint is not callable")
    return function


class Poller:
    def __init__(self, config: Config, processor: Callable[[str], dict[str, Any]], client: SiteClient | None = None):
        self.client = client or SiteClient(config)
        self.processor = processor

    def run_once(self) -> bool:
        job = self.client.claim()
        if job is None:
            return False
        try:
            result = normalize_result(self.processor(job["video_id"]))
            self.client.submit_success(job["job_id"], result)
        except TimeoutError:
            self.client.submit_failure(job["job_id"], "processing_timeout")
        except PermissionError:
            self.client.submit_failure(job["job_id"], "download_denied")
        except FileNotFoundError:
            self.client.submit_failure(job["job_id"], "video_unavailable")
        except ValueError as exc:
            print(f"Video rejected: {exc}", file=sys.stderr, flush=True)
            self.client.submit_failure(job["job_id"], "unsupported_video")
        except SiteRequestError as exc:
            print(f"Vision Site communication failure: {exc}", file=sys.stderr, flush=True)
            raise
        except Exception as exc:
            print(f"Vision job failed ({type(exc).__name__})", file=sys.stderr, flush=True)
            self.client.submit_failure(job["job_id"], "engine_failure")
        return True


def main() -> int:
    try:
        config = Config.from_env()
        processor_spec = os.environ.get("VISION_PROCESSOR", "").strip()
        processor = load_processor(processor_spec)
    except (ConfigurationError, ImportError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    poller = Poller(config, processor)
    stop = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    while not stop:
        try:
            claimed = poller.run_once()
            if not claimed:
                time.sleep(config.poll_interval)
        except SiteRequestError as exc:
            print(str(exc), file=sys.stderr, flush=True)
            time.sleep(min(30.0, max(2.0, config.poll_interval * 2)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
