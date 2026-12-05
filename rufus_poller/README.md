# Rufus outbound poller

This is the engine-side connector for the existing owner-private Vision Site. It is an outbound HTTPS client; it adds no hostname, listener, tunnel, plugin, or public route. It claims jobs containing only a numeric TikTok video ID, calls a local processor adapter, and posts bounded JPEG frames plus optional transcript segments back to the existing Site.

## Adapter for Vision 1.2 `video_analysis.py`

`pipeline_adapter.py` calls Vision 1.2's existing local-file API. It registers the resolver's bounded local file in a per-job registry, calls `analyze_video(video_id, output, speech_mode="off")`, and maps the returned `contact-sheet.jpg` plus up to five timestamped stills into native JPEG evidence. The timestamps come from the release's `evidence.md` selection table. Registry paths and the release's lock file are isolated to the temporary job and the module globals are restored afterward.

The Site sends only a numeric TikTok video ID. The adapter builds the canonical HTTPS URL itself (`https://www.tiktok.com/@_/video/<id>`) and calls the release's existing `ingest(video_id, url, probe_only=False)` function. The release enforces its own provider allowlist, yt-dlp options, size and duration bounds. The job's video registry, lock, download and analysis artifacts stay inside a temporary directory; they are removed when the call completes. The adapter never accepts a user URL or uses login cookies.

Enable public TikTok downloads explicitly with `VISION_TIKTOK_INGEST_ENABLED=1` in Rufus's protected service environment. Without this setting, processing fails closed. This is a service-level consent gate corresponding to the Vision CLI's explicit `--authorized` confirmation. Set `VISION_VIDEO_ANALYSIS_ROOT` to the Rufus release directory containing `video_analysis.py` (for the recovered server tree: `/path/to/Vision-AI/engine`) and `VISION_PROCESSOR=rufus_poller.pipeline_adapter:process_video_id`. No separate video resolver is required.

The adapter probes the resolved local file and trims clips longer than 45 seconds before calling `video_analysis`: it tries stream-copy first, probes the result, then re-encodes a 44.9-second slice if keyframe boundaries leave it over the limit. It probes the final file again and rejects invalid or non-finite durations. It sends the contact sheet and timestamped JPEG stills (up to six images total), skipping individual failed stills. Normalized JSON is capped at 900,000 bytes, below the Site/D1 result budget. The initial adapter call sets `speech_mode="off"`, so no transcript is claimed; speech recognition requires a separate, already-installed model integration.

## Rufus configuration

Install this directory and the adapter as code on Rufus. Set these in the Rufus service's protected environment, not in source control or chat:

- `OAI_SITES_AUTHORIZATION`: the existing Site service authorization, with or without a `Bearer ` prefix.
- `VISION_ENGINE_TOKEN`: the separate Vision engine secret already provisioned in the Site environment.
- `VISION_PROCESSOR`: set to `rufus_poller.pipeline_adapter:process_video_id`.
- `VISION_VIDEO_ANALYSIS_ROOT`: directory containing the trusted Vision 1.2 `video_analysis.py` and its sibling modules.
- `VISION_TIKTOK_INGEST_ENABLED`: set to `1` only when the Rufus administrator enables public TikTok downloads for user-initiated `analyze_tiktok` calls.
- Optional: `VISION_SITE_URL` (defaults to the existing Site origin), `VISION_ENGINE_POLL_INTERVAL_SECONDS` (default 2), `VISION_ENGINE_REQUEST_TIMEOUT_SECONDS` (default 20).

Run `python -m rufus_poller.worker`. The client rejects a different Site hostname, requires HTTPS, and refuses redirects so credentials cannot be forwarded elsewhere. It logs error categories only, never request headers, credentials, video URLs, or job results.

The Site authorization value and engine token need to be delivered to Rufus through the administrator's approved secret-management channel. Do not paste them into tickets, repository files, or ChatGPT.

## Verification

Run `python -m unittest rufus_poller.test_worker rufus_poller.test_pipeline_adapter`. These tests use a fake Site, resolver, and Vision 1.2 API module. They verify registration isolation, contact-sheet/timestamped-still mapping, and contract bounds; they are not a live TikTok download or ChatGPT image-delivery test.
