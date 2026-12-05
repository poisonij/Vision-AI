"""Run the staged Rufus adapter against local media without a Site client."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

RELEASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("poller_root", type=Path, help="Directory containing rufus_poller")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="rufus-preflight-") as directory:
        scratch = Path(directory)
        package = scratch / "rufus_poller"
        package.mkdir()
        source = args.poller_root.resolve() / "rufus_poller"
        for name in ("__init__.py", "pipeline_adapter.py", "worker.py"):
            shutil.copyfile(source / name, package / name)
        shutil.copyfile(RELEASE / "speech_transcription.py", package / "speech_transcription.py")
        subprocess.run(["patch", "--batch", "--forward", "-p1", "-i",
                        str(RELEASE / "rufus-full-duration.patch")], cwd=scratch, check=True)
        sys.path.insert(0, str(scratch))
        from rufus_poller import pipeline_adapter, worker

        def ingest_fixture(module, video_id, job_dir):
            output = job_dir / "ingested" / "ceuta.mp4"
            output.parent.mkdir()
            shutil.copyfile(RELEASE / "tiktok-test.mp4", output)
            return output

        with patch.dict("os.environ", {"VISION_VIDEO_ANALYSIS_ROOT": str(RELEASE)}):
            with patch.object(pipeline_adapter, "_ingest_with_vision_release", ingest_fixture):
                result = worker.normalize_result(pipeline_adapter.process_video_id("7669493524638764310"))

        duration = result["duration_seconds"]
        stamps = [frame["timestamp_seconds"] for frame in result["frames"]]
        speech_stamps = [segment["start_seconds"] for segment in result["transcript_segments"]]
        if not 61.20 <= duration <= 61.22 or max(stamps, default=0) < 61 or max(speech_stamps, default=0) < 57:
            raise RuntimeError("Full-duration frame or speech evidence was lost")
        print(json.dumps({
            "speech_helper": "staged Whisper.cpp",
            "duration_seconds": duration,
            "frame_timestamps": stamps,
            "segment_count": len(speech_stamps),
            "last_segment_start": max(speech_stamps),
        }, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Imported service helpers can include sensitive diagnostics in exceptions.
        sys.exit(f"Preflight failed ({type(error).__name__})")
