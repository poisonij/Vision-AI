import base64
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from rufus_poller import pipeline_adapter


JPEG = b"\xff\xd8pipeline-fixture\xff\xd9"


class PipelineAdapterTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {
            "VISION_VIDEO_ANALYSIS_ROOT": "/fixture/vision-release",
            "VISION_TIKTOK_INGEST_ENABLED": "1",
        })
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def make_video_analysis_module(self, timestamps=(0.0, 1.25, 2.5)):
        module = SimpleNamespace(ROOT=Path("/original/root"), REGISTRY=Path("/original/registry.json"))
        calls = {"registered": [], "analyzed": []}

        def register(video_id, path):
            path = Path(path).resolve(strict=True)
            registry = json.loads(module.REGISTRY.read_text())
            registry[video_id] = str(path.relative_to(module.ROOT)) if path.is_relative_to(module.ROOT) else str(path)
            module.REGISTRY.write_text(json.dumps(registry))
            calls["registered"].append((video_id, path, path.is_file()))

        def analyze_video(video_id, output, *, whisper_model=None, speech_mode="off"):
            registry = json.loads(module.REGISTRY.read_text())
            source = module.ROOT / registry[video_id]
            self.assertTrue(source.is_file())
            self.assertIsNone(whisper_model)
            self.assertEqual(speech_mode, "off")
            calls["analyzed"].append((video_id, source, speech_mode))
            output = Path(output)
            output.mkdir(parents=True)
            job = output / "analysis-job"
            job.mkdir()
            sheet = job / "contact-sheet.jpg"
            sheet.write_bytes(JPEG)
            evidence = job / "evidence.md"
            rows = ["| Decoded seconds | PTS | Selection |", "| --- | --- | --- |"]
            rows.extend(f"| {second} | {int(second * 24)} | Scene change |" for second in timestamps)
            evidence.write_text("\n".join(rows))
            return sheet, evidence

        def ingest(video_id, url, *, probe_only=False):
            self.assertEqual(url, f"https://www.tiktok.com/@_/video/{video_id}")
            self.assertFalse(probe_only)
            source = module.ROOT / "ingested" / f"{video_id}.mp4"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"fixture video")
            register(video_id, source)

        module.register = register
        module.ingest = ingest
        module.analyze_video = analyze_video
        return module, calls

    def test_registers_local_video_and_maps_contact_sheet_and_timestamped_stills(self):
        module, engine_calls = self.make_video_analysis_module()

        def fake_run(command, **_kwargs):
            if command[0] == "/usr/bin/ffprobe":
                return SimpleNamespace(stdout=json.dumps({"format": {"duration": "8"}}))
            Path(command[-1]).write_bytes(JPEG)
            return SimpleNamespace(stdout="")

        with patch.object(pipeline_adapter, "_load_video_analysis", return_value=module), \
             patch.object(pipeline_adapter.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
             patch.object(subprocess_module(), "run", side_effect=fake_run):
            result = pipeline_adapter.process_video_id("6718335390845095173")

        self.assertEqual([entry[0] for entry in engine_calls["registered"]], [
            "6718335390845095173", "6718335390845095173",
        ])
        self.assertEqual([entry[0] for entry in engine_calls["analyzed"]], ["6718335390845095173"])
        self.assertTrue(engine_calls["registered"][0][2])
        self.assertEqual(result["duration_seconds"], 8.0)
        self.assertEqual(result["transcript_segments"], [])
        self.assertEqual([frame["timestamp_seconds"] for frame in result["frames"]], [0.0, 1.25, 2.5])
        self.assertTrue(all(base64.b64decode(frame["data_base64"]) == JPEG for frame in result["frames"]))
        self.assertEqual(module.ROOT, Path("/original/root"))
        self.assertEqual(module.REGISTRY, Path("/original/registry.json"))

    def test_rejects_invalid_id_before_engine_load(self):
        with patch.object(pipeline_adapter, "_load_video_analysis") as loader:
            with self.assertRaises(ValueError):
                pipeline_adapter.process_video_id("https://example.invalid/video")
        loader.assert_not_called()

    def test_tiktok_ingest_fails_closed_without_admin_enable_switch(self):
        module, _ = self.make_video_analysis_module()
        with patch.dict(os.environ, {"VISION_TIKTOK_INGEST_ENABLED": "0"}):
            with tempfile.TemporaryDirectory() as temp:
                with self.assertRaises(PermissionError):
                    pipeline_adapter._ingest_with_vision_release(module, "6718335390845095173", Path(temp))
        self.assertEqual(module.ROOT, Path("/original/root"))
        self.assertEqual(module.REGISTRY, Path("/original/registry.json"))

    def test_rejects_video_analysis_artifact_path_escape(self):
        module, _ = self.make_video_analysis_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "clip.mp4"
            video.write_bytes(b"fixture video")
            output = root / "out"
            outside = root / "outside.jpg"
            outside.write_bytes(JPEG)
            original_analyze = module.analyze_video

            def escaped_analyze(video_id, out, **kwargs):
                _, evidence = original_analyze(video_id, out, **kwargs)
                return outside, evidence

            module.analyze_video = escaped_analyze
            with self.assertRaises(ValueError):
                pipeline_adapter._vision_12_contract(module, "6718335390845095173", video, output, 8.0)

    def test_preserves_full_length_trims_full_download_before_calling_vision_analysis(self):
        calls = []
        module, engine_calls = self.make_video_analysis_module((0.0, 1.0))

        original_ingest = module.ingest

        def ingest_long(video_id, url, *, probe_only=False):
            module.ingest = original_ingest
            source = module.ROOT / "ingested" / f"{video_id}.mp4"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"full clip")
            # This is a fixture for the release's register-after-download behavior.
            module.register(video_id, source)

        def fake_run(command, **_kwargs):
            calls.append(command)
            if command[0] == "/usr/bin/ffprobe":
                duration = "68.96" if command[-1].endswith(".mp4") and "clip_45s" not in command[-1] else "45.0"
                return SimpleNamespace(stdout=json.dumps({"format": {"duration": duration}}))
            Path(command[-1]).write_bytes(JPEG if command[-1].endswith(".jpg") else b"trimmed clip")
            return SimpleNamespace(stdout="")

        module.ingest = ingest_long
        with patch.object(pipeline_adapter, "_load_video_analysis", return_value=module), \
             patch.object(pipeline_adapter.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
             patch.object(subprocess, "run", side_effect=fake_run):
            result = pipeline_adapter.process_video_id("6718335390845095173")

        self.assertEqual(result["duration_seconds"], 68.96)
        self.assertFalse(any("libx264" in c for c in calls))
        self.assertFalse(any("-t" in c for c in calls
                             if str(c[-1]).endswith(".mp4")))

    def test_preserves_full_length_reencodes_when_stream_copy_remains_over_45_seconds(self):
        calls = []
        module, engine_calls = self.make_video_analysis_module((0.0, 1.0))

        def ingest_long(video_id, url, *, probe_only=False):
            source = module.ROOT / "ingested" / f"{video_id}.mp4"
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(b"full clip")
            module.register(video_id, source)

        module.ingest = ingest_long

        def fake_run(command, **_kwargs):
            calls.append(command)
            if command[0] == "/usr/bin/ffprobe":
                duration = "68.96" if command[-1].endswith(".mp4") and "clip_45s" not in command[-1] else "46.0" if command[-1].endswith("clip_45s.mp4") else "44.9"
                return SimpleNamespace(stdout=json.dumps({"format": {"duration": duration}}))
            Path(command[-1]).write_bytes(JPEG if command[-1].endswith(".jpg") else b"trimmed clip")
            return SimpleNamespace(stdout="")

        with patch.object(pipeline_adapter, "_load_video_analysis", return_value=module), \
             patch.object(pipeline_adapter.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
             patch.object(subprocess, "run", side_effect=fake_run):
            result = pipeline_adapter.process_video_id("6718335390845095173")

        self.assertEqual(result["duration_seconds"], 68.96)
        self.assertFalse(any("libx264" in c for c in calls))
        self.assertFalse(any("-t" in c for c in calls
                             if str(c[-1]).endswith(".mp4")))

    def test_bad_timestamped_still_is_skipped_when_sheet_is_valid(self):
        module, _ = self.make_video_analysis_module()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "clip.mp4"
            video.write_bytes(b"fixture video")
            output = root / "out"

            def extract(_video_path, timestamp, output_dir, index):
                if timestamp == 1.25:
                    raise OSError("fixture frame decode failure")
                path = output_dir / f"frame_{index:02d}.jpg"
                path.write_bytes(JPEG)
                return path

            with patch.object(pipeline_adapter, "_extract_timestamped_jpeg", side_effect=extract):
                result = pipeline_adapter._vision_12_contract(module, "6718335390845095173", video, output, 8.0)
        self.assertEqual([frame["timestamp_seconds"] for frame in result["frames"]], [0.0, 2.5])

    def test_caps_serialized_result_size_by_dropping_late_frames(self):
        module, _ = self.make_video_analysis_module((0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
        jpeg = b"\xff\xd8" + b"x" * 99_996 + b"\xff\xd9"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            video = root / "clip.mp4"
            video.write_bytes(b"fixture video")
            out = root / "out"

            def extract(_video_path, timestamp, output_dir, index):
                path = output_dir / f"frame_{index:02d}_{timestamp:.3f}.jpg"
                path.write_bytes(jpeg)
                return path

            with patch.object(pipeline_adapter, "_extract_timestamped_jpeg", side_effect=extract), \
                 patch.object(pipeline_adapter, "MAX_RESULT_JSON_BYTES", 300_000):
                result = pipeline_adapter._vision_12_contract(module, "6718335390845095173", video, out, 8.0)
        serialized_size = len(json.dumps(result, separators=(",", ":")).encode("utf-8"))
        self.assertLessEqual(serialized_size, 300_000)
        self.assertLess(len(result["frames"]), 6)


def subprocess_module():
    import subprocess
    return subprocess


if __name__ == "__main__":
    unittest.main()
