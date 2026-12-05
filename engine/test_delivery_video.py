"""Exercise the delivery budget with the full Ceuta source."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from contact_sheet import create_sheet
from delivery_video import prepare_video

SOURCE = Path(__file__).with_name("tiktok-test.mp4")


def probe(path):
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path),
    ], check=True, capture_output=True, timeout=15)
    return json.loads(result.stdout)


def audio_digest(path):
    return subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-c:a", "pcm_s16le", "-f", "hash", "-",
    ], timeout=20)


class DeliveryVideoTests(unittest.TestCase):
    def test_full_ceuta_under_production_cap_and_forced_reencode(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            original = probe(SOURCE)
            duration = float(original["format"]["duration"])
            self.assertEqual(prepare_video(SOURCE, work, duration), SOURCE)
            # A smaller budget forces encoding of the same high-motion source.
            budget = 8_000_000
            self.assertGreater(SOURCE.stat().st_size, budget)
            output = prepare_video(SOURCE, work, duration, max_bytes=budget)
            self.assertLessEqual(output.stat().st_size, budget)
            self.assertAlmostEqual(float(probe(output)["format"]["duration"]), duration, delta=0.05)
            self.assertEqual(audio_digest(output), audio_digest(SOURCE))
            report = create_sheet(output, work / "contact.jpg", adaptive=True)
            self.assertEqual(len(report["selected_pts"]), 6)
            self.assertGreater(float(report["selected_seconds"][-1]), 61)
            print(f"Ceuta: {SOURCE.stat().st_size:,} → {output.stat().st_size:,} bytes; "
                  f"{duration:.6f} s; final JPEG tile at {report['selected_seconds'][-1]} s")
