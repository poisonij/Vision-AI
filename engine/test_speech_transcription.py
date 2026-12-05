from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from speech_transcription import transcribe_video
from transcription import Segment


class WhisperCppSpeechTests(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(TemporaryDirectory()))
        executable = self.work / "whisper-cli"
        executable.touch(mode=0o700)
        self.model = self.work / "ggml-tiny.en.bin"
        self.model.write_bytes(b"model")
        self.settings = {
            "VISION_WHISPER_CPP_EXECUTABLE": str(executable),
            "VISION_WHISPER_CPP_MODEL_FILE": str(self.model),
        }

    def test_late_speech_and_payload_limits(self):
        self.enterContext(patch.dict("os.environ", self.settings, clear=True))
        extract = self.enterContext(patch("audio.extract_audio", return_value=("", Decimal(0), Decimal("61.232438"))))
        speech = [Segment(Decimal(-1), Decimal(0), "outside"),
                  Segment(Decimal("57.12"), Decimal("59.56"), "x" * 510)]
        speech += [Segment(Decimal(60), Decimal(61), "y" * 500)] * 10
        speech += [Segment(Decimal(62), Decimal(63), "outside")]
        recognize = self.enterContext(patch("transcription.transcribe", return_value=(speech, "")))
        output = transcribe_video(self.work / "video.mp4", self.work, 61.207007)
        self.assertEqual(output[0]["start_seconds"], 57.12)
        self.assertEqual(sum(len(row["text"]) for row in output), 4000)
        self.assertTrue(all(len(row["text"]) <= 500 and 0 <= row["start_seconds"] <= 61.207007 for row in output))
        self.assertEqual(recognize.call_args.args[1], self.model)
        self.assertEqual(recognize.call_args.kwargs["executable"], Path(self.settings["VISION_WHISPER_CPP_EXECUTABLE"]))
        self.assertEqual(recognize.call_args.args[3], Decimal("61.232438"))
        extract.assert_called_once()

    def test_segment_count_cap_and_engine_error_message(self):
        self.enterContext(patch.dict("os.environ", self.settings, clear=True))
        self.enterContext(patch("audio.extract_audio", return_value=("", Decimal(0), Decimal(61))))
        recognize = self.enterContext(patch("transcription.transcribe", return_value=(
            [Segment(Decimal(57), Decimal(58), "word")] * 121, "",
        )))
        self.assertEqual(len(transcribe_video(self.work / "video.mp4", self.work, 61.207007)), 120)
        recognize.side_effect = ValueError("sensitive raw transcript")
        with self.assertRaisesRegex(RuntimeError, "^Whisper.cpp speech processing failed$") as raised:
            transcribe_video(self.work / "video.mp4", self.work, 61.207007)
        self.assertTrue(raised.exception.__suppress_context__)

    def test_missing_settings_fail_without_legacy_model_directory(self):
        with patch.dict("os.environ", {"VISION_WHISPER_MODEL_DIR": "/legacy"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "VISION_WHISPER_CPP_EXECUTABLE"):
                transcribe_video(self.work / "video.mp4", self.work, 61.207007)
