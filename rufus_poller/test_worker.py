import base64
import json
import unittest
from io import BytesIO

from rufus_poller.worker import Config, Poller, SiteClient, normalize_result


JPEG = b"\xff\xd8fixture-jpeg\xff\xd9"
VIDEO_ID = "6718335390845095173"
JOB_ID = "00000000-0000-4000-8000-000000000001"


class FakeResponse:
    status = 200

    def __init__(self, value):
        self.body = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, limit):
        return self.body[:limit]


class FakeOpener:
    def __init__(self, job=None):
        self.job = job
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        path = request.full_url.rsplit("/", 1)[-1]
        payload = json.loads(request.data)
        assert request.headers["Oai-sites-authorization"] == "Bearer site-service"
        assert request.headers["Authorization"] == "Bearer engine-secret"
        assert request.full_url.startswith("https://vision.example.invalid/")
        if path == "next":
            return FakeResponse({"job": self.job})
        assert path == "result"
        return FakeResponse({"accepted": True})


def result():
    return {
        "duration_seconds": 8.0,
        "transcript_segments": [{"start_seconds": 1.25, "text": "spoken phrase"}],
        "frames": [{"timestamp_seconds": 1.0, "data_base64": base64.b64encode(JPEG).decode()}],
    }


class PollerTests(unittest.TestCase):
    def setUp(self):
        self.config = Config("https://vision.example.invalid", "site-service", "engine-secret")

    def test_claim_process_and_submit_contains_only_video_id_and_bounded_evidence(self):
        opener = FakeOpener({"job_id": JOB_ID, "video_id": VIDEO_ID})
        calls = []

        def process(video_id):
            calls.append(video_id)
            return result()

        poller = Poller(self.config, process, SiteClient(self.config, opener))
        self.assertTrue(poller.run_once())
        self.assertEqual(calls, [VIDEO_ID])
        submitted = json.loads(opener.requests[1][0].data)
        self.assertEqual(submitted["status"], "complete")
        self.assertEqual(submitted["result"], normalize_result(result()))
        self.assertEqual(set(submitted), {"job_id", "status", "result"})

    def test_no_job_does_not_call_processor_or_post_result(self):
        opener = FakeOpener(None)
        poller = Poller(self.config, lambda _video_id: self.fail("processor should not run"), SiteClient(self.config, opener))
        self.assertFalse(poller.run_once())
        self.assertEqual(len(opener.requests), 1)

    def test_rejects_invalid_video_id_before_processor(self):
        opener = FakeOpener({"job_id": JOB_ID, "video_id": "https://vision.example.invalid/private"})
        poller = Poller(self.config, lambda _video_id: self.fail("invalid ID must not reach processor"), SiteClient(self.config, opener))
        with self.assertRaises(Exception):
            poller.run_once()
        self.assertEqual(len(opener.requests), 1)

    def test_rejects_oversized_or_non_jpeg_frame(self):
        bad = result()
        bad["frames"][0]["data_base64"] = base64.b64encode(b"not a jpeg").decode()
        with self.assertRaises(ValueError):
            normalize_result(bad)

    def test_rejects_overlong_transcript(self):
        bad = result()
        bad["transcript_segments"] = [{"start_seconds": 0.5, "text": "x" * 4001}]
        with self.assertRaises(ValueError):
            normalize_result(bad)

    def test_rejects_site_redirect_configuration(self):
        from rufus_poller.worker import ConfigurationError
        with self.assertRaises(ConfigurationError):
            Config("https://other.example.invalid", "a", "b")


if __name__ == "__main__":
    unittest.main()
