import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from requests.exceptions import ChunkedEncodingError, HTTPError

from vietocr.tool import utils


class DownloadWeightsTests(unittest.TestCase):
    URL = "https://example.invalid/model.pth"
    PAYLOAD = b"a" * 8192 + b"b" * 8192 + b"c" * 1500

    def setUp(self):
        # Use a private cache, never an existing user checkpoint.
        self.cache = tempfile.TemporaryDirectory()
        self.addCleanup(self.cache.cleanup)
        self.path = Path(self.cache.name) / "model.pth"
        temp_patch = patch.object(utils.tempfile, "gettempdir", return_value=self.cache.name)
        temp_patch.start()
        self.addCleanup(temp_patch.stop)

    @staticmethod
    def response(chunks):
        response = Mock()
        response.raise_for_status.return_value = None
        response.iter_content.return_value = chunks
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def complete(self):
        return self.response(iter((self.PAYLOAD[:8192], self.PAYLOAD[8192:16384],
                                   self.PAYLOAD[16384:])))

    def test_interrupted_download_can_be_retried(self):
        def interrupted():
            yield self.PAYLOAD[:8192]
            raise ChunkedEncodingError("fixture: interrupted stream")

        with patch.object(utils.requests, "get", side_effect=[
            self.response(interrupted()), self.complete()
        ]) as get:
            with self.assertRaises(ChunkedEncodingError):
                utils.download_weights(self.URL)
            # A reader must not mistake an incomplete file for a cache hit.
            self.assertFalse(self.path.exists())
            self.assertEqual(list(Path(self.cache.name).iterdir()), [])

            result = utils.download_weights(self.URL)
            self.assertEqual(Path(result).read_bytes(), self.PAYLOAD)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(list(Path(self.cache.name).iterdir()), [self.path])

    def test_second_reader_does_not_see_incomplete_cache(self):
        first_chunk_written = threading.Event()
        resume = threading.Event()

        def paused():
            yield self.PAYLOAD[:8192]
            # The caller has returned from f.write() before iterating again.
            first_chunk_written.set()
            if not resume.wait(timeout=10):
                raise RuntimeError("fixture: timed out waiting for second reader")
            yield self.PAYLOAD[8192:16384]
            yield self.PAYLOAD[16384:]

        with patch.object(utils.requests, "get", side_effect=[
            self.response(paused()), self.complete()
        ]) as get:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(utils.download_weights, self.URL)
                try:
                    self.assertTrue(first_chunk_written.wait(timeout=5))
                    second = pool.submit(utils.download_weights, self.URL)
                    second_path = Path(second.result(timeout=5))
                    observed = second_path.read_bytes()
                finally:
                    resume.set()
                self.assertEqual(Path(first.result(timeout=5)), self.path)

            self.assertEqual(observed, self.PAYLOAD)
            self.assertEqual(second_path, self.path)
            self.assertEqual(self.path.read_bytes(), self.PAYLOAD)
            self.assertEqual(get.call_count, 2)
            self.assertEqual(list(Path(self.cache.name).iterdir()), [self.path])

    def test_completed_cache_and_local_paths_remain_unchanged(self):
        with patch.object(utils.requests, "get", return_value=self.complete()) as get:
            self.assertEqual(Path(utils.download_weights(self.URL)), self.path)
            self.assertEqual(self.path.read_bytes(), self.PAYLOAD)
            self.assertEqual(Path(utils.download_weights(self.URL)), self.path)
            self.assertEqual(utils.download_weights("models/local.pth"), "models/local.pth")
            get.assert_called_once_with(self.URL, stream=True)

    def test_http_error_does_not_leave_cache_file(self):
        failed = self.response(iter(()))
        failed.raise_for_status.side_effect = HTTPError("fixture: HTTP 503")
        with patch.object(utils.requests, "get", return_value=failed):
            with self.assertRaises(HTTPError):
                utils.download_weights(self.URL)

        self.assertEqual(list(Path(self.cache.name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
