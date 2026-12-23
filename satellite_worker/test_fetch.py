"""Offline tests of the EUMETSAT streaming boundary; no credentials needed."""
import io
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import requests
from urllib3.exceptions import ProtocolError

import fetch


PAYLOAD = b"abcdefghijklmnopqrstuvwxyz"


class Stream(io.BytesIO):
    def __init__(self, data, *, status=200, headers=None, fail_after=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(data))}
        self.fail_after = fail_after

    def read(self, n=-1):
        if self.fail_after is not None and self.tell() >= self.fail_after:
            raise ProtocolError("Connection broken: IncompleteRead")
        return super().read(n)


class Product:
    entries = ["nested/scene.nat"]

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    @contextmanager
    def open(self, **kwargs):
        self.calls.append(kwargs)
        stream = next(self.responses)
        if isinstance(stream, Exception):
            raise stream
        with stream:
            yield stream


def resumed(offset=5):
    return Stream(PAYLOAD[offset:], status=206, headers={
        "Content-Range": f"bytes {offset}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}",
        "Content-Length": str(len(PAYLOAD) - offset),
    })


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.chunk = patch.object(fetch, "DOWNLOAD_CHUNK_BYTES", 5)
        self.chunk.start()
        self.addCleanup(self.chunk.stop)
        self.sleep = patch.object(fetch.time, "sleep")
        self.sleep.start()
        self.addCleanup(self.sleep.stop)

    def broken(self):
        return Stream(PAYLOAD, fail_after=5)

    def check(self, product, expected=PAYLOAD):
        result = fetch.download_native(product, self.root)
        self.assertEqual(result.read_bytes(), expected)
        self.assertEqual(list(self.root.glob("*.part")), [])
        self.assertEqual(result.name, "scene.nat")

    def test_success(self):
        product = Product(Stream(PAYLOAD))
        self.check(product)
        self.assertEqual(len(product.calls), 1)

    def test_incomplete_read_resumes_at_last_written_byte(self):
        product = Product(self.broken(), resumed())
        self.check(product)
        self.assertEqual(product.calls[1]["chunk"], (5, len(PAYLOAD)))

    def test_range_ignored_restarts_without_duplicate_bytes(self):
        product = Product(self.broken(), Stream(PAYLOAD))
        self.check(product)
        self.assertIn("chunk", product.calls[1])

    def test_wrong_content_range_forces_fresh_download(self):
        product = Product(self.broken(), resumed(10), Stream(PAYLOAD))
        self.check(product)
        self.assertNotIn("chunk", product.calls[2])

    def test_silent_short_read_retries(self):
        truncated = Stream(PAYLOAD[:5], headers={"Content-Length": str(len(PAYLOAD))})
        product = Product(truncated, resumed())
        self.check(product)
        self.assertEqual(product.calls[1]["chunk"], (5, len(PAYLOAD)))

    def test_range_rejection_restarts(self):
        response = requests.Response()
        response.status_code = 416
        err = requests.HTTPError(response=response)
        product = Product(self.broken(), err, Stream(PAYLOAD))
        self.check(product)
        self.assertNotIn("chunk", product.calls[2])

    def test_auth_error_does_not_retry(self):
        response = requests.Response()
        response.status_code = 403
        product = Product(requests.HTTPError(response=response))
        with self.assertRaises(requests.HTTPError):
            fetch.download_native(product, self.root)
        self.assertEqual(len(product.calls), 1)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_exhausted_transport_errors_leave_no_partial_scene(self):
        product = Product(self.broken(), Stream(PAYLOAD[5:], status=206, headers={
            "Content-Range": f"bytes 5-{len(PAYLOAD) - 1}/{len(PAYLOAD)}",
        }, fail_after=0), ProtocolError("broken again"))
        with self.assertRaises(ProtocolError):
            fetch.download_native(product, self.root)
        self.assertEqual(len(product.calls), 3)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_zip_fallback(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("nested/scene.nat", PAYLOAD)
        product = Product(Stream(archive.getvalue()))
        product.entries = []
        self.check(product)
        self.assertEqual(list(self.root.iterdir()), [self.root / "scene.nat"])


if __name__ == "__main__":
    unittest.main()
