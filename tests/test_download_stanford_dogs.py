import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from download_stanford_dogs import safe_extract


class SafeExtractTests(unittest.TestCase):
    def make_archive(self, members):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for info, payload in members:
                archive.addfile(info, io.BytesIO(payload) if payload is not None else None)
        buffer.seek(0)
        return tarfile.open(fileobj=buffer, mode="r:")

    def test_extracts_regular_file_inside_destination(self):
        info = tarfile.TarInfo("images/class/dog.jpg")
        payload = b"test-image"
        info.size = len(payload)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            with self.make_archive([(info, payload)]) as archive:
                safe_extract(archive, destination)
            self.assertEqual((destination / "images/class/dog.jpg").read_bytes(), payload)

    def test_rejects_parent_directory_traversal(self):
        info = tarfile.TarInfo("../outside.txt")
        payload = b"not allowed"
        info.size = len(payload)
        with tempfile.TemporaryDirectory() as directory:
            with self.make_archive([(info, payload)]) as archive:
                with self.assertRaisesRegex(RuntimeError, "Unsafe path"):
                    safe_extract(archive, Path(directory))

    def test_rejects_symbolic_links(self):
        info = tarfile.TarInfo("images/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../outside"
        with tempfile.TemporaryDirectory() as directory:
            with self.make_archive([(info, None)]) as archive:
                with self.assertRaisesRegex(RuntimeError, "Unsupported link"):
                    safe_extract(archive, Path(directory))


if __name__ == "__main__":
    unittest.main()
