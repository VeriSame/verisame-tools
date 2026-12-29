"""Small, synthetic GGUF comparison tests; no downloads or real model files."""

import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest


CHECKER = pathlib.Path(__file__).resolve().parents[1] / "tools" / "ggufcheck.py"


def gguf_string(text):
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def tiny_gguf(label="sample"):
    # One tensor, two Q4_K blocks: 512 values stored in 288 bytes.
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    header += gguf_string("general.name") + struct.pack("<I", 8)
    header += gguf_string(label)
    header += gguf_string("sample.weight")
    header += struct.pack("<IQIQ", 1, 512, 12, 0)
    header += bytes((-len(header)) % 32)
    payload = bytes(index % 256 for index in range(288))
    return header + payload


class ComparisonChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="verisame-lesson07-")
        self.addCleanup(self.temporary.cleanup)
        self.folder = pathlib.Path(self.temporary.name)
        self.original = tiny_gguf()
        self.published = self.folder / "published.gguf"
        self.rebuilt = self.folder / "rebuilt.gguf"
        self.published.write_bytes(self.original)
        self.rebuilt.write_bytes(self.original)

    def compare(self, expected_code, expected_text):
        result = subprocess.run(
            [sys.executable, str(CHECKER), "compare",
             str(self.published), str(self.rebuilt)],
            capture_output=True, text=True, check=False, timeout=10,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, expected_code, output)
        self.assertIn(expected_text, output)

    def test_identical_files_match(self):
        self.compare(0, "RESULT     MATCH, whole file")

    def test_first_tensor_byte_change_is_detected(self):
        changed = bytearray(self.original)
        changed[-288] ^= 1
        self.rebuilt.write_bytes(changed)
        self.compare(1, "RESULT     NO MATCH")

    def test_last_tensor_byte_change_is_detected(self):
        changed = bytearray(self.original)
        changed[-1] ^= 1
        self.rebuilt.write_bytes(changed)
        self.compare(1, "RESULT     NO MATCH")

    def test_metadata_change_is_not_a_whole_file_match(self):
        self.rebuilt.write_bytes(tiny_gguf(label="edited"))
        self.compare(3, "RESULT     MATCH, tensors only")

    def test_truncated_tensor_is_error_not_verdict(self):
        self.rebuilt.write_bytes(self.original[:-1])
        self.compare(2, "RESULT     ERROR, no verdict")

    def test_missing_file_is_error_not_verdict(self):
        self.rebuilt.unlink()
        self.compare(2, "RESULT     ERROR, no verdict")


if __name__ == "__main__":
    unittest.main(verbosity=2)
