"""Exercise verify-convert.sh and add-result.py with small made-up files and a simulated Podman. No downloads.

The add-result.py tests also need the website copy in publish/site and the preview tools, and are skipped
without them. They publish only to a throwaway repository inside a temporary folder.
"""

import gzip
import hashlib
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
SITE, GEMS = PROJECT / "publish/site", PROJECT / ".preview-gems"
FILE = "sample-voice-q4_0.gguf"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def gguf_string(text):
    return struct.pack("<Q", len(text.encode())) + text.encode()


def tiny_gguf(label="sample"):
    """Two tensors, one q4_0 and one f32, and one label."""
    header = b"GGUF" + struct.pack("<IQQ", 3, 2, 1)
    header += gguf_string("general.name") + struct.pack("<I", 8) + gguf_string(label)
    header += gguf_string("a.weight") + struct.pack("<IQIQ", 1, 64, 2, 0)     # 36 bytes, then padding
    header += gguf_string("b.bias") + struct.pack("<IQIQ", 1, 8, 0, 64)       # 32 bytes
    header += bytes(-len(header) % 32)
    return header + bytes(range(1, 37)) + bytes(28) + bytes(range(100, 132))


FAKE_PODMAN = f"""#!{sys.executable}
import json, os, sys
from pathlib import Path
root, args = Path(os.environ["FAKE_ROOT"]), sys.argv[1:]
if args[-2] == "cat":
    sys.stdout.buffer.write((root / "image-records" / Path(args[-1]).name).read_bytes())
    raise SystemExit(0)
(root / "command.json").write_text(json.dumps(args))
print(os.environ.get("FAKE_PRINT", "wrote it"))
out = next(args[i + 1].split(":")[0] for i, a in enumerate(args) if a == "--volume" and args[i + 1].endswith(":/out"))
if (root / "converted.gguf").is_file():
    (Path(out) / Path(args[-1]).name).write_bytes((root / "converted.gguf").read_bytes())
raise SystemExit(int(os.environ.get("FAKE_EXIT", "0")))
"""


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="verisame-convert-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for folder in ("models", "tools", "bin", "logs", "image-records"):
            (self.root / folder).mkdir()
        for name in ("verify-convert.sh", "add-result.py", "tools/ggufcheck.py"):
            shutil.copyfile(PROJECT / name, self.root / name)   # the real scripts, unchanged
        self.work = self.root / "runs/fixture"
        self.good = tiny_gguf()
        files = {"packed/model.tzf.gz": gzip.compress(b"model", mtime=0), "inputs/model.tzf": b"model",
                 "source/tools/convert.py": b"# converter\n", "source/spec.json": b"{}\n",
                 f"published/{FILE}": self.good}
        for name, data in files.items():
            (self.work / name).parent.mkdir(parents=True, exist_ok=True)
            (self.work / name).write_bytes(data)
        sums = "\n".join(f"{sha(data)}  {name}" for name, data in files.items())
        downloads = "\n".join(f"{name}  https://invalid.invalid/{name}" for name in files if "inputs/" not in name)
        (self.root / "models/fixture.conf").write_text(
            'METHOD=convert\nWORK_NAME=fixture\nREPO=someone/Voice-GGUF\nREVISION=rev1\nNAME=sample-voice\nQUANTS=q4_0\n'
            'SOURCE_REPO=maker/Voice\nSOURCE_REVISION=rev2\nCONVERTER_REPO=tool/repo\nCONVERTER_COMMIT=c0ffee\n'
            'CONVERTER=tools/convert.py\nCONTAINERFILE=Containerfile.test\nLOCK=lock.txt\nUBUNTU_SNAPSHOT=x\n'
            'CONVERT_ARGS=(--tzf /inputs/model.tzf --type q4_0 --model-spec /source/spec.json)\n'
            f'DOWNLOADS="{downloads}"\nUNPACK="packed/model.tzf.gz  inputs/model.tzf"\nSHA256SUMS="{sums}"\n'
            'DISCLOSED="everything named"\nNOT_DISCLOSED="package versions"\nORIGINAL_TEXT="Not checked: compression"\n'
            'ABOUT="An unofficial conversion by someone."\nNOT_SHOWN="- How it was trained."\nLICENCES="- MIT, on its page."\n')
        (self.work / "image").mkdir()
        (self.work / "image/id.txt").write_text("simulated-image\n")
        records = {"Containerfile": b"# build\n", "requirements.lock": b"gguf==0.19.0\n",
                   "environment.txt": b"Python 3.12.3\ngguf==0.19.0\nnumpy==2.5.5\nonnx==1.24.0\n"}
        for name, data in records.items():
            (self.root / "image-records" / name).write_bytes(data)
        (self.root / "image-records/SHA256SUMS").write_text(
            "".join(f"{sha(data)}  {name}\n" for name, data in records.items()))
        for name, text in (("podman", FAKE_PODMAN), ("curl", "#!/bin/sh\nexit 6\n")):
            (self.root / "bin" / name).write_text(text)
            (self.root / "bin" / name).chmod(0o700)
        self.env = dict(os.environ, PATH=f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}", FAKE_ROOT=str(self.root))
        self.converted = self.root / "converted.gguf"
        self.converted.write_bytes(self.good)

    def verify(self, code, text, *args):
        done = subprocess.run(["bash", str(self.root / "verify-convert.sh"), args[0], "fixture", *args[1:]],
                              env=self.env, capture_output=True, text=True, timeout=30)
        output = done.stdout + done.stderr
        self.assertEqual(done.returncode, code, output)
        self.assertIn(text, output)
        if code == 2:
            self.assertNotIn("RESULT     MATCH", output)
            self.assertNotIn("RESULT     NO MATCH", output)
        return output


class ConvertChecks(Fixture):
    def test_match_and_isolation(self):
        self.verify(0, "RESULT     MATCH, whole file", "rebuild", "run1", "first try")
        command = (self.root / "command.json").read_text()
        for flag in ("--network=none", "--read-only", "/inputs/model.tzf:ro", "/source/tools/convert.py:ro", "/source/spec.json:ro", "--type", "--model-spec", '"-I"'):
            self.assertIn(flag, command)
        self.assertNotIn("published", command)
        used = (self.work / "run1/used/run.txt").read_text()
        for line in ("method: convert", "reason: first try", "image: simulated-image", "--network=none"):
            self.assertIn(line, used)

    def test_changed_model_bit_is_noticed(self):
        changed = bytearray(self.good)
        changed[-1] ^= 1
        self.converted.write_bytes(changed)
        self.verify(1, "RESULT     NO MATCH", "rebuild", "run1")

    def test_changed_q4_0_bit_is_noticed(self):
        changed = bytearray(self.good)
        changed[-96] ^= 1   # the first byte of a.weight
        self.converted.write_bytes(changed)
        self.verify(1, "DIFFERS  a.weight", "rebuild", "run1")

    def test_changed_label_is_not_a_whole_file_match(self):
        self.converted.write_bytes(tiny_gguf("edited"))
        self.verify(3, "RESULT     MATCH, tensors only", "rebuild", "run1")

    def test_short_file_is_an_error(self):
        self.converted.write_bytes(self.good[:-1])
        self.verify(2, "RESULT     ERROR, no verdict", "rebuild", "run1")
        self.assertFalse((self.work / "run1/q4_0-compare.txt").exists())

    def test_every_wrong_file_stops_the_rebuild(self):
        for name in ("packed/model.tzf.gz", "inputs/model.tzf", "source/tools/convert.py", "source/spec.json",
                     f"published/{FILE}"):
            with self.subTest(name):
                path = self.work / name
                original = path.read_bytes()
                path.write_bytes(original + b"x")
                self.assertIn(name, self.verify(2, "a file has changed since setup", "rebuild", "run1"))
                self.assertFalse((self.root / "command.json").exists())
                path.write_bytes(original)

    def test_wrong_download_stops_setup(self):
        (self.root / "bin/curl").write_text(
            '#!/bin/sh\nwhile [ "$1" != --output ]; do shift; done\necho wrong > "$2"\n')
        (self.work / "source/spec.json").unlink()
        self.verify(2, "wrong hash: source/spec.json", "setup")
        self.assertFalse((self.work / "image/id.txt").exists())
        self.verify(2, "run setup first", "rebuild", "run1")

    def test_converter_warning_is_an_error(self):
        self.env["FAKE_PRINT"] = "warning: not the file this converter was written for"
        self.verify(2, "the converter gave a warning", "rebuild", "run1")

    def test_failed_converter_is_an_error(self):
        self.env["FAKE_EXIT"] = "7"
        self.verify(2, "REBUILD FAILED (exit 7)", "rebuild", "run1")

    def test_no_output_is_an_error(self):
        self.converted.unlink()
        self.verify(2, "REBUILD FAILED (exit 0)", "rebuild", "run1")

    def program(self, name, text):
        (self.root / "bin" / name).write_text(text)
        (self.root / "bin" / name).chmod(0o700)

    def test_unsaved_report_gives_no_verdict(self):
        # "mv" works for the rebuilt file, but not for the comparison report. verify() also checks the output.
        self.program("mv", '#!/bin/sh\ncase "$1" in *compare.txt.part) exit 1;; esac\nexec /bin/mv "$@"\n')
        self.verify(2, "", "rebuild", "run1")
        self.assertFalse((self.work / "run1/q4_0-compare.txt").exists())

    def test_stopped_checker_gives_no_verdict(self):
        self.program("python3", '#!/bin/sh\necho "partial report"\nexit 137\n')
        self.verify(2, "partial report", "rebuild", "run1")
        self.assertFalse((self.work / "run1/q4_0-compare.txt").exists())

    def test_unexpected_failure_is_not_a_difference(self):
        self.program("cp", "#!/bin/sh\nexit 1\n")
        self.verify(2, "unexpected failure", "rebuild", "run1")
        self.assertEqual((self.work / "run1/used/status.txt").read_text(), "unfinished\n")

    def test_unreadable_log_is_an_error(self):
        self.program("grep", '#!/bin/sh\n[ "$1" = -qi ] && exit 2\nexec /bin/grep "$@"\n')
        self.verify(2, "its log is unreadable", "rebuild", "run1")

    def test_early_setup_failure_removes_the_old_image(self):
        (self.work / "image/context").write_text("a file where a folder belongs")
        self.verify(2, "unexpected failure", "setup")
        self.assertFalse((self.work / "image/id.txt").exists())

    def test_failed_comparison_of_two_runs_is_an_error(self):
        self.verify(0, "MATCH", "rebuild", "run1")
        self.verify(0, "MATCH", "rebuild", "run2")
        self.program("cmp", "#!/bin/sh\nexit 2\n")
        self.assertNotIn("DIFFERENT", self.verify(2, "could not be compared", "same", "run1", "run2"))

    def test_old_run_is_kept(self):
        self.verify(0, "MATCH", "rebuild", "run1")
        self.verify(2, "Old results are never overwritten", "rebuild", "run1")

    def test_tamper_test_and_same(self):
        self.verify(0, "MATCH", "rebuild", "run1")
        self.verify(0, "MATCH", "rebuild", "run2")
        self.verify(0, "TEST PASSED", "test", "run1")
        self.verify(0, "SAME", "same", "run1", "run2")
        self.assertFalse(list(self.work.glob("run1/*tampered*")))
        (self.work / "run2" / FILE).write_bytes(tiny_gguf("edited"))
        self.verify(1, "DIFFERENT", "same", "run1", "run2")


@unittest.skipUnless((SITE / ".git").exists() and (GEMS / "jekyll.rb").is_file(), "needs publish/site and .preview-gems")
class PublishChecks(Fixture):
    def setUp(self):
        super().setUp()
        self.converted.write_bytes(tiny_gguf("older tool"))
        self.verify(3, "tensors only", "rebuild", "try1", "newest packages")
        self.converted.write_bytes(self.good)
        self.env["FAKE_EXIT"] = "7"
        self.verify(2, "REBUILD FAILED", "rebuild", "try2")
        self.env["FAKE_EXIT"] = "0"
        (self.work / "try2/out/leftover.bin").write_bytes(b"left by the converter")
        (self.work / "try3").mkdir()   # stopped before it could write its first record
        self.verify(0, "whole file", "rebuild", "run1", "other gguf version")
        (self.root / ".preview-gems").symlink_to(GEMS)
        self.origin, self.site = self.root / "origin.git", self.root / "site"
        # A bare copy of the local site. Nothing here can reach GitHub.
        self.git("clone", "--quiet", "--bare", "--no-hardlinks", str(SITE), str(self.origin))
        self.git("clone", "--quiet", "--branch", "main", str(self.origin), str(self.site))
        for key, value in (("user.name", "Test"), ("user.email", "test@invalid.invalid")):
            self.git("-C", str(self.site), "config", key, value)
        self.start = self.git("-C", str(self.origin), "rev-parse", "main")

    def git(self, *args):
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()

    def add(self, before_publish=None):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        run = subprocess.Popen([sys.executable, str(self.root / "add-result.py"), "fixture", "run1", "--site",
                                str(self.site), "--port", str(port)], env=self.env, text=True,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.addCleanup(run.stdout.close)
        shown = []
        for line in run.stdout:
            shown.append(line)
            if line.startswith("Result page:"):
                if before_publish:
                    before_publish()
                run.stdin.write("publish\n")
                run.stdin.flush()
        run.stdin.close()
        return run.wait(timeout=60), "".join(shown)

    def pushed(self):
        return self.git("-C", str(self.origin), "rev-parse", "main") != self.start

    def test_page_is_correct(self):
        code, output = self.add()
        self.assertEqual(code, 0, output)
        self.assertTrue(self.pushed(), output)
        folder = next((self.site / "results").glob("*-sample-voice"))
        page = (folder / "README.md").read_text()
        for text in ("An unofficial conversion by someone.", "**Matched**, whole file", "| q4_0 | 2/2 | 1/1 |",
                     "maker/Voice", "tools/convert.py", "can produce the published file", "- MIT, on its page.",
                     "**Traced to the original model:** Not checked: compression.",
                     "- **`try1`:** Tensors match, whole file differs; 2 of 2 tensors identical. "
                     "Versions: Python 3.12.3, gguf==0.19.0, numpy==2.5.5, onnx==1.24.0. Reason: newest packages.",
                     "  - Differs: general.name", "- **`run1`:** Whole file matched"):
            self.assertIn(text, page)
        for text in ("llama.cpp", "alibration", "ull-precision", str(self.root)):
            self.assertNotIn(text, page)
        self.assertLess(page.index("`try1`"), page.index("- **`run1`"))
        self.assertTrue((folder / "runs/try1/q4_0-compare.txt").is_file())
        self.assertIn("- **`try2`:** The conversion failed, no verdict", page)
        self.assertIn("- **`try3`:** Stopped before it finished, no verdict", page)
        self.assertIn("| Rebuilt with |", page)
        self.assertNotIn("publisher's conversion script", page)
        self.assertFalse(list(folder.rglob("*.gguf")) + list(folder.rglob("leftover*")))

    def test_changed_settings_are_refused(self):
        conf = self.root / "models/fixture.conf"
        conf.write_text(conf.read_text().replace("CONVERTER_COMMIT=c0ffee", "CONVERTER_COMMIT=other"))
        code, output = self.add()
        self.assertNotEqual(code, 0, output)
        self.assertIn("has changed since this run (CONVERTER_COMMIT)", output)
        self.assertFalse(self.pushed())

    def test_file_changed_after_comparison_is_refused(self):
        (self.work / "run1" / FILE).write_bytes(tiny_gguf("sampLe"))   # same size, one letter
        code, output = self.add()
        self.assertNotEqual(code, 0, output)
        self.assertIn("has changed since the comparison", output)
        self.assertFalse(self.pushed())

    def test_file_changed_during_preview_is_refused(self):
        code, output = self.add(lambda: (self.work / "run1" / FILE).write_bytes(tiny_gguf("sampLe")))
        self.assertNotEqual(code, 0, output)
        self.assertIn("has changed since the comparison", output)
        self.assertFalse(self.pushed())


if __name__ == "__main__":
    unittest.main(verbosity=2)
