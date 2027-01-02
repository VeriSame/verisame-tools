"""Exercise the real shell script using disposable inputs and simulated Podman."""

import hashlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]


class WorkflowFailureChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="verisame-workflow-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for directory in ("models", "tools", "bin", "verification-targets/lesson-06"):
            (self.root / directory).mkdir(parents=True)
        # Copy the production script unchanged; real project data is never used.
        for name in ("verify-gguf.sh", "tools/ggufcheck.py"):
            shutil.copyfile(PROJECT / name, self.root / name)
        for name in ("Containerfile", "Containerfile.nemotron"):
            (self.root / name).write_text("# disposable test placeholder\n")
        (self.root / "models/fixture.conf").write_text(
            'WORK_NAME="fixture"\nNAME="fixture"\nQUANTS="Q4_K_M"\n'
            'MODEL_DIR="/models"\nLLAMA_TAG="b11845"\nLLAMA_COMMIT="c0ffee"\n'
        )
        self.work = self.root / "runs/fixture"
        for directory in ("inputs", "published", "recipes", "image/context"):
            (self.work / directory).mkdir(parents=True)
        self.input = self.work / "inputs/sample.bin"
        self.input.write_bytes(b"dummy input")
        digest = hashlib.sha256(self.input.read_bytes()).hexdigest()
        (self.work / "SHA256SUMS").write_text(f"{digest}  inputs/sample.bin\n")
        (self.work / "image/id.txt").write_text("simulated-image\n")
        (self.work / "image/environment.txt").write_text("simulated environment\n")
        (self.work / "image/context/bartowski.cpp").write_text("// test placeholder\n")
        (self.work / "published/fixture-Q4_K_M.gguf").write_bytes(b"not a model")
        (self.work / "recipes/Q4_K_M.txt").write_text("^sample\\.weight$=q4_k\n")
        self.evidence = self.root / "simulated-image-evidence"
        self.evidence.mkdir()
        records = {
            "Containerfile": b"# original image build instructions\n",
            "llama-quant.cpp": b"// original compiled source\n",
            "environment.txt": b"original image environment\nllama.cpp commit: c0ffee\n",
        }
        manifest = []
        for name, contents in records.items():
            (self.evidence / name).write_bytes(contents)
            manifest.append(f"{hashlib.sha256(contents).hexdigest()}  {name}\n")
        (self.evidence / "SHA256SUMS").write_text("".join(manifest))
        self.marker = self.root / "simulated-podman-called"
        fake = self.root / "bin/podman"
        fake.write_text(
            f"#!{sys.executable}\n"
            "import os, sys\nfrom pathlib import Path\n"
            "if len(sys.argv) >= 3 and sys.argv[-2] == 'cat':\n"
            "    name = Path(sys.argv[-1]).name\n"
            "    record = Path(os.environ['LESSON07_EVIDENCE']) / name\n"
            "    if not record.is_file():\n"
            "        raise SystemExit(8)\n"
            "    sys.stdout.buffer.write(record.read_bytes())\n"
            "    raise SystemExit(0)\n"
            "Path(os.environ['LESSON07_MARKER']).write_text('called')\n"
            "if os.environ.get('LESSON07_WRITE_OUTPUT') == '1':\n"
            "    Path(os.environ['LESSON07_OUTPUT']).write_bytes(b'partial dummy output')\n"
            "raise SystemExit(int(os.environ.get('LESSON07_FAKE_EXIT', '7')))\n"
        )
        fake.chmod(0o700)
        self.environment = os.environ.copy()
        self.environment.update({
            "PATH": str(self.root / "bin") + os.pathsep + self.environment["PATH"],
            "LESSON07_MARKER": str(self.marker),
            "LESSON07_OUTPUT": str(self.work / "trial/fixture-Q4_K_M.gguf"),
            "LESSON07_EVIDENCE": str(self.evidence),
        })

    def run_rebuild(self):
        result = subprocess.run(
            ["bash", str(self.root / "verify-gguf.sh"),
             "rebuild", "fixture", "trial", "recipe"],
            cwd=self.root, env=self.environment,
            capture_output=True, text=True, check=False, timeout=15,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, output)
        self.assertNotIn("RESULT     MATCH", output)
        self.assertNotIn("RESULT     NO MATCH", output)
        return output

    def test_missing_setup_stops_before_container(self):
        (self.work / "image/id.txt").unlink()
        self.assertIn("run setup first", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_changed_input_stops_before_container(self):
        self.input.write_bytes(b"changed dummy input")
        self.assertIn("a downloaded file has changed", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_existing_run_is_preserved(self):
        existing = self.work / "trial"
        existing.mkdir()
        sentinel = existing / "keep.txt"
        sentinel.write_text("keep this result")
        self.assertIn("Old results are never overwritten", self.run_rebuild())
        self.assertEqual(sentinel.read_text(), "keep this result")
        self.assertFalse(self.marker.exists())

    def test_empty_recipe_stops_before_container(self):
        (self.work / "recipes/Q4_K_M.txt").write_text("")
        self.assertIn("the recipe for Q4_K_M is empty", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_changed_llama_commit_needs_setup_again(self):
        conf = self.root / "models/fixture.conf"
        conf.write_text(conf.read_text().replace("c0ffee", "c0ffee2"))
        self.assertIn("run setup again", self.run_rebuild())
        self.assertFalse(self.marker.exists())
        self.assertFalse((self.work / "trial").exists())   # the run name is still free

    def test_missing_recipe_is_error_not_mismatch(self):
        (self.work / "recipes/Q4_K_M.txt").unlink()
        self.assertIn("unexpected failure (exit 1), no verdict", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_missing_setting_is_error_not_mismatch(self):
        conf = self.root / "models/fixture.conf"
        conf.write_text(conf.read_text().replace('MODEL_DIR="/models"\n', ""))
        self.assertIn("no verdict", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_real_verdicts_keep_their_exit_codes(self):
        """A finished comparison still gives 0, 3 or 1, and "same" still gives 0 or 1."""
        gguf = runpy.run_path(str(PROJECT / "verification-targets/convert-tests.py"))["tiny_gguf"]
        good = gguf()
        (self.work / "published/fixture-Q4_K_M.gguf").write_bytes(good)
        podman = self.root / "bin/podman"
        podman.write_text(podman.read_text().replace("b'partial dummy output'", "Path(os.environ['LESSON07_MADE']).read_bytes()"))
        made = self.root / "made.gguf"
        self.environment.update(LESSON07_FAKE_EXIT="0", LESSON07_WRITE_OUTPUT="1", LESSON07_MADE=str(made))

        def script(*args):
            return subprocess.run(["bash", str(self.root / "verify-gguf.sh"), args[0], "fixture", *args[1:]], cwd=self.root,
                                  env=self.environment, capture_output=True, text=True, timeout=15).returncode
        for run, data, code in (("whole", good, 0), ("label", gguf("edited"), 3), ("tensor", good[:-1] + b"x", 1)):
            made.write_bytes(data)
            self.environment["LESSON07_OUTPUT"] = str(self.work / run / "fixture-Q4_K_M.gguf")
            self.assertEqual(script("rebuild", run, "recipe"), code)
        self.assertEqual([script("test", "whole"), script("same", "whole", "whole"), script("same", "whole", "tensor")], [0, 0, 1])

    def test_failed_container_preserves_partial_output(self):
        self.environment["LESSON07_WRITE_OUTPUT"] = "1"
        self.assertIn("REBUILD FAILED (exit 7)", self.run_rebuild())
        self.assertTrue(self.marker.exists())
        failed = self.work / "trial/fixture-Q4_K_M.gguf.failed"
        self.assertEqual(failed.read_bytes(), b"partial dummy output")
        self.assertFalse((self.work / "trial/fixture-Q4_K_M.gguf").exists())

    def test_container_without_output_is_error(self):
        self.environment["LESSON07_FAKE_EXIT"] = "0"
        self.assertIn("REBUILD FAILED (exit 0)", self.run_rebuild())
        self.assertTrue(self.marker.exists())

    def test_invalid_rebuilt_file_is_error_not_mismatch(self):
        self.environment.update(LESSON07_FAKE_EXIT="0", LESSON07_WRITE_OUTPUT="1")
        self.assertIn("RESULT     ERROR, no verdict", self.run_rebuild())
        self.assertTrue(self.marker.exists())

    def test_local_build_edits_do_not_replace_image_records(self):
        for name in ("Containerfile", "Containerfile.nemotron"):
            (self.root / name).write_text("# changed after image building\n")
        (self.work / "image/context/bartowski.cpp").write_text("// changed later\n")
        (self.work / "image/environment.txt").write_text("changed later\n")
        self.assertIn("REBUILD FAILED (exit 7)", self.run_rebuild())
        saved = self.work / "trial/used/image-build"
        for name in ("Containerfile", "llama-quant.cpp", "environment.txt", "SHA256SUMS"):
            self.assertEqual((saved / name).read_bytes(), (self.evidence / name).read_bytes())

    def test_changed_image_evidence_stops_before_quantizer(self):
        (self.evidence / "llama-quant.cpp").write_text("// corrupted record\n")
        self.assertIn("image build evidence hash mismatch", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_missing_image_evidence_stops_before_quantizer(self):
        (self.evidence / "Containerfile").unlink()
        self.assertIn("could not export image build evidence", self.run_rebuild())
        self.assertFalse(self.marker.exists())

    def test_unreadable_build_details_stop_before_quantizer(self):
        (self.evidence / "environment.txt").unlink()
        self.assertIn("could not read the container's build details", self.run_rebuild())
        self.assertFalse(self.marker.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
