"""Verify the combined archive stays complete and protects evaluated runtime."""
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from training.release_export import EVALUATION_MANIFEST, PREFIX, export, release_files


class ReleaseExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.root = self.directory / "source"
        self.root.mkdir()
        original = {
            "README.md": b"Original evaluation instructions\n",
            "repro/README.md": b"Original validation status\n",
            "repro/runtime.py": b"# Evaluated runtime\n",
        }
        for name, data in original.items():
            self.write(name, data)
        self.write(EVALUATION_MANIFEST, json.dumps({
            "format_version": 1,
            "files": {name: hashlib.sha256(data).hexdigest() for name, data in original.items()},
        }).encode())
        self.write("training/release_files.json", b'["training/train.py"]\n')
        self.write("training/train.py", b"# Training entry point\n")

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_public_documentation_can_change_without_unlocking_runtime(self):
        self.write("README.md", b"Training, evaluation, and public artifact links\n")
        self.write("repro/README.md", b"All 27 runs complete\n")
        files = release_files(self.root)
        self.assertEqual(files["README.md"], (self.root / "README.md").read_bytes())
        self.write("repro/runtime.py", b"# Unvalidated change\n")
        with self.assertRaisesRegex(ValueError, "Evaluation handoff checksum mismatch"):
            release_files(self.root)

    def test_extracted_combined_release_can_be_exported_again(self):
        first, second = self.directory / "first.tar.gz", self.directory / "second.tar.gz"
        export(first, self.root)
        extracted = self.directory / "extracted"
        with tarfile.open(first) as archive:
            for member in archive:
                name = Path(member.name).relative_to(PREFIX)
                path = extracted / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())
        manifest = json.loads((extracted / "SOURCE_MANIFEST.json").read_text())
        self.assertIn("training/train.py", manifest["files"])
        self.assertIn(EVALUATION_MANIFEST, manifest["files"])
        export(second, extracted)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_training_allowlist_cannot_replace_evaluated_runtime(self):
        self.write("training/release_files.json", b'["training/train.py", "repro/runtime.py"]\n')
        with self.assertRaisesRegex(ValueError, "overlaps evaluation handoff"):
            release_files(self.root)

    def test_unlisted_workspace_files_are_excluded(self):
        self.write(".env", b"PRIVATE_CONFIGURATION=local\n")
        self.write(".repro/checkpoint.bin", b"local weights")
        files = release_files(self.root)
        self.assertNotIn(".env", files)
        self.assertNotIn(".repro/checkpoint.bin", files)

    def test_symlinked_training_source_is_rejected(self):
        target = self.root / "training/train.py"
        target.unlink()
        target.symlink_to(self.root / "repro/runtime.py")
        with self.assertRaisesRegex(ValueError, "Symlink"):
            release_files(self.root)


if __name__ == "__main__":
    unittest.main()
