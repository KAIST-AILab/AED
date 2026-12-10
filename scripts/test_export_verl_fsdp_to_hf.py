from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from export_verl_fsdp_to_hf import (
    git_blob_sha1,
    validate_remote_upload,
    validate_tokenizer_file_parity,
)


EXPORTER = Path(__file__).resolve().with_name("export_verl_fsdp_to_hf.py")
WORLD_SIZE = 8


class ExportPlanTest(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path]:
        checkpoint_root = root / "checkpoints"
        actor = checkpoint_root / "global_step_25" / "actor"
        actor.mkdir(parents=True)
        base_model = root / "base-model"
        base_model.mkdir()
        prompt = root / "system-prompt.txt"
        prompt.write_text("exact prompt\n", encoding="utf-8")
        model_merger = root / "model_merger.py"
        model_merger.write_text("# plan-only fixture\n", encoding="utf-8")
        return checkpoint_root, actor, base_model, model_merger

    def _plan(
        self,
        root: Path,
        checkpoint_root: Path,
        base_model: Path,
        model_merger: Path,
    ) -> subprocess.CompletedProcess[str]:
        prompt = root / "system-prompt.txt"
        digest = hashlib.sha256(prompt.read_bytes()).hexdigest()
        return subprocess.run(
            [
                sys.executable,
                str(EXPORTER),
                "--checkpoint-root",
                str(checkpoint_root),
                "--base-model-dir",
                str(base_model),
                "--output-root",
                str(root / "exports"),
                "--run-name",
                "plan-test",
                "--system-prompt",
                str(prompt),
                "--expected-prompt-sha256",
                digest,
                "--expected-prompt-bytes",
                str(prompt.stat().st_size),
                "--model-merger",
                str(model_merger),
                "--expected-world-size",
                str(WORLD_SIZE),
                "--stability-seconds",
                "0",
                "--steps",
                "25",
                "--plan",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    @staticmethod
    def _write_shards(actor: Path, ranks: range) -> None:
        for rank in ranks:
            shard = actor / f"model_world_size_{WORLD_SIZE}_rank_{rank}.pt"
            shard.write_bytes(f"rank-{rank}\n".encode("ascii"))

    def test_plan_rejects_empty_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root, _actor, base_model, model_merger = self._fixture(root)

            result = self._plan(root, checkpoint_root, base_model, model_merger)

            self.assertEqual(result.returncode, 1)
            self.assertIn("incomplete FSDP actor", result.stderr)
            self.assertFalse((root / "exports").exists())

    def test_plan_rejects_incomplete_actor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root, actor, base_model, model_merger = self._fixture(root)
            self._write_shards(actor, range(WORLD_SIZE - 1))

            result = self._plan(root, checkpoint_root, base_model, model_merger)

            self.assertEqual(result.returncode, 1)
            self.assertIn("incomplete FSDP actor", result.stderr)
            self.assertIn("expected=0..7", result.stderr)
            self.assertFalse((root / "exports").exists())

    def test_plan_rejects_missing_model_merger(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root, actor, base_model, model_merger = self._fixture(root)
            self._write_shards(actor, range(WORLD_SIZE))
            model_merger.unlink()

            result = self._plan(root, checkpoint_root, base_model, model_merger)

            self.assertEqual(result.returncode, 1)
            self.assertIn("verl model merger does not exist", result.stderr)
            self.assertFalse((root / "exports").exists())

    def test_plan_rejects_zero_byte_actor_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root, actor, base_model, model_merger = self._fixture(root)
            self._write_shards(actor, range(WORLD_SIZE))
            (actor / "model_world_size_8_rank_7.pt").write_bytes(b"")

            result = self._plan(root, checkpoint_root, base_model, model_merger)

            self.assertEqual(result.returncode, 1)
            self.assertIn("zero-byte FSDP shard", result.stderr)
            self.assertFalse((root / "exports").exists())

    def test_plan_accepts_complete_stable_actor_without_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint_root, actor, base_model, model_merger = self._fixture(root)
            self._write_shards(actor, range(WORLD_SIZE))

            result = self._plan(root, checkpoint_root, base_model, model_merger)

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("plan actor validated step=25 shards=8/8", result.stdout)
            self.assertIn("no merge or upload performed", result.stdout)
            self.assertFalse((root / "exports").exists())

    def test_tokenizer_contract_requires_byte_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            export = root / "export"
            base.mkdir()
            export.mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                (base / name).write_bytes(f"same-{name}\n".encode())
                (export / name).write_bytes((base / name).read_bytes())

            stats = validate_tokenizer_file_parity(base, export)

            self.assertEqual(stats, {"tokenizer_contract_files": 3})

    def test_tokenizer_contract_rejects_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            export = root / "export"
            base.mkdir()
            export.mkdir()
            (base / "tokenizer.json").write_text("seed\n")
            (export / "tokenizer.json").write_text("changed\n")

            with self.assertRaisesRegex(ValueError, "tokenizer contract changed"):
                validate_tokenizer_file_parity(base, export)


class RemoteUploadValidationTest(unittest.TestCase):
    @staticmethod
    def _export(root: Path) -> Path:
        target = root / "export"
        target.mkdir()
        files = {
            "config.json": b'{"model_type":"fixture"}\n',
            "appgen_system_prompt.txt": b"exact prompt\n",
            "appgen_grpo_manifest.json": b'{"global_step":25}\n',
            "tokenizer_config.json": b"{}\n",
            "preprocessor_config.json": b"{}\n",
            "model-00001-of-00002.safetensors": b"first-shard",
            "model-00002-of-00002.safetensors": b"second-shard",
        }
        for name, content in files.items():
            (target / name).write_bytes(content)
        index = (
            '{"metadata":{"total_size":23},"weight_map":'
            '{"a":"model-00001-of-00002.safetensors",'
            '"b":"model-00002-of-00002.safetensors"}}\n'
        )
        (target / "model.safetensors.index.json").write_text(index, encoding="utf-8")
        return target

    @staticmethod
    def _api(target: Path):
        siblings = []
        for path in sorted(target.iterdir()):
            if path.suffix == ".safetensors":
                lfs = SimpleNamespace(size=path.stat().st_size, sha256="a" * 64)
                siblings.append(
                    SimpleNamespace(
                        rfilename=path.name,
                        size=path.stat().st_size,
                        blob_id="unused-for-lfs",
                        lfs=lfs,
                    )
                )
            else:
                siblings.append(
                    SimpleNamespace(
                        rfilename=path.name,
                        size=path.stat().st_size,
                        blob_id=git_blob_sha1(path),
                        lfs=None,
                    )
                )
        siblings.append(
            SimpleNamespace(rfilename=".gitattributes", size=42, blob_id="ignored", lfs=None)
        )
        info = SimpleNamespace(
            siblings=siblings,
            private=False,
            gated=False,
            disabled=False,
        )

        class FakeApi:
            def model_info(self, repo_id, *, files_metadata=False):
                assert repo_id == "owner/model"
                assert files_metadata is True
                return info

        return FakeApi(), info

    def test_remote_validation_checks_complete_file_set_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._export(Path(directory))
            api, _info = self._api(target)

            stats = validate_remote_upload(api, "owner/model", target, public=True)

            self.assertEqual(stats["remote_files"], 9)
            self.assertEqual(stats["weight_shards"], 2)
            self.assertEqual(stats["indexed_tensors"], 2)
            self.assertEqual(stats["lfs_files"], 2)

    def test_remote_validation_rejects_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._export(Path(directory))
            api, info = self._api(target)
            info.siblings = [
                item
                for item in info.siblings
                if item.rfilename != "appgen_system_prompt.txt"
            ]

            with self.assertRaisesRegex(RuntimeError, "remote file-set mismatch"):
                validate_remote_upload(api, "owner/model", target, public=True)

    def test_remote_validation_rejects_stale_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._export(Path(directory))
            api, info = self._api(target)
            info.siblings.append(
                SimpleNamespace(
                    rfilename="model-stale.safetensors",
                    size=10,
                    blob_id="unused",
                    lfs=SimpleNamespace(size=10, sha256="b" * 64),
                )
            )

            with self.assertRaisesRegex(RuntimeError, "remote file-set mismatch"):
                validate_remote_upload(api, "owner/model", target, public=True)

    def test_remote_validation_rejects_size_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._export(Path(directory))
            api, info = self._api(target)
            next(item for item in info.siblings if item.rfilename == "config.json").size += 1

            with self.assertRaisesRegex(RuntimeError, "remote size mismatch"):
                validate_remote_upload(api, "owner/model", target, public=True)

    def test_remote_validation_rejects_index_file_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            target = self._export(Path(directory))
            index_path = target / "model.safetensors.index.json"
            index_path.write_text(
                '{"weight_map":{"a":"model-00001-of-00002.safetensors"}}\n',
                encoding="utf-8",
            )
            api, _info = self._api(target)

            with self.assertRaisesRegex(RuntimeError, "safetensors index/file mismatch"):
                validate_remote_upload(api, "owner/model", target, public=True)


if __name__ == "__main__":
    unittest.main()
