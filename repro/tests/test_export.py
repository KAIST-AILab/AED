"""Verify the public package excludes workspace state and detects corruption."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from repro.export import FILES, create, source_files, verify


class ExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in FILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('source fixture\n')
        (self.root / 'repro').mkdir()
        (self.root / 'repro/category_source.lock.json').write_text('[]')

    def test_standalone_package_is_deterministic_and_excludes_workspace_state(self):
        (self.root / '.env').write_text('private workspace state')
        first, second = self.root / 'first.tgz', self.root / 'second.tgz'
        create(first, self.root)
        create(second, self.root)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertTrue(verify(first)['verified'])
        with tarfile.open(first) as archive:
            names = archive.getnames()
            self.assertIn('appgen-aaai27/README.md', names)
            self.assertIn('appgen-aaai27/repro/category_source.lock.json', names)
            self.assertNotIn('appgen-aaai27/.env', names)
        with self.assertRaises(FileExistsError):
            create(first, self.root)

    def test_modified_archive_is_rejected(self):
        original, altered = self.root / 'original.tgz', self.root / 'altered.tgz'
        create(original, self.root)
        with tarfile.open(original) as source, tarfile.open(altered, 'w:gz') as target:
            for member in source:
                data = source.extractfile(member).read()
                if member.name.endswith('/README.md'):
                    data += b'changed'
                    member.size = len(data)
                target.addfile(member, io.BytesIO(data))
        with self.assertRaisesRegex(ValueError, 'checksum manifest'):
            verify(altered)

    def test_source_symlink_is_rejected(self):
        path = self.root / FILES[0]
        path.unlink()
        path.symlink_to(self.root / FILES[1])
        with self.assertRaisesRegex(ValueError, 'Symlinks'):
            source_files(self.root)

    def test_frozen_source_changes_are_rejected(self):
        lock = self.root / 'repro/category_source.lock.json'
        lock.write_text(json.dumps([{'path': 'archived.py', 'sha256': '0' * 64}]))
        (self.root / 'repro/archived.py').write_text('changed source')
        with self.assertRaisesRegex(ValueError, 'Archived source'):
            source_files(self.root)
