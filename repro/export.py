"""Create and verify a standalone source release using an explicit file allowlist."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'appgen-aaai27'
FILES = (
    'Dockerfile.repro', 'Dockerfile.repro.dockerignore',
    'Dockerfile.emulator.repro', 'Dockerfile.emulator.repro.dockerignore',
    'benchmark/LICENSE-APACHE-2.0',
    'data/aw_category_apps.csv', 'data/aw_category_task_values.csv',
    'prompts/system_prompt_androidworld.txt',
    'scripts/setup_aw_category_emulator.sh', 'scripts/stage_aw_category_snapshots.sh',
    'eval/aw_prediction_records.py',
    *(f'eval/eval_{name}_aw.py' for name in (
        'screenspot', 'screenspot_v2', 'funcpred', 'refexp', 'vwb_ag', 'vwb_eg', 'motif')),
)
TREES = ('repro', 'benchmark/android_world')
GENERATED = {
    'README.md': b'''# AED: Adaptive Environment Design

Camera-ready checkpoint evaluation for AAAI 2027.

This standalone source package runs the released checkpoint on seven static
benchmarks, AndroidWorld, and the 50-task app-generalization suite.

Read [the evaluation instructions](repro/README.md) for host requirements,
the pinned evaluation protocol, current validation results, and known limits.

```bash
bash repro/run.sh build
# Wait for the printed tmux build session to finish successfully.
export APPGEN_GPU=0  # Choose your physical GPU; the development server uses 2.
bash repro/run.sh static --suite vwb_ag --limit 3
bash repro/run.sh android-world --tasks ContactsAddContact
bash repro/run.sh category --tasks ShoppingShoptCreateListTask
# Audit each task's environment twice without running the model:
bash repro/run.sh android-world --audit_only
bash repro/run.sh category --audit_only
# Wait for both audit.json reports to pass, then run three full repetitions:
bash repro/run.sh campaign
```

The build downloads and verifies the locked SDK and application artifacts.
The public checkpoint and benchmark data are downloaded into `.repro/` when
needed. No API token is required. Host Docker, NVIDIA drivers, tmux, and KVM
are required; model inference and Android run inside Docker.

`SOURCE_MANIFEST.json` records every packaged file's SHA-256 checksum.
Third-party AndroidWorld notices are retained in `benchmark/` and
`repro/paper_runtime/`. Historical receipts and new smoke checks are labeled
separately from completed full benchmark runs.
''',
    '.gitignore': b'.repro/\n__pycache__/\n*.pyc\n',
}
TOKEN = re.compile(rb'(?:gh[pousr]_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{25,}|sk-[A-Za-z0-9]{30,})')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_files(root=ROOT):
    root = Path(root).resolve()
    names = set(FILES)
    for tree in TREES:
        for path in (root / tree).rglob('*'):
            if path.is_file() or path.is_symlink():
                relative = path.relative_to(root)
                if '__pycache__' not in relative.parts and path.suffix != '.pyc':
                    names.add(relative.as_posix())
    result = dict(GENERATED)
    for name in sorted(names):
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f'Symlinks and paths outside the source tree are not allowed: {name}')
        data = path.read_bytes()
        if TOKEN.search(data):
            raise ValueError(f'Credential-like text found in release file: {name}')
        result[name] = data
    # Ensure the archived adapter is actually present and unchanged.
    for record in json.loads(result['repro/category_source.lock.json']):
        name = 'repro/' + record['path']
        if digest(result[name]) != record['sha256']:
            raise ValueError(f'Archived source checksum mismatch: {name}')
    return result


def create(output, root=ROOT):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    files = source_files(root)
    manifest = {'format_version': 1, 'contents': 'working_tree_source_snapshot',
                'files': {name: digest(data) for name, data in sorted(files.items())}}
    files['SOURCE_MANIFEST.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + '.partial')
    with partial.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw, filename='', mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name, data in sorted(files.items()):
                    info = tarfile.TarInfo(f'{PREFIX}/{name}')
                    info.size = len(data)
                    info.mode = 0o755 if name.endswith('.sh') else 0o644
                    archive.addfile(info, io.BytesIO(data))
    verify(partial)
    partial.replace(output)
    checksum = digest(output.read_bytes())
    output.with_name(output.name + '.sha256').write_text(f'{checksum}  {output.name}\n')
    return {'archive': str(output), 'files': len(files), 'bytes': output.stat().st_size,
            'sha256': checksum}


def verify(path):
    files = {}
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.parts[0] != PREFIX or '..' in name.parts:
                raise ValueError(f'Unsafe archive member: {member.name}')
            relative = name.relative_to(PREFIX).as_posix()
            if relative in files:
                raise ValueError(f'Duplicate archive member: {relative}')
            files[relative] = archive.extractfile(member).read()
    manifest = json.loads(files.pop('SOURCE_MANIFEST.json'))
    actual = {name: digest(data) for name, data in files.items()}
    if manifest['format_version'] != 1 or manifest['files'] != actual:
        raise ValueError('Source archive differs from its checksum manifest')
    return {'verified': True, 'files': len(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify(args.archive) if args.verify else create(args.archive), indent=2))


if __name__ == '__main__':
    main()
