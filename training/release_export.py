"""Package the evaluation handoff and explicit training sources into one archive."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

from repro.export import PREFIX, TOKEN, verify

ROOT = Path(__file__).resolve().parents[1]
ALLOWLIST = "training/release_files.json"


def release_files(root):
    evaluation_manifest = json.loads((root / "SOURCE_MANIFEST.json").read_text())
    if evaluation_manifest["format_version"] != 1:
        raise ValueError("Unknown evaluation manifest format")
    expected = evaluation_manifest["files"]
    additions = set(json.loads((root / ALLOWLIST).read_text())) | {ALLOWLIST}
    overlap = additions & set(expected)
    if overlap:
        raise ValueError(f"Training allowlist overlaps evaluation handoff: {sorted(overlap)}")
    result = {}
    for name in sorted(set(expected) | additions):
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid source path: {name}")
        path = root / name
        if path.is_symlink() or path.resolve() != path.absolute():
            raise ValueError(f"Symlink in release path: {name}")
        data = path.read_bytes()
        if TOKEN.search(data):
            raise ValueError(f"Credential-like bytes in {name}")
        if name in expected and hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"Evaluation handoff checksum mismatch: {name}")
        result[name] = data
    return result


def export(output, root=ROOT):
    root = root.resolve()
    files = release_files(root)
    manifest = {
        "format_version": 1,
        "contents": "training_and_evaluation_source_snapshot",
        "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    files["SOURCE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for name, data in sorted(files.items()):
                    info = tarfile.TarInfo(f"{PREFIX}/{name}")
                    info.size = len(data)
                    info.mode = 0o755 if name.endswith(".sh") else 0o644
                    archive.addfile(info, io.BytesIO(data))
    return verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive) if args.verify else export(args.archive)))


if __name__ == "__main__":
    main()
