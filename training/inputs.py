"""Acquire immutable Hub snapshots or verify the same inputs from local storage."""

import argparse
import hashlib
import json
from pathlib import Path

LOCKS = Path(__file__).with_name("locks")


def load_lock(name):
    return json.loads((LOCKS / f"{name}.json").read_text())


def file_digest(path, algorithm):
    if algorithm == "git_sha1":
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    else:
        digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(lock, directory):
    for name, record in lock["files"].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != record["size"]:
            raise ValueError(f"Missing file or unexpected size: {path}")
        algorithm = "sha256" if "sha256" in record else "git_sha1"
        if file_digest(path, algorithm) != record[algorithm]:
            raise ValueError(f"Checksum mismatch: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify"))
    parser.add_argument("input", choices=("base", "sft", "ngc"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    lock = load_lock(args.input)
    if args.action == "fetch":
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=lock["repo"],
            repo_type=lock["type"],
            revision=lock["revision"],
            allow_patterns=list(lock["files"]),
            local_dir=args.directory,
        )
    verify(lock, args.directory)
    print(json.dumps({
        "input": args.input,
        "repo": lock["repo"],
        "revision": lock["revision"],
        "verified_files": len(lock["files"]),
    }))


if __name__ == "__main__":
    main()
