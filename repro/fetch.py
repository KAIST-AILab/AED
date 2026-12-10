"""Download release artifacts and reject bytes that differ from the lock file."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch_one(record: dict, destination: Path) -> Path:
    name = record["filename"]
    if Path(name).name != name:
        raise ValueError("Artifact filenames must not contain directories")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / name
    if target.exists():
        if sha256(target) != record["sha256"]:
            raise ValueError(f"Checksum mismatch for {target}; remove the damaged file and retry")
        return target
    partial = target.with_name(target.name + ".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(record["url"], headers={"Range": f"bytes={offset}-"} if offset else {})
    with urllib.request.urlopen(request, timeout=120) as response:
        mode = "ab" if offset and response.status == 206 else "wb"
        with partial.open(mode) as stream:
            while block := response.read(4 * 1024**2):
                stream.write(block)
    if sha256(partial) != record["sha256"]:
        raise ValueError(f"Downloaded checksum mismatch: {name}")
    partial.replace(target)
    print(f"Verified {name}", flush=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    records = json.loads(args.lock.read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda record: fetch_one(record, args.destination), records))


if __name__ == "__main__":
    main()
