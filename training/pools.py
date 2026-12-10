"""Download, verify, and audit the pinned AppGen environment splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from training.inputs import LOCKS, file_digest, load_lock, verify


def inventory(name):
    lock = load_lock("pools")
    expected = lock["inventories"][name]
    data = gzip.decompress((LOCKS / expected["filename"]).read_bytes())
    if hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"Invalid {name} environment inventory checksum")
    entries = {}
    for line in data.decode("utf-8").splitlines():
        path, size, digest = line.split("\t")
        algorithm = "sha256" if len(digest) == 64 else "git_sha1"
        entries[path] = {"size": int(size), algorithm: digest}
    if len(entries) != expected["files"]:
        raise ValueError(f"Invalid {name} environment inventory count")
    return lock | {"files": entries}


def describe_graphs(roots):
    graphs = set()
    for root in set(roots):
        if not root.is_dir():
            raise FileNotFoundError(root)
        graphs.update(path.resolve() for path in root.rglob("ui_structure.json"))
    if not graphs:
        raise ValueError(f"No environment graphs under {roots}")
    identities = set()
    graph_images = {}
    task_count = 0
    for path in sorted(graphs):
        graph = json.loads(path.read_text(encoding="utf-8"))
        pages, tasks = graph["pages"], graph["tasks"]
        if not isinstance(pages, dict) or not pages or not isinstance(tasks, list) or not tasks:
            raise ValueError(f"Invalid graph geometry in {path}")
        for page in pages.values():
            if image := page.get("image"):
                image_path = (path.parent / image).resolve()
                if not image_path.is_relative_to(path.parent) or not image_path.is_file():
                    raise ValueError(f"Missing or external screenshot {image!r} in {path}")
                graph_images[image_path] = path
        task_count += len(tasks)
        identities.add(file_digest(path, "sha256"))
    return identities, graphs, graph_images, task_count


def validate_splits(train_roots, heldout_root):
    train, train_graphs, _, train_count = describe_graphs(train_roots)
    heldout, heldout_graphs, _, heldout_count = describe_graphs([heldout_root])
    if train & heldout or train_graphs & heldout_graphs:
        raise ValueError("Training and held-out splits share identical environment graphs")
    if (len(heldout_graphs), heldout_count) != (30, 107):
        raise ValueError(f"Expected 30 held-out graphs / 107 tasks, got {len(heldout_graphs)}/{heldout_count}")
    return {
        "train_environments": len(train_graphs), "train_tasks": train_count,
        "heldout_environments": len(heldout_graphs), "heldout_tasks": heldout_count,
    }


def fetch(lock, root):
    from huggingface_hub import hf_hub_download

    def download(name):
        hf_hub_download(
            lock["repo"], name, repo_type="dataset", revision=lock["revision"], local_dir=root,
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(download, lock["files"]):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fetch", "verify", "audit"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--split", choices=("train", "heldout", "both"), default="both")
    args = parser.parse_args()
    root = args.directory
    if args.action == "audit":
        print(json.dumps(validate_splits(
            [root / name for name in ("preload_v5", "grpo_env_pool_v5")], root / "eval_v1_30",
        )))
        return
    for name in (("train", "heldout") if args.split == "both" else (args.split,)):
        lock = inventory(name)
        if args.action == "fetch":
            fetch(lock, root)
        verify(lock, root)
        print(json.dumps({"split": name, "revision": lock["revision"], "files": len(lock["files"])}))


if __name__ == "__main__":
    main()
