"""Create inert visual parquet rows for verl's AppGen row geometry."""

import argparse
from io import BytesIO
from pathlib import Path


def make_rows(directory, train_count, val_count):
    import pyarrow as pa
    from pyarrow import parquet
    from PIL import Image

    image = BytesIO()
    Image.new("RGB", (56, 56)).save(image, format="PNG")
    directory.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", train_count), ("test", val_count)):
        if count < 1:
            raise ValueError("Row count must be positive")
        rows = [{
            "data_source": "visual",
            "prompt": [{"role": "user", "content": "<image>"}],
            "images": [{"bytes": image.getvalue()}],
            "ability": "agent",
            "extra_info": {"split": split, "index": index},
        } for index in range(count)]
        parquet.write_table(pa.Table.from_pylist(rows), directory / f"{split}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("train_count", type=int)
    parser.add_argument("val_count", type=int)
    args = parser.parse_args()
    make_rows(args.directory, args.train_count, args.val_count)
