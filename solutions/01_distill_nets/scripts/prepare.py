"""Convert competition splits from parquet + memmap into the compact CSR format.

    python -I scripts/prepare.py --data data/competition --out data/compact \
        --split val --split test --split train:16 --split train:0-63
`train:16` converts the first 16 parquet parts into data/compact/train16;
`train:0-63` converts parts 0..63 into data/compact/train_000_063.
"""

import json
import time
from pathlib import Path

import click

from avito.io import convert_split


def parse(spec: str) -> tuple[str, str, slice]:
    name, _, parts = spec.partition(":")
    if not parts:
        return name, name, slice(None)
    if "-" in parts:
        first, last = map(int, parts.split("-"))
        return name, f"{name}_{first:03d}_{last:03d}", slice(first, last + 1)
    return name, f"{name}{parts}", slice(int(parts))


@click.command()
@click.option("--data", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--split", "splits", multiple=True, required=True, help="val, test, train, train:<n> or train:<a>-<b>")
def main(data: Path, out: Path, splits: tuple[str, ...]):
    for spec in splits:
        source, name, parts = parse(spec)
        start = time.time()
        meta = convert_split(data / source, out / name, parts)
        print(f"{out / name}: {json.dumps({k: v for k, v in meta.items() if k != 'parts'})} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
