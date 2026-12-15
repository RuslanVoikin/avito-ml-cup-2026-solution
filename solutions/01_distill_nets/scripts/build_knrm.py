"""Write the kernel-pooling features (avito.nn K-NRM inputs) of a split as a row-aligned feature file.

    python -I scripts/build_knrm.py --split data/compact/val --split data/compact/test

Output: data/features/<split name>_knrm.parquet, one row per candidate in split order, N_KNRM float32 columns
(per recency window: log soft counts of history events at each similarity kernel, then same-category counts),
for the GBDT rankers (`scripts/train_lgb.py --extra knrm`).
"""

from pathlib import Path

import click
import numpy as np
import polars as pl
import torch

from avito.io import Split
from avito.nn import KNRM_MU, KNRM_WINDOWS, N_KNRM, N_NUMERIC, GpuSplit


def column_names() -> list[str]:
    names = [f"knrm_w{lo}_{mu}" for lo, _ in KNRM_WINDOWS for mu in KNRM_MU]
    return names + [f"samecat_w{lo}" for lo, _ in KNRM_WINDOWS]


@click.command()
@click.option("--split", "split_paths", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--features-dir", default="data/features", show_default=True, type=click.Path(path_type=Path))
@click.option("--batch-size", default=256, show_default=True)
@click.option("--device", default="cuda", show_default=True)
def main(split_paths, features_dir: Path, batch_size: int, device: str):
    device = torch.device(device)
    features_dir.mkdir(parents=True, exist_ok=True)
    names = column_names()
    assert len(names) == N_KNRM
    for path in split_paths:
        split = Split(path)
        data = GpuSplit(split, device, knrm=True)
        out = np.zeros((int(split.cand_off[-1]), N_KNRM), dtype=np.float32)
        for feeds in data.batches(batch_size, shuffle=False):
            batch = data.batch(feeds)
            mask = batch["cand_mask"]
            rows = batch["rows"][mask].cpu().numpy()
            out[rows] = batch["numeric"][..., N_NUMERIC:N_NUMERIC + N_KNRM][mask].float().cpu().numpy()
        target = features_dir / f"{path.name}_knrm.parquet"
        pl.DataFrame({name: out[:, k] for k, name in enumerate(names)}).write_parquet(target)
        print(f"{target}: {out.shape}", flush=True)
        del data
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
