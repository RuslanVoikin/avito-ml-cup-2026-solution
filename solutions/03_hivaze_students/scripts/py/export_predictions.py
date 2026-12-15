"""The val and test scores of the 8 students and their 8 polished versions as parquet (feed_id, item_id, score) in the folders the blend reads.
    python -I export_predictions.py --out DIR          (from the folder of the open solution)"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.paths import path

FOLDERS = {"hz_stage1": ["hz_s961", "hz_s961f"], "hz_h3": ["hz_s962", "hz_s962f"], "hz_stage1b": ["hz_p961", "hz_p961f"], "hz_h4": ["hz_p962", "hz_p962f"],
           "hz_hstale": ["hz_s961_pol", "hz_s962_pol", "hz_s961f_pol", "hz_s962f_pol"], "hz_hlight": ["hz_p961_pol", "hz_p962_pol", "hz_p961f_pol", "hz_p962f_pol"]}
ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
out = ap.parse_args().out
for split in ("val", "test"):
    feeds = read_feeds(split)
    keys = {"feed_id": np.repeat(feeds["feed_id"].to_numpy(), feeds["M"].to_numpy()).astype(np.int32),
            "item_id": np.asarray(read_flat(split, "cand_item_id")).astype(np.int32)}
    for folder, members in FOLDERS.items():
        (out / folder).mkdir(parents=True, exist_ok=True)
        for m in members:
            score = np.load(path("outputs.runs") / "predictions" / f"nn_{m}_trainonly_{split}.npy").astype(np.float32)
            assert len(score) == len(keys["item_id"]) and np.isfinite(score).all(), (m, split)
            pl.DataFrame({**keys, "score": score}).write_parquet(out / folder / f"{m}_{split}.parquet")
    print(f"{split}: {sum(map(len, FOLDERS.values()))} files, {len(keys['item_id']):,} rows each")
