"""Test predictions from saved weights: runs/<name>/model.pt -> runs/<name>/submission.parquet (the same code path as training: the network
is built from the config saved in model.pt, the test split from the caches with the inputs of that config).

    python predict.py RUN [RUN ...]            # every RUN is a folder under runs/ with model.pt
"""
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

import finetune_val
import train_nn

for name in sys.argv[1:]:
    folder = train_nn.RUNS / name
    saved = torch.load(folder / "model.pt", map_location="cuda", weights_only=False)
    config = saved["config"]
    finetune_val.configure(config)
    model = train_nn.build(config).cuda()
    problems = model.load_state_dict(saved["state_dict"], strict=False)
    assert not problems.unexpected_keys and set(problems.missing_keys) <= {"edges"}, problems
    tested = finetune_val.val_split(config, "test")
    submission = pl.DataFrame({"feed_id": np.repeat(tested.feed_id, tested.sizes), "item_id": tested.item_id,
                               "score": train_nn.predict(model, tested, config["tokens"]).astype(np.float32)})
    target = folder / "submission.parquet"
    submission.write_parquet(f"{target}.partial", compression="zstd")
    os.replace(f"{target}.partial", target)
    print(f"{name}: {submission.height} test rows -> {target}", flush=True)
    del model, saved, tested
    torch.cuda.empty_cache()
