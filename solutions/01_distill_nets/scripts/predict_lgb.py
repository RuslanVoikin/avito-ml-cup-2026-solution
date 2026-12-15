"""Score splits with a trained LightGBM run (scripts/train_lgb.py model.txt): <out>/<split>_scores.npy.

    python -I scripts/predict_lgb.py --run runs/r1-c0-c1 --split data/compact/train_064_127 --extra c1 --out runs/gbdt-oof

Used for out-of-fold GBDT logits on train chunks the model did not see (a GBDT-informed distillation teacher).

GBDT slot of the final blends (code-submission path, 2026-11-20): the three members are scored as
    python -I scripts/predict_lgb.py --run runs/lgb-c0123-c1n --split data/compact/val --split data/compact/test --extra c1 --zero leak_later --out runs/lgb-c0123-c1n
    python -I scripts/predict_lgb.py --run runs/r1-c0-c1      --split data/compact/val --split data/compact/test --extra c1 --out runs/r1-c0-c1
    python -I scripts/predict_lgb.py --run runs/r1-c0-c1leak  --split data/compact/val --split data/compact/test --extra c1 --zero leak_later --out runs/r1-c0-c1leak0
(lgb-c0123-c1n was trained with train_lgb.py --nuisance leak_later, which zeroes the column for val / test the same way; r1-c0-c1leak was
trained without it, so its leak-free scores need --zero.) The c1 features of val / test must be built by scripts/build_collab.py against
ALL train chunks (data/compact/train_*_*), as on the GPU box; caches built against a train subset give different item statistics.
"""

import json
import time
from pathlib import Path

import click
import lightgbm as lgb
import numpy as np
import polars as pl

from avito.features import load_features


@click.command()
@click.option("--run", "run_dir", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--extra", multiple=True, default=["c1"], show_default=True)
@click.option("--threads", default=12, show_default=True)
@click.option("--zero", "zero_cols", multiple=True,
              help="feature columns set to 0 before predicting, as train_lgb.py --nuisance does for val / test (e.g. leak_later: "
                   "runs/r1-c0-c1leak0 = runs/r1-c0-c1leak scored with --zero leak_later)")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(run_dir: Path, splits, extra, threads: int, zero_cols, out: Path):
    booster = lgb.Booster(model_file=str(run_dir / "model.txt"))
    names = booster.feature_name()
    missing = [c for c in zero_cols if c not in names]
    if missing:
        raise click.ClickException(f"--zero columns not used by the model: {missing}")
    out.mkdir(parents=True, exist_ok=True)
    for path in splits:
        started = time.time()
        frame = load_features(path, columns=names, extra=extra)
        if zero_cols:
            frame = frame.with_columns(pl.col(c) * 0 for c in zero_cols)
        scores = booster.predict(frame.select(names).to_arrow(), num_threads=threads).astype(np.float32)
        np.save(out / f"{path.name}_scores.npy", scores)
        print(json.dumps({"split": path.name, "rows": len(scores), "seconds": round(time.time() - started, 1)}), flush=True)


if __name__ == "__main__":
    main()
