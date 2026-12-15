"""Semantic-ID codebooks: residual k-means over item content vectors (Singh et al., RecSys 2024, "Better
Generalization with Semantic IDs"), for `train_nn.py --sid`.

    python -I scripts/build_sid.py --split data/compact/train16 --levels 1024,1024 --out data/sid_1024x1024.npz

Level 1 clusters the unit item vectors of the split's embedding table; every further level clusters the residuals
of the previous one. The network computes each token's codes on the fly (nearest centroid per level) and adds
learned code embeddings to its item representation: memorization of item clusters that carries over to new listings
with the same codes (item ids churn, content vectors do not).
"""

import json
from pathlib import Path

import click
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from avito.io import Split


@click.command()
@click.option("--split", "split_path", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--levels", default="1024,1024", show_default=True, help="codebook sizes, one per level")
@click.option("--sample", default=600_000, show_default=True, help="item vectors used to fit the codebooks")
@click.option("--seed", default=0, show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(split_path: Path, levels: str, sample: int, seed: int, out: Path):
    sizes = [int(k) for k in levels.split(",")]
    emb = np.asarray(Split(split_path).emb)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(emb), size=min(sample, len(emb)), replace=False)
    x = emb[np.sort(rows)].astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x[norm[:, 0] > 0] / norm[norm[:, 0] > 0]
    codebooks, residual, report = [], x, []
    for level, k in enumerate(sizes):
        km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, max_iter=100, random_state=seed + level)
        assign = km.fit_predict(residual)
        centers = km.cluster_centers_.astype(np.float32)
        residual = residual - centers[assign]
        used = np.bincount(assign, minlength=k)
        report.append({"level": level, "k": k, "used": int((used > 0).sum()), "max_share": round(float(used.max() / len(assign)), 4),
                       "residual_norm": round(float(np.linalg.norm(residual, axis=1).mean()), 4)})
        print(json.dumps(report[-1]), flush=True)
        codebooks.append(centers)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, levels=np.array(sizes), **{f"level{i}": c for i, c in enumerate(codebooks)})
    print(json.dumps({"out": str(out), "vectors": len(x), "levels": sizes}), flush=True)


if __name__ == "__main__":
    main()
