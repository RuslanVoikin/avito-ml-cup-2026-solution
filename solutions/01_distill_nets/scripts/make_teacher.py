"""Z-average several rescore_nn.py --score-split outputs into one distillation teacher dir.
    python -I scripts/make_teacher.py --split data/compact/train_000_063 ... --run runs/nn-38-oof --run runs/nn-32-oof --out runs/teacher-1
Writes <out>/<chunk>_scores.npy (mean of within-feed z-scores, float32). --weight w (one per --run, default 1) makes
it a weighted sum / total weight, e.g. a GBDT-informed teacher: --run runs/teacher2 --weight 1 --run runs/gbdt-oof --weight 0.25."""
from pathlib import Path
import click
import numpy as np
from avito.io import Split


@click.command()
@click.option("--split", "splits", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--run", "runs", multiple=True, required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--weight", "weights", multiple=True, type=float, help="one per --run (default: all 1)")
@click.option("--out", type=click.Path(path_type=Path), required=True)
def main(splits, runs, weights, out):
    weights = list(weights) or [1.0] * len(runs)
    if len(weights) != len(runs):
        raise click.ClickException("give one --weight per --run")
    out.mkdir(parents=True, exist_ok=True)
    for path in splits:
        off = np.asarray(Split(path).cand_off); counts = np.diff(off)
        feed = np.repeat(np.arange(len(counts)), counts)
        total = np.zeros(int(off[-1]))
        for run, w in zip(runs, weights):
            x = np.load(run / f"{path.name}_scores.npy").astype(np.float64)
            m = np.bincount(feed, x) / counts; c = x - m[feed]
            total += w * c / (np.sqrt(np.bincount(feed, c ** 2) / counts)[feed] + 1e-6)
        np.save(out / f"{path.name}_scores.npy", (total / sum(weights)).astype(np.float32))
        print(path.name, "done", flush=True)


if __name__ == "__main__":
    main()
