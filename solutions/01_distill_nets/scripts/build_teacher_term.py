"""Teacher augmented with the "user ~ item audience" term (2026-11-14): per split,
    t17 = t16 + w_has * has + w_cold * z_cold + w_warm * z_warm
t16      teacher scores (<teacher>/<split>_scores.npy, scripts/make_teacher.py: mean of within-feed z-scores)
has, z_cold   scripts/build_nbr_xfeat.py output (<nbrx>/<split>_x.npy: cold rows with a pseudo-audience, within-cold z of
         the leave-own-feed-out cos(u, unit(P - u)), P = exposure sum + lam x K-10 neighbour audience)
z_warm   within-feed z over the warm rows of cos(unit user embedding, real audience) (multi table columns 64:192). On TRAIN
         rows this is clean: the audience model was built with --drop-shown, which removes every event of a user on an item
         shown to that user, so a row's own user is never in its candidate's audience.
Weights are in the teacher's own units (fit on val over the z-mean of nn-184 / 192 / 194-trc, 11-14: T 80 term
-0.0293 / 0.0529 / 0.0917, +0.00062 cross-fitted over the teacher). Writes <out>/<split>_scores.npy (float32).

    python -I scripts/build_teacher_term.py --teacher runs/teacher16 --nbrx /dev/shm/nbrx --multi runs/multi_clean_tables \
        --weights=-0.0293,0.0529,0.0917 --out runs/teacher17 data/compact/train_000_063 ...
"""
from pathlib import Path

import click
import numpy as np


def within_group_z(off: np.ndarray, v: np.ndarray, m: np.ndarray) -> np.ndarray:
    size = np.diff(off); n = len(size); feed = np.repeat(np.arange(n), size)
    v = np.where(m, v.astype(np.float64), 0.0); cnt = np.bincount(feed, m, n)
    mu = np.bincount(feed, v, n) / np.maximum(cnt, 1); c = np.where(m, v - mu[feed], 0.0)
    sd = np.sqrt(np.bincount(feed, c * c, n) / np.maximum(cnt, 1))
    return np.where(m, c / (sd[feed] + 1e-6), 0.0)


def warm_cos(path: str, multi: Path) -> tuple[np.ndarray, np.ndarray]:
    name = Path(path).name
    off = np.load(f"{path}/cand_off.npy"); feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
    z = np.load(multi / f"{name}_i2v.npz"); cidx = z["cand_idx"]; table = z["table"]; k = table.shape[0] - 1
    U = np.asarray(np.load(f"{path}/user_emb.npy", mmap_mode="r"), dtype=np.float32)
    U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-6)
    has = np.zeros(len(cidx), bool); cos = np.zeros(len(cidx), np.float32)
    for s in range(0, len(cidx), 4_000_000):
        r = np.arange(s, min(s + 4_000_000, len(cidx)))
        A = table[np.minimum(cidx[r], k), 64:192].astype(np.float32); na = np.linalg.norm(A, axis=1)
        h = (cidx[r] < k) & (na > 0.5); has[r] = h
        cos[r] = np.where(h, (A * U[feed[r]]).sum(1) / np.maximum(na, 1e-6), 0.0)
    return has, cos


@click.command()
@click.argument("splits", nargs=-1, required=True)
@click.option("--teacher", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--nbrx", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--multi", default="runs/multi_clean_tables", show_default=True, type=click.Path(path_type=Path, exists=True))
@click.option("--weights", required=True, help="w_has,w_cold,w_warm in the teacher's units")
@click.option("--out", required=True, type=click.Path(path_type=Path))
def main(splits, teacher, nbrx, multi, weights, out):
    w_has, w_cold, w_warm = (float(v) for v in weights.split(","))
    out.mkdir(parents=True, exist_ok=True)
    for path in splits:
        name = Path(path).name
        off = np.load(f"{path}/cand_off.npy")
        t = np.load(teacher / f"{name}_scores.npy").astype(np.float64)
        x = np.load(nbrx / f"{name}_x.npy").astype(np.float64)
        assert len(t) == len(x) == off[-1], (name, len(t), len(x), off[-1])
        hw, cw = warm_cos(path, multi)
        zw = within_group_z(off, cw, hw)
        term = w_has * x[:, 0] + w_cold * x[:, 1] + w_warm * zw
        t17 = t + term
        np.save(out / f"{name}_scores.npy", t17.astype(np.float32))
        print(f"{name}: rows {len(t)}, cold {x[:, 0].mean():.3f}, warm {hw.mean():.3f}, term sd {term.std():.4f} "
              f"(teacher sd {t.std():.3f}), corr(t16, t17) {np.corrcoef(t, t17)[0, 1]:.5f}", flush=True)


if __name__ == "__main__":
    main()
