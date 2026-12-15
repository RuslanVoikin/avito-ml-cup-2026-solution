"""Find the randomized ("val-like") feeds hidden inside train (research round 15, prototype).

Val and test hold only randomized impressions; train mixes them, unmarked, with production-ordered feeds.
Earlier detectors looked for a second mode in ONE position statistic and found none. This one
uses val itself as the positive class:

  step 1 (no positions)  feed-level classifier "val feed vs train feed" on position-free statistics of the candidate set
                         (user-candidate cosine, f1-f5 quantiles, category mix, M, H, anonymous) -> P(val-like) for
                         every train feed, out of fold. Train16 check: AUC 0.94; val / test score alike (mean 0.49).
  step 2 (positions)     purity report: within-feed correlation of the display position with f1 / f3 / f4 / f5 /
                         user-candidate cosine per bin of P. Production feeds: -0.09 / -0.08 / +0.10 / -0.03 / -0.08;
                         randomized feeds: 0 for every signal (train16: all of them within +-0.005 above P 0.7).

Outputs in --out:  <split name>_randp.npy (float32 per feed, train splits), val_randp.npy / test_randp.npy (out of fold /
fold mean, for reference), report.txt, and with --xfeat also <split name>_x.npy = ONE per-candidate column in the
train_nn.py --xfeat-dir layout: a hard domain flag (train rows: 1.0 if the feed's P > --flag-threshold else 0.0;
val / test rows: 1.0, all their feeds are randomized whatever their own P) for a domain-input gate.

    python -I runs/proposals/r15_randomized_feeds.py --out runs/randp --val data/compact/val --test data/compact/test \
        --train data/compact/train_000_063 data/compact/train_064_127 ... [--xfeat] [--sample 100000]

Tested locally on data/compact/train16 only (98K feeds); memory there ~1.5 GB. On the box run it with `nice -n 19`.
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

FOLDS = 5
BINS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]


def feed_features(split_dir: str, block: int = 4000) -> tuple[list[str], np.ndarray]:
    """Position-free statistics of each feed's candidate set (49 columns)."""
    load = lambda name: np.load(f"{split_dir}/{name}.npy", mmap_mode="r")
    cand_off = np.asarray(load("cand_off")); sizes = np.diff(cand_off); n_feeds = len(sizes)
    feed_of_row = np.repeat(np.arange(n_feeds), sizes)
    hist_len = np.diff(np.asarray(load("hist_off")))
    numeric = np.asarray(load("cand_f")).astype(np.float32); category = np.asarray(load("cand_cat")).astype(np.int64)
    cand_emb = np.asarray(load("cand_emb")); user_emb = load("user_emb"); emb_table = load("emb")
    cosine = np.full(len(feed_of_row), np.nan, np.float32)
    for first in range(0, n_feeds, block):  # user-candidate cosine, block by block (the embedding table stays on disk)
        last = min(n_feeds, first + block); lo, hi = cand_off[first], cand_off[last]
        idx = cand_emb[lo:hi]; has = idx >= 0; uniq = np.unique(idx[has])
        vecs = np.asarray(emb_table[uniq]).astype(np.float32)[np.searchsorted(uniq, idx[has])]
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-6
        users = np.asarray(user_emb[first:last]).astype(np.float32); users /= np.linalg.norm(users, axis=1, keepdims=True) + 1e-6
        part = np.full(hi - lo, np.nan, np.float32); part[has] = (vecs * users[feed_of_row[lo:hi][has] - first]).sum(1)
        cosine[lo:hi] = part
    columns = {"M": sizes.astype(np.float32), "H": hist_len.astype(np.float32),
               "anon": (np.asarray(load("user_id")) == 0).astype(np.float32),
               "noemb": (np.bincount(feed_of_row, cand_emb < 0, n_feeds) / sizes).astype(np.float32)}

    def aggregate(name: str, values: np.ndarray) -> None:
        present = ~np.isnan(values); count = np.maximum(np.bincount(feed_of_row, present, n_feeds), 1); filled = np.nan_to_num(values)
        mean = np.bincount(feed_of_row, filled, n_feeds) / count
        var = np.bincount(feed_of_row, filled ** 2 * present, n_feeds) / count - mean ** 2
        columns[name + "_mean"] = mean.astype(np.float32); columns[name + "_std"] = np.sqrt(np.maximum(var, 0)).astype(np.float32)
        ordered = values[np.lexsort((np.where(present, values, np.inf), feed_of_row))]
        for q in (0.1, 0.5, 0.9):
            at = cand_off[:-1] + np.minimum((q * (count - 1)).astype(np.int64), sizes - 1)
            columns[name + "_q%d" % int(q * 100)] = ordered[at].astype(np.float32)
        columns[name + "_max"] = ordered[cand_off[:-1] + count.astype(np.int64) - 1].astype(np.float32)
        columns[name + "_min"] = ordered[cand_off[:-1]].astype(np.float32)

    for j in range(5):
        aggregate("f%d" % (j + 1), numeric[:, j].astype(np.float64))
    aggregate("cos", cosine.astype(np.float64))
    key = feed_of_row * 256 + (category & 255); uniq_key, key_count = np.unique(key, return_counts=True)
    key_feed = uniq_key // 256; share = key_count / sizes[key_feed]
    columns["ncat"] = np.bincount(key_feed, minlength=n_feeds).astype(np.float32)
    columns["cat_ent"] = np.bincount(key_feed, -share * np.log(share), n_feeds).astype(np.float32)
    columns["cat_max"] = np.maximum.reduceat(share, np.searchsorted(key_feed, np.arange(n_feeds))).astype(np.float32)
    names = sorted(columns)
    return names, np.stack([columns[c] for c in names], 1)


def position_signatures(split_dir: str) -> dict[str, np.ndarray]:
    """Per-feed correlation of the display rank with the within-feed rank of f1 / f3 / f4 / f5 (train splits only)."""
    load = lambda name: np.load(f"{split_dir}/{name}.npy", mmap_mode="r")
    cand_off = np.asarray(load("cand_off")); sizes = np.diff(cand_off); n_feeds = len(sizes); n_rows = cand_off[-1]
    feed_of_row = np.repeat(np.arange(n_feeds), sizes)

    def rank_in_feed(values: np.ndarray) -> np.ndarray:
        order = np.lexsort((values, feed_of_row)); rank = np.empty(n_rows, np.float64)
        rank[order] = np.arange(n_rows) - cand_off[:-1][feed_of_row[order]]
        return rank

    def corr_in_feed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        da = a - (np.bincount(feed_of_row, a, n_feeds) / sizes)[feed_of_row]; db = b - (np.bincount(feed_of_row, b, n_feeds) / sizes)[feed_of_row]
        return np.bincount(feed_of_row, da * db, n_feeds) / np.sqrt(np.bincount(feed_of_row, da ** 2, n_feeds) * np.bincount(feed_of_row, db ** 2, n_feeds) + 1e-12)

    display = rank_in_feed(np.asarray(load("cand_pos")).astype(np.int64)); numeric = np.asarray(load("cand_f"))
    return {name: corr_in_feed(rank_in_feed(numeric[:, j]), display) for name, j in (("f1", 0), ("f3", 2), ("f4", 3), ("f5", 4))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", default="data/compact/val")
    ap.add_argument("--test", default="data/compact/test")
    ap.add_argument("--train", nargs="+", required=True, help="compact train splits (with cand_pos)")
    ap.add_argument("--sample", type=int, default=100000, help="train feeds used to fit the classifier (all are scored); keep ~7 x the val feeds so that P is on the scale of the round-15 numbers")
    ap.add_argument("--xfeat", action="store_true", help="also write <split>_x.npy for train_nn.py --xfeat-dir")
    ap.add_argument("--flag-threshold", type=float, default=0.5, help="train feeds above it get the domain flag 1 (read the purity in report.txt)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)

    names, x_val = feed_features(args.val); _, x_test = feed_features(args.test)
    x_train = [feed_features(path)[1] for path in args.train]
    n_train = [len(x) for x in x_train]; x_all = np.concatenate(x_train)
    fit_idx = np.sort(rng.choice(len(x_all), min(args.sample, len(x_all)), replace=False))
    fold_train = np.arange(len(x_all)) % FOLDS; fold_val = np.arange(len(x_val)) % FOLDS
    p_train = np.zeros(len(x_all)); p_val = np.zeros(len(x_val)); p_test = np.zeros(len(x_test))
    for k in range(FOLDS):  # a feed is scored only by a model that never saw it
        tr = fit_idx[fold_train[fit_idx] != k]
        x_fit = np.concatenate([x_all[tr], x_val[fold_val != k]]); y_fit = np.r_[np.zeros(len(tr)), np.ones(int((fold_val != k).sum()))]
        model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, min_child_samples=50, verbose=-1).fit(x_fit, y_fit)
        p_train[fold_train == k] = model.predict_proba(x_all[fold_train == k])[:, 1]
        p_val[fold_val == k] = model.predict_proba(x_val[fold_val == k])[:, 1]
        p_test += model.predict_proba(x_test)[:, 1] / FOLDS
    # P depends on the train : val ratio of the fit sample (here len(fit_idx) : len(val)); the bins below were read at 98K : 14K
    lines = [f"fit sample {len(fit_idx)} train feeds vs {len(x_val)} val feeds; mean P: train {p_train.mean():.3f} val {p_val.mean():.3f} test {p_test.mean():.3f}"]
    sig = {}
    for path in args.train:
        for name, values in position_signatures(path).items():
            sig.setdefault(name, []).append(values)
    sig = {name: np.concatenate(parts) for name, parts in sig.items()}
    long_feed = np.concatenate([np.diff(np.load(f"{path}/cand_off.npy")) for path in args.train]) >= 20
    lines.append("P bin        train feeds   share of val in bin | mean corr(display rank, x) on feeds with M >= 20: " + "  ".join("%7s" % k for k in sig))
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        g = (p_train >= lo) & (p_train < hi); gl = g & long_feed
        lines.append("%.2f-%.2f %12d   %.4f              | %s" % (lo, hi, g.sum(), np.mean((p_val >= lo) & (p_val < hi)),
                     "  ".join("%+7.4f" % (np.nanmean(sig[k][gl]) if gl.any() else np.nan) for k in sig)))
    lines.append("randomized feeds show 0 in every column; read the purity of a threshold from the f1 / f3 columns (bin value / first-bin value = production share)")
    (out / "report.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))

    start = 0
    for path, n in zip(args.train, n_train):
        p = p_train[start:start + n].astype(np.float32); start += n
        np.save(out / f"{Path(path).name}_randp.npy", p)
        if args.xfeat:
            flag = (p > args.flag_threshold).astype(np.float32)
            np.save(out / f"{Path(path).name}_x.npy", np.repeat(flag, np.diff(np.load(f"{path}/cand_off.npy")))[:, None])
    np.save(out / f"{Path(args.val).name}_randp.npy", p_val.astype(np.float32)); np.save(out / f"{Path(args.test).name}_randp.npy", p_test.astype(np.float32))
    if args.xfeat:
        for path in (args.val, args.test):
            np.save(out / f"{Path(path).name}_x.npy", np.ones((int(np.load(f"{path}/cand_off.npy")[-1]), 1), np.float32))


if __name__ == "__main__":
    main()
