"""Round 27 helper: exact emulator of the c89n blend pipeline around blend 124 (#114).

final(members) = within_z(group(members)) + REST, where
  group = feed_zscores(mean_j w_j z_j(NN) + [history < 20] * 0.2 * mean z(GBDT))      (scripts/blend_fixed.py, sample std)
  REST  = final_124 - within_z(group_124): post terms (chg / views / it_ctr / fp, halved by halfpop), exposure, T15s at
          scale s and the T15n increment at w_n, leak rows (+100 on test) - all additive and, for changes inside a
          family at constant family shares, independent of the member list (s and w_n move by < 0.01).
"""
import numpy as np

R = "/work/avito_ml_cup"
FAMILIES = {"HEADS": ["nn-292", "nn-294"], "F5R": ["nn-311", "nn-313"],
            "F5N": ["nn-312", "nn-314", "nn-401", "nn-402", "nn-403", "nn-404"], "S31": ["nn-331", "nn-332", "nn-333", "nn-334"]}
SHARES = {"HEADS": 0.2, "F5R": 0.2, "F5N": 0.2, "S31": 0.4}
GBDT = ["lgb-c0123-c1n", "r1-c0-c1leak0", "r1-c0-c1"]
BLEND_124 = "blend-124-123-halfpop"


class SplitData:
    def __init__(self, split: str, extra_members=()):
        p = f"{R}/data/compact/{split}"
        self.split = split
        self.off = np.load(f"{p}/cand_off.npy").astype(np.int64)
        self.sizes = np.diff(self.off); self.n = len(self.sizes)
        self.feed = np.repeat(np.arange(self.n), self.sizes)
        self.hist_len = np.diff(np.load(f"{p}/hist_off.npy"))
        self.ts = np.load(f"{p}/timestamp.npy").astype(np.int64)
        self.name = f"{split}_scores.npy"
        self.z = {}
        for fam in FAMILIES.values():
            for m in fam:
                self.z[m] = self.feed_z(np.load(f"{R}/runs/remote/{m}-snap/{self.name}")).astype(np.float32)
        for m in extra_members:
            self.z[m] = self.feed_z(np.load(f"{R}/runs/remote/{m}-snap/{self.name}")).astype(np.float32)
        gb = np.mean([self.feed_z(np.load(f"{R}/runs/remote/{g}/{self.name}")) for g in GBDT], axis=0)
        self.gb = (np.where(self.hist_len < 20, 0.2, 0.0)[self.feed] * gb).astype(np.float32)
        self.final124 = np.load(f"{R}/runs/{BLEND_124}/{self.name}").astype(np.float64)
        self.rest = self.final124 - self.within_z(self.group(weights_124()))

    def feed_z(self, score):
        """scripts/blend_fixed.py feed_zscores: sample std (ddof 1) + 1e-9"""
        s = np.asarray(score, np.float64)
        c = s - (np.bincount(self.feed, s, self.n) / self.sizes)[self.feed]
        sd = np.sqrt(np.bincount(self.feed, c * c, self.n) / np.maximum(self.sizes - 1, 1))
        return c / (sd[self.feed] + 1e-9)

    def within_z(self, x):
        """jobs/local/post16.py within_z: population std + 1e-9"""
        x = np.nan_to_num(np.asarray(x, np.float64))
        c = x - (np.bincount(self.feed, x, self.n) / self.sizes)[self.feed]
        return c / (np.sqrt(np.bincount(self.feed, c * c, self.n) / self.sizes)[self.feed] + 1e-9)

    def group(self, weights: dict):
        total = sum(weights.values())
        s = np.zeros(len(self.feed))
        for m, w in weights.items():
            s += (w / total) * self.z[m]
        return self.feed_z(s + self.gb)

    def final(self, weights: dict):
        return self.within_z(self.group(weights)) + self.rest


def weights_124():
    return family_weights({f: list(m) for f, m in FAMILIES.items()})


def family_weights(members_by_family: dict, shares: dict | None = None):
    """equal weights inside each family, family shares as in 124 (or `shares`)"""
    shares = shares or SHARES
    w = {}
    for fam, members in members_by_family.items():
        for m in members:
            w[m] = w.get(m, 0.0) + shares[fam] / len(members)
    return w


def log_rank(data: SplitData, y, scores):
    order = np.lexsort((-scores, data.feed)); rank = np.empty(len(scores)); rank[order] = np.arange(len(scores)) - data.off[:-1][data.feed[order]]
    npos = np.maximum(np.bincount(data.feed, y, data.n), 1)
    return np.bincount(data.feed, y * -np.log1p(rank), data.n) / npos
