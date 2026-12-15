"""hz_regroup_build (27.11, step 1 of research_1123 «Дополнение 19–20»): regrouped GitHub-family files for merge_blend.py.

    flock runs/agents/heavy.lock nice -n 10 .venv/bin/python -I runs/agents/research_1123/hz_regroup_build.py [OUT_DIR]

The 8 students (2 seeds × full / popularity-light × as is / + our f5n columns) are z-scored within feed; type means as in P51:
    all8    = ((full + full_f5) + (light + light_f5) / 2) / 3      (= hz8w, full : light = 2 : 1)
    f5_only = (2 · full_f5 + light_f5) / 3,   as_is = (2 · full + light) / 3
Groups written (val + test, compact row order, feed_id / item_id / score float64, re-standardised within feed):
    hzr_later : rows whose listing is shown again later in the same split take f5_only, the other rows all8 (P51 "row hybrid: rows
                with a later show from f5 students"; val vs all 8 +0.00014 ± 0.00022)
    hz31      : (3 · f5_only + as_is) / 4 (P51 "weights 3 : 1 for f5 students"; val +0.00023 ± 0.00021)
    hzf5      : f5_only (reference only)
The later-show flag uses only the split's own candidate lists (item, feed time), exactly as P51 and our f5-echo terms do.
Also prints the share of later-show rows (val; test public = first 30 % of feeds by time, private = the rest) and the P51 check
(mix with our record 126 at s 0.3 on val, paired against all 8) so the build can be compared with p51_hz_row_hybrid.log.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/work/avito_ml_cup")
sys.path.insert(0, str(ROOT / "src"))
from avito.metric import ndcg_per_feed  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/merge_hz"
STUDENTS = {"full": ["hz_stage1/hz_s961", "hz_h3/hz_s962"], "full_f5": ["hz_stage1/hz_s961f", "hz_h3/hz_s962f"],
            "light": ["hz_stage1b/hz_p961", "hz_h4/hz_p962"], "light_f5": ["hz_stage1b/hz_p961f", "hz_h4/hz_p962f"]}
RECORD_126 = ROOT / "runs/blend-237-main-120tpol0.05/val_scores.npy"


class Split:
    def __init__(self, name):
        base = ROOT / "data/compact" / name
        self.name = name
        self.off = np.load(base / "cand_off.npy").astype(np.int64)
        self.sizes = np.diff(self.off)
        self.n = len(self.sizes)
        self.feed = np.repeat(np.arange(self.n), self.sizes)
        self.fid = np.repeat(np.load(base / "feed_id.npy").astype(np.int64), self.sizes)
        self.item = np.load(base / "cand_item.npy").astype(np.int64)
        self.stamp = np.load(base / "timestamp.npy").astype(np.int64)
        user = np.load(base / "user_id.npy").astype(np.int64)
        by_user = np.lexsort((self.stamp, user))
        last = np.zeros(self.n, bool)
        last[by_user] = np.r_[user[by_user][1:] != user[by_user][:-1], True]
        self.scored = (user != 0) & last
        rank = np.argsort(np.argsort(self.stamp, kind="stable"), kind="stable")
        self.public_feed = rank < 0.3 * self.n

    def z(self, values):
        centred = values - (np.bincount(self.feed, values, self.n) / self.sizes)[self.feed]
        return centred / (np.sqrt(np.bincount(self.feed, centred * centred, self.n) / self.sizes)[self.feed] + 1e-9)

    def member(self, stem, md5):
        path = ROOT / "runs" / f"{stem}_{self.name}.parquet"
        md5[str(path.relative_to(ROOT))] = hashlib.md5(path.read_bytes()).hexdigest()[:8]
        table = pl.read_parquet(path, columns=["feed_id", "item_id", "score"])
        theirs = (table["feed_id"].to_numpy().astype(np.int64) << 32) | table["item_id"].to_numpy().astype(np.int64)
        ours = (self.fid << 32) | self.item
        score = table["score"].to_numpy().astype(np.float64)
        if len(theirs) != len(ours):
            raise SystemExit(f"{path}: {len(theirs)} rows, the split has {len(ours)}")
        a, b = np.argsort(ours, kind="stable"), np.argsort(theirs, kind="stable")
        if not np.array_equal(ours[a], theirs[b]):
            raise SystemExit(f"{path}: keys differ from the split's")
        out = np.empty(len(ours))
        out[a] = score[b]
        if not np.isfinite(out).all():
            raise SystemExit(f"{path}: non-finite scores")
        return out

    def later_show(self):
        """True where the same listing appears in a candidate list with a strictly later feed time in this split."""
        key = (self.item << 33) | (self.stamp[self.feed] - self.stamp.min())
        sorted_key = np.sort(key, kind="stable")
        right = np.searchsorted(sorted_key, key, "right")
        group_end = np.searchsorted(sorted_key, (self.item + 1) << 33, "left")
        return (group_end - right) > 0


meta = {"tool": "runs/agents/research_1123/hz_regroup_build.py", "students": STUDENTS, "md5": {}, "outputs": {}}
for name in ("val", "test"):
    sp = Split(name)
    zs = {kind: np.mean([sp.z(sp.member(stem, meta["md5"])) for stem in stems], 0) for kind, stems in STUDENTS.items()}
    all8 = ((zs["full"] + zs["full_f5"]) + (zs["light"] + zs["light_f5"]) / 2) / 3
    f5_only = (2 * zs["full_f5"] + zs["light_f5"]) / 3
    as_is = (2 * zs["full"] + zs["light"]) / 3
    later = sp.later_show()
    rows_public = sp.public_feed[sp.feed]
    if name == "val":
        print(f"val: later-show rows {later.mean():.3f}")
    else:
        print(f"test: later-show rows {later.mean():.3f} (public part {later[rows_public].mean():.3f}, private part {later[~rows_public].mean():.3f})")
    groups = {"hzr_later": sp.z(np.where(later, f5_only, all8)), "hz31": sp.z((3 * f5_only + as_is) / 4), "hzf5": sp.z(f5_only),
              "hz8w_check": sp.z(all8)}
    for gname, values in groups.items():
        if gname.endswith("_check"):
            continue
        path = OUT / f"{gname}_{name}.parquet"
        pl.DataFrame({"feed_id": sp.fid.astype(np.int32), "item_id": sp.item.astype(np.int32), "score": values}).write_parquet(path)
        meta["outputs"][str(path.relative_to(ROOT))] = hashlib.md5(path.read_bytes()).hexdigest()[:8]
    # the earlier hz8w file must equal all8 up to the re-standardisation (same members, same weights)
    old = pl.read_parquet(OUT / f"hz8w_{name}.parquet", columns=["feed_id", "item_id", "score"])
    old_key = (old["feed_id"].to_numpy().astype(np.int64) << 32) | old["item_id"].to_numpy().astype(np.int64)
    if np.array_equal(old_key, (sp.fid << 32) | sp.item):
        print(f"   {name}: max |z(hz8w) − z(all8)| = {np.abs(sp.z(old['score'].to_numpy().astype(np.float64)) - groups['hz8w_check']).max():.2e}")
    for gname in ("hzr_later", "hz31", "hzf5"):
        c = np.bincount(sp.feed, groups[gname] * groups["hz8w_check"], sp.n) / sp.sizes
        print(f"   {name}: within-feed corr {gname} vs all 8 (scored feeds) {c[sp.scored].mean():.4f}")
    if name == "val":
        y = np.load(ROOT / "data/compact/val/cand_target.npy").astype(np.float64)
        ours = sp.z(np.load(RECORD_126).astype(np.float64))
        ref = ndcg_per_feed(sp.off, y, ours + 0.3 * (groups["hz8w_check"] - ours))
        base = ndcg_per_feed(sp.off, y, ours)
        print(f"   P51 check, record 126 + group at s 0.3 (scored-like feeds): all 8 {(ref - base)[sp.scored].mean():+.5f}")
        for gname in ("hzr_later", "hz31", "hzf5"):
            d = ndcg_per_feed(sp.off, y, ours + 0.3 * (groups[gname] - ours)) - ref
            print(f"      {gname:10s} vs all 8: {d[sp.scored].mean():+.5f} ± {d[sp.scored].std(ddof=1) / np.sqrt(sp.scored.sum()):.5f}")
(OUT / "hz_regroup.json").write_text(json.dumps(meta, indent=1) + "\n")
print("written:", ", ".join(f"{k} {v}" for k, v in meta["outputs"].items()))
