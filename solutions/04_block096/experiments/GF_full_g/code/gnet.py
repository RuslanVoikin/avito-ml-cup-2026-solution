"""GF: full-scale port of the bench-M configuration G = E049 + {rw3, histctx, uh, res, cgraph, sres} + rlast.

The network code is NOT copied: this module loads the exact bench-M module chain
experiments/MQ26_signal/code/net.py -> MQ16 -> MQ13 -> MQ9 -> MQ6 -> MQ1 -> pipeline/E048_nn.py (nothing edited) and only
replaces the four places where that chain is tied to the mini cache data/cache/BM:

  1. found-random flag per train feed: bench M reads data/cache/BM/train/group.npy (+ MQ1 li/lx, MQ26 pos/pend, which G
     does not use). Here: Split(..., group=arr) puts b["grp"] = group[ids] into every batch; the BM-only arrays are never
     loaded (asserted: has_x / has_pos are False because no group.npy lies in the full caches).
  2. rlast (MQ6 batches()): reads the group array from the module-global path Q6.BM_GROUP -> set_group() writes the full
     group array to a file and points Q6.BM_GROUP at it. Semantics unchanged: in every epoch the ordinary batches come
     first, the last 30% of the epoch's steps = all found-random batches + the remaining ordinary ones, shuffled.
  3. rw3 (MQ1 Net.loss): weight 3 for grp == 1 feeds, divided by the mean weight of the training mix
     1 + (r_w - 1) * R_SHARE. Bench M hard-codes R_SHARE = 123072 / 723072 (its mix); here set_group() sets
     Q1.R_SHARE = share of found-random feeds among the actual training feeds (so the loss scale is again unchanged).
  4. E048 default cache path (E.CACHE) -> DATA_ROOT/data/cache/b1 (the worktree has no data/).

Found-random feeds = runs/064_random_train/ft_A_R ∪ ft_B_R (123 072 train feeds, the same set as the bench-M grp == 1;
selected by the post_*_nolab variant without val labels, so one model is honest for both val days).
All new modules of G are zero-init and created under fork_rng (seed-independent), so the base init and the dropout stream
equal E049 with the same seed: a fresh G net gives exactly the E049 logits (checked in smoke.py).
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
WT = HERE.parents[2]
DR = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("gf_mq26", WT / "experiments" / "MQ26_signal" / "code" / "net.py")
G = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(G)
Q16 = G.Q16
Q13 = Q16.Q13
Q9 = Q13.Q9
Q6 = Q9.Q6
Q1 = Q6.Q1
E = G.E
assert Q1.E is E and Q6.E is E and Q9.E is E and Q13.E is E and Q16.E is E
E.CACHE = DR / "data" / "cache" / "b1"
predict, flat_arrays = E.predict, E.flat_arrays
batches = G.batches  # MQ26 wrapper (step counter for its post option) around MQ6 batches (rlast via RLAST / BM_GROUP)
assert Q16.batches is Q6.batches

E049_KW = {"heads": E.HEADS, "t_init": tuple(E.T_INIT), "pair": 8, "pair_only": False, "shape": "conv", "conv_k": 1, "conv_lesion": ()}
G_KW = {"r_w": 3, "histctx": True, "uh": True, "res": True, "cgraph": True, "sres": True, "rlast": True}
TRAIN_ONLY = ("rlast", "tail", "post")  # schedule / bookkeeping flags, not part of the network


def found_random_group(feed):
    """int8 flag per row of a train split: 1 = found-random feed (ft_A_R ∪ ft_B_R)."""
    R64 = DR / "runs" / "064_random_train"
    u = pl.concat([pl.read_parquet(R64 / f"ft_{h}_R.parquet", columns=["feed_id"]) for h in ("A", "B")]).unique()
    g = np.isin(feed, u["feed_id"].to_numpy()).astype(np.int8)
    assert int(g.sum()) == u.height == 123072, (int(g.sum()), u.height)
    return g


def set_group(group, tr_ids, path):
    """Bind the full-scale group array to rlast (file read by MQ6 batches) and the rw normalisation (MQ1 R_SHARE)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or not np.array_equal(np.load(path), group):
        np.save(path, group)
    Q6.BM_GROUP = path
    share = float(group[tr_ids].mean())
    Q1.R_SHARE = share
    return share


def rlast_state():
    return dict(Q6.RLAST)


class Split(G.Split):
    def __init__(self, name, dev, extra=True, cache=None, emb_cpu=False, group=None):
        super().__init__(name, dev, extra, cache=cache, emb_cpu=emb_cpu)
        assert not getattr(self, "has_x", False) and not getattr(self, "has_pos", False), "bench-M-only arrays must not be loaded"
        self.grp = None
        if group is not None:
            assert len(group) == len(self.feed)
            self.grp = torch.from_numpy(np.asarray(group)).to(dev)

    def batch(self, ids):
        b = super().batch(ids)
        if self.grp is not None:
            b["grp"] = self.grp[ids]
        return b


def make_net(g_kw=None, e049_kw=None, train=True):
    """G network on top of the E049 preset. train=False drops the schedule flags (rlast) -> RLAST off for fine-tune / predict."""
    g_kw = dict(G_KW if g_kw is None else g_kw)
    if not train:
        g_kw = {k: v for k, v in g_kw.items() if k not in TRAIN_ONLY}
    kw = dict(E049_KW if e049_kw is None else e049_kw)
    kw["t_init"], kw["conv_lesion"] = tuple(kw["t_init"]), tuple(kw["conv_lesion"])
    net = G.Net(2, **kw, **g_kw)
    if not train:
        Q6.RLAST["on"] = False
    return net


def ckpt_dict(model, g_kw, e049_kw, extra=None):
    return {"level": 2, "gf": True, "e049": {k: (list(v) if isinstance(v, tuple) else v) for k, v in e049_kw.items()},
            "g_kwargs": dict(g_kw), "state": model.state_dict()} | (extra or {})


def load_net(path, dev, train=False):
    ck = torch.load(path, map_location=dev, weights_only=True)
    assert ck.get("gf"), f"{path}: not a GF checkpoint"
    net = make_net(ck["g_kwargs"], ck["e049"], train=train).to(dev)
    net.load_state_dict(ck["state"])
    return net, ck
