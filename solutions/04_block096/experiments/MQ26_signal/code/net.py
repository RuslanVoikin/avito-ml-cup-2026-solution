"""MQ26: non-architecture ideas on F'' (MQ16 net with sres). Wrapper for bench/mini/mini.py --module; subclasses
experiments/MQ16_relations5/code/net.py, nothing upstream edited. forward()/predict() are exactly F''.

Extra --net-args (default off = exact MQ16 Net):
  post   keep running parameter averages over the last 10% / 30% of optimizer steps (global step-post hook) and save the final
         checkpoint + averages to runs/MQ26_signal/ckpt/$MQ26_NAME.pt (for post_eval.py: TTA and SWA). Training untouched.
  mil    set-level loss: softplus(lse_neg - lse_pos) per feed
  gce    q > 0: generalised CE per positive, (1 - p^q)/q, p = sigmoid(L_p - lse_neg)
  rlast  MQ6 curriculum batches(): found-random batches only in the last 30% of the epoch
  tail   MQ26b: with rlast, share of the epoch's steps that form the tail (default 0.3)
  pal    training-only additive position tower (needs runs/MQ26_signal/extra/pos.npy, pend.npy from build_pos.py)
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("mq16_net_mq26", ROOT / "experiments" / "MQ16_relations5" / "code" / "net.py")
Q16 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(Q16)
E = Q16.E
predict, flat_arrays = Q16.predict, Q16.flat_arrays
RUN = Path(__file__).resolve().parents[3] / "runs/MQ26_signal"
R_SHARE = 123072 / 723072
LN257 = float(np.log(257.0))
NINF = -float("inf")
STATE = {"net": None, "steps": 0}
SWA_W = (0.1, 0.3)


def batches(ids, mlen, bs, seed):
    out = Q16.batches(ids, mlen, bs, seed)
    STATE["steps"] += len(out)
    return out


def _post_hook(opt, args, kwargs):
    net = STATE["net"]
    if net is None:
        return
    net._step += 1
    total = STATE["steps"]
    with torch.no_grad():
        for w in SWA_W:
            start = int(round(total * (1 - w)))
            if net._step > start:
                n = net._step - start
                acc = net._swa.setdefault(w, {})
                for k, p in net.named_parameters():
                    if k not in acc:
                        acc[k] = p.detach().clone().double()
                    else:
                        acc[k] += (p.detach().double() - acc[k]) / n
        if net._step == total:
            name = os.environ.get("MQ26_NAME", "run")
            (RUN / "ckpt").mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), "steps": total,
                        "swa": {str(w): {k: v.float() for k, v in net._swa[w].items()} for w in SWA_W}}, RUN / "ckpt" / f"{name}.pt")
            print("MQ26 post: checkpoint saved", name, flush=True)


class Split(Q16.Split):
    def __init__(self, name, dev, extra=True, cache=None, emb_cpu=False):
        super().__init__(name, dev, extra, cache=cache, emb_cpu=emb_cpu)
        p = RUN / "extra" / "pos.npy"
        self.has_pos = name == "train" and p.exists() and (Path(cache) / name / "group.npy").exists()
        if self.has_pos:
            self.pp = torch.from_numpy(np.load(p)).to(dev)
            self.pe = torch.from_numpy(np.load(RUN / "extra" / "pend.npy")).to(dev)
            assert len(self.pp) == len(self.cidx) == len(self.pe)

    def batch(self, ids):
        b = super().batch(ids)
        if self.has_pos:
            ar_m = torch.arange(int(self.mlen[ids].max()), device=self.dev)
            cp = (self.coff[ids, None] + ar_m).clamp_max(len(self.cidx) - 1)
            b.update(pp=self.pp[cp].float(), pe=self.pe[cp].float())
        return b


class Net(Q16.Net):
    def __init__(self, level, post=False, mil=False, gce=0.0, rlast=False, pal=False, tail=0.3, **kw):
        super().__init__(level, **kw)
        seed = kw.get("seed", 0)
        self.mil, self.gce, self.pal = bool(mil), float(gce), bool(pal)
        Q16.batches.__globals__["RLAST"]["on"] = bool(rlast)
        Q16.batches.__globals__["RLAST"]["tail"] = float(tail)  # MQ26b: share of steps in the tail
        if pal:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 26001)
                self.pal_g = nn.Sequential(nn.Linear(10, 16), nn.GELU(), nn.Linear(16, 1))
                nn.init.zeros_(self.pal_g[2].weight)
                nn.init.zeros_(self.pal_g[2].bias)
        if post:
            self._step, self._swa = 0, {}
            STATE["net"] = self
            from torch.optim.optimizer import register_optimizer_step_post_hook
            register_optimizer_step_post_hook(_post_hook)

    def pal_bias(self, b):
        pp, pe = b["pp"], b["pe"]
        x = torch.stack([torch.log1p(pp) / LN257, (pe == 0).float(), (pe == 1).float(), (pe == 2).float(), torch.log1p(pe) / LN257], dim=-1)
        g = (b["grp"] == 1).float()[:, None, None]
        return self.pal_g(torch.cat([x, x * g], dim=-1))[..., 0]

    def loss(self, b):
        if not (self.mil or self.gce or self.pal):
            return super().loss(b)
        assert not (self.pop_a or self.aux_w or self.ls or self.tau != 1.0)
        L = self(b)
        if self.pal:
            L = L + self.pal_bias(b)
        m = b["in_m"]
        pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
        has = pos.any(1) & neg.any(1)
        neg_ls = torch.logsumexp(L.masked_fill(~neg, NINF), dim=1, keepdim=True)
        neg_ls = torch.where(has[:, None], neg_ls, torch.zeros_like(neg_ls))
        if self.mil:
            pos_ls = torch.logsumexp(L.masked_fill(~pos, NINF), dim=1)
            pos_ls = torch.where(has, pos_ls, torch.zeros_like(pos_ls))
            per = F.softplus(neg_ls[:, 0] - pos_ls) * has
        else:
            ce = F.softplus(neg_ls - L.masked_fill(~pos, 0.0))
            lp = (1 - torch.exp(-self.gce * ce)) / self.gce if self.gce else ce
            lp = lp * pos * has[:, None]
            per = lp.sum(1) / pos.sum(1).clamp_min(1)
        if self.r_w != 1.0 and "grp" in b:
            w = torch.where(b["grp"] == 1, self.r_w, 1.0)
            return (per * w).mean() / (1 + (self.r_w - 1) * R_SHARE)
        return per.mean()
