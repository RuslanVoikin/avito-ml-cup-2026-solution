"""MQ1: model-level hypothesis queue on mini bench M. Wrapper module for bench/mini/mini.py --module (pipeline/E048_nn.py is imported, not edited).

Net(2, **E049 preset, plus MQ1 options via --net-args); all options default to the exact E049 behaviour:
  tau      softmax loss temperature: loss computed on L / tau (inference unchanged)
  ls       label smoothing eps on the per-positive softmax target (uniform over {pos} ∪ negatives)
  drop     dropout p of the two head Blocks (E049: 0.1; the pair net has no dropout)
  pair_hidden  pair-net hidden width (E049: 128)
  aux_w    weight of an auxiliary zero-init logit head on out_norm output, listwise loss on "interacted" = target ∪ last displayed slot
  cset     E203 candidate-set comparison block (k nearest same-category candidates by cos), zero-init add to head_in output; value = k
  pop_a    training-only logit offset -pop_a * log1p(train impressions)
  r_w      loss weight of found-random (group == 1) train feeds; normalised by the M-mix mean weight so the loss scale is unchanged
New modules (aux, cset) are created under torch.random.fork_rng, so base init and dropout stream equal the control of the same seed.
Training-only arrays (li, lx) come from experiments/MQ1_queue/code/build_extra.py; val/test never read them.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("e048_mq1", ROOT / "pipeline" / "E048_nn.py")
E = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(E)
predict, flat_arrays, batches = E.predict, E.flat_arrays, E.batches
EXTRA = Path(__file__).resolve().parents[3] / "runs/MQ1_queue/extra"
R_SHARE = 123072 / 723072  # share of found-random feeds in the default M mix (bench/mini README)
DC, D_PASS, C_HID, N_SC = 32, 8, 64, 8
LN257 = float(np.log(257.0))


class Split(E.Split):
    def __init__(self, name, dev, extra=True, cache=None, emb_cpu=False):
        super().__init__(name, dev, extra, cache=cache, emb_cpu=emb_cpu)
        g = Path(cache or E.CACHE) / name / "group.npy"
        self.has_x = name == "train" and g.exists()
        if self.has_x:
            self.li = torch.from_numpy(np.load(EXTRA / "li.npy")).to(dev)
            self.lx = torch.from_numpy(np.load(EXTRA / "lx.npy")).to(dev)
            self.grp = torch.from_numpy(np.load(g)).to(dev)
            assert len(self.li) == len(self.cidx) == len(self.lx) and len(self.grp) == len(self.mlen)

    def batch(self, ids):
        b = super().batch(ids)
        if self.has_x:
            ar_m = torch.arange(int(self.mlen[ids].max()), device=self.dev)
            cp = (self.coff[ids, None] + ar_m).clamp_max(len(self.cidx) - 1)
            b.update(li=self.li[cp] > 0, lx=self.lx[cp].float(), grp=self.grp[ids])
        return b


def feed_loss(L, pos, neg, ls=0.0):
    """Per-feed mean over positives of -log softmax(pos vs negatives), optional label smoothing. B. Feeds without pos or neg -> 0."""
    has = pos.any(1) & neg.any(1)
    neg_ = neg & has[:, None]
    Lm = torch.where(has[:, None], L, torch.zeros_like(L))
    neg_ls = torch.logsumexp(Lm.masked_fill(~neg_, -float("inf")), dim=1, keepdim=True)
    neg_ls = torch.where(has[:, None], neg_ls, torch.zeros_like(neg_ls))
    Lp = Lm.masked_fill(~pos, 0.0)
    lp = F.softplus(neg_ls - Lp)
    if ls:
        nn_ = neg_.sum(1, keepdim=True).float()
        sneg = Lm.masked_fill(~neg_, 0.0).sum(1, keepdim=True)
        lp = lp + ls * (Lp - (Lp + sneg) / (1 + nn_))
    lp = lp * pos * has[:, None]
    return lp.sum(1) / pos.sum(1).clamp_min(1)


class Net(E.Net):
    def __init__(self, level, tau=1.0, ls=0.0, drop=None, pair_hidden=0, aux_w=0.0, cset=0, pop_a=0.0, r_w=1.0, seed=0, **kw):
        old = E.PAIR_HIDDEN
        if pair_hidden:
            E.PAIR_HIDDEN = pair_hidden
        try:
            super().__init__(level, **kw)
        finally:
            E.PAIR_HIDDEN = old
        self.tau, self.ls, self.aux_w, self.cset, self.pop_a, self.r_w = tau, ls, aux_w, cset, pop_a, r_w
        if drop is not None:
            self.block1.d.p = drop
            self.block2.d.p = drop
        if aux_w:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 7001)
                self.aux = nn.Linear(E.HIDDEN, 1)
            nn.init.zeros_(self.aux.weight)
            nn.init.zeros_(self.aux.bias)
            self.out_norm.register_forward_hook(lambda m, i, o: setattr(self, "_t", o))
        if cset:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 2003)
                self.c_q = nn.Linear(E.D_TOK, DC)
                self.c_src = nn.Embedding(E.SRC, D_PASS)
                self.c_ev = nn.Embedding(E.EV, D_PASS)
                self.c_net = nn.Sequential(nn.Linear(DC + 2 * D_PASS + N_SC, C_HID), nn.GELU(), nn.Linear(C_HID, C_HID), nn.GELU(), nn.Linear(C_HID, 1 + DC))
                self.c_logT = nn.Parameter(torch.tensor(float(np.log(0.3))))
                self.c_lin = nn.Linear(DC + 1, E.HIDDEN)
            nn.init.zeros_(self.c_lin.weight)
            nn.init.zeros_(self.c_lin.bias)
            self.q_net.register_forward_hook(lambda m, i, o: setattr(self, "_q", o))
            self.head_in.register_forward_hook(lambda m, i, o: o + self.compare(self._b, self._q, self._S, self._s))

    def similarity(self, b):
        S = super().similarity(b)
        self._S = S
        return S

    def s_bilinear(self, b, S):
        s = super().s_bilinear(b, S)
        self._s = s
        return s

    def forward(self, b):
        self._b = b
        return super().forward(b)

    def compare(self, b, q, S, s):
        """E203 block (analysis/E203_nn.py on dev_archive, 1 layer): attention of candidate j to <= k nearest (cos) same-category candidates."""
        B, Mn = q.shape[:2]
        dev = q.device
        k = min(self.cset, Mn - 1)
        if k < 1:
            return torch.zeros((B, Mn, E.HIDDEN), device=dev)
        im, cm, hm = b["in_m"], b["cm"], b["hm"]
        ok0 = cm & (hm.any(1) | b["um"])[:, None]
        s0 = s.masked_fill(~ok0, 0.0)
        with torch.no_grad():
            cs = b["C"] @ b["C"].transpose(1, 2)
            ok = (b["cat"][:, :, None] == b["cat"][:, None, :]) & im[:, :, None] & im[:, None, :]
            ok &= ~torch.eye(Mn, dtype=torch.bool, device=dev)[None]
            top_v, top_i = cs.masked_fill(~ok, -float("inf")).topk(k, dim=2)
            sel = torch.isfinite(top_v)
            cos_jl = torch.where(sel, top_v, torch.zeros_like(top_v))
        Sh = S[:, :-1].masked_fill(~hm[:, :, None], -float("inf"))
        has_h = hm.any(1)[:, None] & cm
        smax, amax = Sh.max(dim=1)
        smax = torch.where(has_h, smax, torch.zeros_like(smax))
        amax = torch.where(has_h, amax, torch.zeros_like(amax))
        src, ev = b["hsrc"].gather(1, amax), b["hev"].gather(1, amax)
        lpos = torch.log1p(amax.float()) / LN257
        pas = torch.cat([self.c_src(src), self.c_ev(ev)], dim=-1) * has_h[..., None]
        sc = torch.stack([smax, s0, b["f"][..., 3], b["f"][..., 4], lpos, (~cm).float()], dim=-1)
        flat = (top_i + (torch.arange(B, device=dev) * Mn)[:, None, None]).reshape(-1)

        def nb(x):
            return x.reshape(B * Mn, -1)[flat].view(B, Mn, k, -1)

        amx_nb = nb(amax[..., None].float())[..., 0]
        hh_nb = nb(has_h[..., None].float())[..., 0]
        same_ev = ((amx_nb == amax[..., None].float()) & has_h[..., None] & (hh_nb > 0)).float()
        d_fix = torch.cat([pas[:, :, None] - nb(pas), sc[:, :, None] - nb(sc), same_ev[..., None], cos_jl[..., None]], dim=-1)
        x0 = self.c_q(q)
        o = self.c_net(torch.cat([x0[:, :, None] - nb(x0), d_fix], dim=-1))
        T = self.c_logT.exp()
        lg = (o[..., 0] / T).masked_fill(~sel, -float("inf"))
        anyn = sel.any(2, keepdim=True)
        lg = torch.where(anyn, lg, torch.zeros_like(lg))
        p = torch.softmax(lg, dim=2) * anyn
        dx = (p[..., None] * o[..., 1:]).sum(2)
        lse = (T * torch.logsumexp(lg, dim=2)) * anyn[..., 0]
        return self.c_lin(torch.cat([dx, lse[..., None]], dim=-1))

    def loss(self, b):
        L = self(b)
        if self.pop_a and "lx" in b:
            L = L - self.pop_a * b["lx"]
        m = b["in_m"]
        pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
        per = feed_loss(L / self.tau, pos, neg, self.ls)
        if self.aux_w and "li" in b:
            La = self.aux(self._t)[..., 0]
            ipos = m & ((b["y"] > 0) | b["li"])
            per = per + self.aux_w * feed_loss(La, ipos, m & ~ipos)
        if self.r_w != 1.0 and "grp" in b:
            w = torch.where(b["grp"] == 1, self.r_w, 1.0)
            return (per * w).mean() / (1 + (self.r_w - 1) * R_SHARE)
        return per.mean()
