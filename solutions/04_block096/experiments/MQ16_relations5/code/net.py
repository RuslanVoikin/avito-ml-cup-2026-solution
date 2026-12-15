"""MQ16: second-order relation contrasts on top of F' (MQ13 net, cgraph on, cset off). Wrapper for bench/mini/mini.py --module;
subclasses experiments/MQ13_relations3/code/net.py (-> MQ9 -> MQ6 -> MQ1 -> E048), nothing upstream edited.

Extra --net-args (each default off = exact MQ13 Net):
  sres  history match S (max / soft-max) of the candidate vs its same-category feed-mates and the feed
  ures  u.c (raw cosine and learned u-sim) vs same-category feed-mates; category mean vs feed mean
  haff  category share in the history vs share in the feed (over/under-serving the user's interest)
  uniq  argmax-S history event of the candidate: how many feed-mates share it, own standing among them
  rec   S to the newest 16 events minus S to all events, relative to category-mates and the feed
All features are no-grad; output layers zero-init; new modules created under fork_rng.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("mq13_net_mq16", ROOT / "experiments" / "MQ13_relations3" / "code" / "net.py")
Q13 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(Q13)
Q9, E, pool = Q13.Q9, Q13.E, Q13.pool
Split, predict, flat_arrays, batches = Q13.Split, Q13.predict, Q13.flat_arrays, Q13.batches
ARMS = ("sres", "ures", "haff", "uniq", "rec")
N_FEAT = {"sres": 10, "ures": 9, "haff": 11, "uniq": 9, "rec": 9}
LN257 = float(np.log(257.0))
HA_DEC = (0.9, 0.99, 1.0)
REC_K = 16
INF = float("inf")


def mates(x, ok, cat):
    """x: B x M, ok mask, cat B x M. Returns mean over same-category mates (excl. self), max over mates, has-mates,
    feed mean, mean of the candidate's category (incl. self)."""
    B, Mn = x.shape
    eye = torch.eye(Mn, dtype=torch.bool, device=x.device)[None]
    P = (cat[:, :, None] == cat[:, None, :]) & ok[:, :, None] & ok[:, None, :]
    Pm = P & ~eye
    n = Pm.sum(2).float()
    has = n > 0
    xv = x.masked_fill(~ok, 0.0)
    xm = x[:, None, :].expand(-1, Mn, -1)
    mean = (xm * Pm).sum(2) / n.clamp_min(1)
    mx = xm.masked_fill(~Pm, -INF).amax(2)
    mx = torch.where(has, mx, x)
    nf = ok.sum(1, keepdim=True).float().clamp_min(1)
    fmean = xv.sum(1, keepdim=True) / nf
    cmean = (xm * P).sum(2) / P.sum(2).float().clamp_min(1)
    mean = torch.where(has, mean, x)
    return mean, mx, has, fmean.expand(-1, Mn), cmean


def rank_cat(x, cat, ok):
    return E.rank_in_cat(E.rank_avg(x, ok), cat, ok)[0] - 0.5


class Net(Q13.Net):
    def __init__(self, level, sres=False, ures=False, haff=False, uniq=False, rec=False, **kw):
        super().__init__(level, **kw)
        seed = kw.get("seed", 0)
        on = dict(sres=sres, ures=ures, haff=haff, uniq=uniq, rec=rec)
        self.arms5 = [k for k in ARMS if on[k]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 16001)
            self.v_lin = nn.ModuleDict({k: nn.Linear(N_FEAT[k], E.HIDDEN) for k in self.arms5})
            for m in self.v_lin.values():
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        if self.arms5:
            self.head_in.register_forward_hook(lambda m, i, o: o + self.relations5())

    def relations5(self):
        b = self._b
        out = 0.0
        for k in self.arms5:
            out = out + self.v_lin[k](getattr(self, f"g_{k}")(b))
        return out

    # ---------------- sres: history match vs same-category feed-mates
    @torch.no_grad()
    def g_sres(self, b):
        S, V, okc = self.S_V(b)
        cat = b["cat"]
        mx, lse, _ = pool(S, V)
        feats = []
        for x in (mx, lse):
            mean, mxm, has, fm, cm_ = mates(x, okc, cat)
            feats += [x - mean, x - mxm, x - fm]
        _, _, has, fm, cmx = mates(mx, okc, cat)
        x = torch.stack(feats + [cmx - fm, has.float(), rank_cat(mx, cat, okc), rank_cat(lse, cat, okc)], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]

    # ---------------- ures: u.c vs same-category feed-mates
    @torch.no_grad()
    def g_ures(self, b):
        cat = b["cat"]
        ok = b["cm"] & b["um"][:, None]
        du = (b["u"][:, None] @ b["C"].transpose(1, 2))[:, 0].float()
        su = self._S[:, -1].detach().float()
        feats = []
        has = None
        for d in (du, su):
            mean, mxm, has, fm, cmean = mates(d, ok, cat)
            feats += [d - mean, d - mxm, cmean - fm, rank_cat(d, cat, ok)]
        x = torch.stack(feats + [has.float()], dim=-1)
        return torch.nan_to_num(x) * ok[..., None]

    # ---------------- haff: history category share vs feed category share
    @torch.no_grad()
    def g_haff(self, b):
        in_h, im, cat, hcat = b["in_h"], b["in_m"], b["cat"], b["hcat"]
        B, Hn = in_h.shape
        Mn = cat.shape[1]
        dev = in_h.device
        ar = torch.arange(Hn, device=dev).float()
        hasH = in_h.any(1, keepdim=True)
        nC = torch.zeros(B, E.NCAT, device=dev).scatter_add(1, cat, im.float())
        nM = im.sum(1, keepdim=True).float().clamp_min(1)
        fd = nC / nM  # B x 64 feed category distribution
        fj = fd.gather(1, cat)
        hs, lr, keep = [], [], {}
        for d in HA_DEC:
            w = (d ** ar)[None] * in_h
            hd = torch.zeros(B, E.NCAT, device=dev).scatter_add(1, hcat, w)
            hd = hd / hd.sum(1, keepdim=True).clamp_min(1e-9)
            hj = hd.gather(1, cat)
            r = (torch.log((hj + 0.01) / (fj + 0.01)) / 4).clamp(-2, 2)
            hs.append(hj)
            lr.append(r)
            keep[d] = (hd, r)
        hd1 = keep[1.0][0]
        tv = (0.5 * (hd1 - fd).abs().sum(1, keepdim=True)).expand(-1, Mn)
        cov = (hd1 * (nC > 0)).sum(1, keepdim=True).expand(-1, Mn)
        rr = E.rank_avg(keep[0.99][1], im) - 0.5
        x = torch.stack(hs + lr + [fj, torch.log1p(nC.gather(1, cat)) / 4, tv, cov, rr], dim=-1)
        return torch.nan_to_num(x) * (im & hasH)[..., None]

    # ---------------- uniq: sharing of the argmax-S history event across the feed
    @torch.no_grad()
    def g_uniq(self, b):
        S, V, okc = self.S_V(b)
        cat = b["cat"]
        B, Hn, Mn = S.shape
        dev = S.device
        Sm = S.masked_fill(~V, -INF)
        mx = Sm.amax(1)
        mx = torch.where(okc, mx, torch.zeros_like(mx))
        a = Sm.argmax(1)  # B x M
        eye = torch.eye(Mn, dtype=torch.bool, device=dev)[None]
        sh = (a[:, :, None] == a[:, None, :]) & okc[:, :, None] & okc[:, None, :] & ~eye  # B x M x M sharers
        cnt = sh.sum(2).float()
        n = okc.sum(1, keepdim=True).float()
        scat = (sh & (cat[:, :, None] == cat[:, None, :])).sum(2).float()
        mxs = mx[:, None, :].expand(-1, Mn, -1)
        best = mxs.masked_fill(~sh, -INF).amax(2)
        hs = cnt > 0
        isbest = (~hs | (mx >= best)).float()
        margin = torch.where(hs, mx - best, torch.zeros_like(mx))
        above = (sh & (mxs > mx[..., None])).sum(2).float()
        rsh = torch.where(hs, above / cnt.clamp_min(1), torch.zeros_like(mx)) - 0.5 * hs
        occ = torch.zeros(B, Hn, device=dev).scatter_add(1, a, okc.float()) > 0
        nd = (occ.sum(1, keepdim=True).float() / n.clamp_min(1)).expand(-1, Mn)
        lpos = torch.log1p(a.float()) / LN257
        x = torch.stack([torch.log1p(cnt) / 4, cnt / (n - 1).clamp_min(1), torch.log1p(scat) / 4, isbest, margin, rsh, nd, lpos,
                         E.rank_avg(cnt, okc) - 0.5], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]

    # ---------------- rec: newest-16 match minus all-history match, relative to category-mates
    @torch.no_grad()
    def g_rec(self, b):
        S, V, okc = self.S_V(b)
        cat = b["cat"]
        B, Hn, Mn = S.shape
        Vr = V.clone()
        Vr[:, REC_K:] = False
        m16, l16, a16 = pool(S, Vr)
        mall, lall, _ = pool(S, V)
        ok = okc & a16
        gm, gl = (m16 - mall) * ok, (l16 - lall) * ok
        feats = []
        for g in (gm, gl):
            mean, _, _, fm, _ = mates(g, ok, cat)
            feats += [g, (g - mean) * ok, (g - fm) * ok]
        x = torch.stack(feats + [rank_cat(gl, cat, ok), E.rank_avg(gl, ok) - 0.5, a16.float()], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]
