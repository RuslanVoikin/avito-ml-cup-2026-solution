"""MQ9: five new relations on top of the MQ7 triple (cset16 + rw3 + histctx). Wrapper for bench/mini/mini.py --module;
subclasses experiments/MQ6_queue/code/net.py (-> MQ1 -> pipeline/E048_nn.py), nothing upstream edited.

Extra --net-args (each default off = exact MQ7 triple):
  uh    user_embedding <-> history events (token features + u-attended history match per candidate)
  catT  learned category transition: history category distribution (3 decays) x 64x64 affinity read at the candidate category
  prf   pseudo-relevance feedback: candidate vs score-weighted (leave-one-out) feed centroid in embedding and f-rank space
  res   within-category distinctiveness of the candidate vs the user's within-category taste direction
  mnn   mutual nearest neighbour / dual softmax between history events and feed candidates
All features are no-grad; output layers zero-init; new modules created under fork_rng.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("mq6_net_mq9", ROOT / "experiments" / "MQ6_queue" / "code" / "net.py")
Q6 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(Q6)
E, Q1 = Q6.E, Q6.Q1
Split, predict, flat_arrays, batches = Q6.Split, Q6.predict, Q6.flat_arrays, Q6.batches
CAT_DEC = (0.5, 0.9, 0.99)
PRF_T = (0.25, 1.0)
MNN_T = (0.05, 0.1)
N_FEAT = {"uh": 4, "catT": 7, "prf": 14, "res": 9, "mnn": 9}


def unit(x, eps=1e-3):
    n = x.norm(dim=-1, keepdim=True)
    return x / n.clamp_min(eps), n[..., 0] > eps


def zstat(x, m, dim):
    w = m.float()
    n = w.sum(dim, keepdim=True).clamp_min(1)
    mu = (x * w).sum(dim, keepdim=True) / n
    sd = (((x - mu) ** 2 * w).sum(dim, keepdim=True) / n).sqrt().clamp_min(1e-3)
    return ((x - mu) / sd).clamp(-5, 5) * w


class Net(Q6.Net):
    def __init__(self, level, uh=False, catT=False, prf=False, res=False, mnn=False, **kw):
        super().__init__(level, **kw)
        seed = kw.get("seed", 0)
        self.arms = [k for k, v in (("uh", uh), ("catT", catT), ("prf", prf), ("res", res), ("mnn", mnn)) if v]
        zero = lambda m: (nn.init.zeros_(m.weight), nn.init.zeros_(m.bias))  # noqa: E731
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 9901)
            self.x_lin = nn.ModuleDict({k: nn.Linear(N_FEAT[k], E.HIDDEN) for k in self.arms})
            for m in self.x_lin.values():
                zero(m)
            if uh:
                self.uh_tok = nn.Linear(4, E.D_TOK)
                zero(self.uh_tok)
                self.h_proj.register_forward_hook(lambda m, i, o: o + F.pad(self.uh_tok(self.uh_event(self._b)), (0, 0, 0, 1)))
            if catT:
                self.cat_A = nn.Parameter(0.1 * torch.randn(len(CAT_DEC), E.NCAT, E.NCAT))
        if self.arms:
            self.head_in.register_forward_hook(lambda m, i, o: o + self.relations())

    def relations(self):
        b = self._b
        out = 0.0
        for k in self.arms:
            out = out + self.x_lin[k](getattr(self, f"f_{k}")(b))
        return out

    # ---------------- uh: user embedding <-> history events
    @torch.no_grad()
    def uh_d(self, b):
        hm, um = b["hm"], b["um"]
        d = (b["H"] @ b["u"][:, :, None])[..., 0]  # B x Hn, cos (both unit)
        m = hm & um[:, None]
        return d, m

    @torch.no_grad()
    def uh_event(self, b):
        d, m = self.uh_d(b)
        z = zstat(d, m, 1)
        r = E.rank_avg(d, m) - 0.5
        mx = d.masked_fill(~m, -2.0).amax(1, keepdim=True)
        x = torch.stack([d, z, r, d - mx], dim=-1) * m[..., None]
        return x

    @torch.no_grad()
    def f_uh(self, b):
        d, m = self.uh_d(b)
        S = self._S[:, :-1].detach()  # B x Hn x M
        anym = m.any(1)
        a = torch.softmax((d / 0.1).masked_fill(~m, -float("inf")), dim=1)
        a = torch.where(anym[:, None], a, torch.zeros_like(a))
        su = (a[:, :, None] * S).sum(1)  # B x M
        cen, okc = unit((a[:, :, None] * b["H"]).sum(1))
        cc = (b["C"] @ cen[:, :, None])[..., 0]
        ok = b["cm"] & (anym & okc)[:, None]
        su, cc = su * ok, cc * ok
        x = torch.stack([su, cc, E.rank_avg(su, ok) - 0.5, E.rank_avg(cc, ok) - 0.5], dim=-1)
        return x * ok[..., None]

    # ---------------- catT: history category distribution -> candidate category
    def f_catT(self, b):
        in_h, im = b["in_h"], b["in_m"]
        B, Hn = in_h.shape
        ar = torch.arange(Hn, device=in_h.device).float()
        oh = F.one_hot(b["hcat"], E.NCAT).float() * in_h[..., None]  # B x Hn x 64
        feats_a, feats_o = [], []
        with torch.no_grad():
            dists = []
            for d in CAT_DEC:
                w = (d ** ar)[None, :, None]
                s = (oh * w).sum(1)
                dists.append(s / s.sum(1, keepdim=True).clamp_min(1e-9))
            D = torch.stack(dists, dim=1)  # B x 3 x 64
        cat = b["cat"]
        for k in range(len(CAT_DEC)):
            aff = D[:, k] @ self.cat_A[k]  # B x 64 (grad to A)
            feats_a.append(aff.gather(1, cat))
            feats_o.append(D[:, k].gather(1, cat))
        hasH = in_h.any(1, keepdim=True).float()
        new = (feats_o[-1] == 0).float() * hasH
        x = torch.stack(feats_a + feats_o + [new], dim=-1) * hasH[..., None]
        return x * im[..., None]

    # ---------------- prf: pseudo-relevance feedback (Rocchio) on detached L0 score
    @torch.no_grad()
    def f_prf(self, b):
        im, cm, C = b["in_m"], b["cm"], b["C"]
        ok = cm & (b["hm"].any(1) | b["um"])[:, None]
        s0 = self._s.detach().masked_fill(~ok, 0.0)
        z = E.z_in_feed(s0, ok)
        R = torch.stack([E.rank_avg(b["f"][..., i], im) for i in range(E.NUM_F)], dim=-1)  # B x M x 5
        anyok = ok.sum(1) > 1
        feats, cosv = [], []
        for T in PRF_T:
            p = torch.softmax((z / T).masked_fill(~ok, -float("inf")), dim=1)
            p = torch.where(anyok[:, None], p, torch.zeros_like(p))
            Cn = (p[..., None] * C).sum(1)  # B x 128
            loo = Cn[:, None] - p[..., None] * C
            lu, lok = unit(loo)
            cs = (lu * C).sum(-1) * (lok & ok)
            rest = (1 - p).clamp_min(1e-6)
            Rm = ((p[..., None] * R).sum(1)[:, None] - p[..., None] * R) / rest[..., None]
            dR = (R - Rm) * (ok & anyok[:, None])[..., None]
            feats += [cs[..., None], dR]
            cosv.append(cs)
        rk = [E.rank_avg(c, ok)[..., None] - 0.5 for c in cosv]
        x = torch.cat(feats + rk, dim=-1)
        return x * ok[..., None]

    # ---------------- res: within-category distinctiveness vs user's within-category taste
    @torch.no_grad()
    def f_res(self, b):
        C, H, cm, hm, cat, hcat = b["C"], b["H"], b["cm"], b["hm"], b["cat"], b["hcat"]
        B, Mn, Dm = C.shape
        dev = C.device
        cidx = cat[..., None].expand(-1, -1, Dm)
        hidx = hcat[..., None].expand(-1, -1, Dm)
        Cs = torch.zeros(B, E.NCAT, Dm, device=dev).scatter_add(1, cidx, C * cm[..., None])
        nC = torch.zeros(B, E.NCAT, device=dev).scatter_add(1, cat, cm.float())
        Hs = torch.zeros(B, E.NCAT, Dm, device=dev).scatter_add(1, hidx, H * hm[..., None])
        nH = torch.zeros(B, E.NCAT, device=dev).scatter_add(1, hcat, hm.float())
        Cc = Cs / nC[..., None].clamp_min(1)
        Hc = Hs / nH[..., None].clamp_min(1)
        Ccj, Hcj = Cc.gather(1, cidx), Hc.gather(1, cidx)  # B x M x D
        nCj, nHj = nC.gather(1, cat), nH.gather(1, cat)
        hasH = (nHj > 0) & cm
        hasC = (nCj > 1) & cm
        cdev, okd = unit(C - Ccj)
        tdir, okt = unit(Hcj - Ccj)
        f1 = (cdev * tdir).sum(-1) * (hasH & hasC & okd & okt)
        hcu, okh = unit(Hcj)
        f2 = (C * hcu).sum(-1) * (hasH & okh)
        ccu, okc = unit(Ccj)
        f3 = (C * ccu).sum(-1) * (hasC & okc)
        hres, okr = unit(H - Hc.gather(1, hidx))  # B x Hn x D
        G = hres @ cdev.transpose(1, 2)  # B x Hn x M
        same = (hcat[:, :, None] == cat[:, None, :]) & (hm & okr)[:, :, None] & (cm & okd & hasC)[:, None, :]
        anys = same.any(1)
        mx = G.masked_fill(~same, -2.0).amax(1).where(anys, torch.zeros_like(f1))
        lg = (G / 0.1).masked_fill(~same, -float("inf"))
        lse = 0.1 * (torch.logsumexp(torch.where(anys[:, None], lg, torch.zeros_like(lg)), dim=1) - torch.log(same.sum(1).clamp_min(1).float()))
        lse = lse * anys
        r1 = E.rank_in_cat(E.rank_avg(f1, cm), cat, cm)[0] - 0.5
        r2 = E.rank_in_cat(E.rank_avg(mx, cm), cat, cm)[0] - 0.5
        x = torch.stack([f1, f2, f3, mx, lse, torch.log1p(nHj) / 5 * cm, anys.float(), r1, r2], dim=-1)
        return x * cm[..., None]

    # ---------------- mnn: mutual nearest neighbour / dual softmax events <-> candidates
    @torch.no_grad()
    def f_mnn(self, b):
        S = self._S[:, :-1].detach()  # B x Hn x M
        hm, cm, cat = b["hm"], b["cm"], b["cat"]
        B, Hn, Mn = S.shape
        V = hm[:, :, None] & cm[:, None, :]
        okc = cm & hm.any(1)[:, None]
        oke = hm & cm.any(1)[:, None]
        feats, duals = [], []
        for T in MNN_T:
            x = (S / T).masked_fill(~V, -float("inf"))
            pr = torch.softmax(torch.where(okc[:, None], x, torch.zeros_like(x)), dim=1) * V  # over events
            mxc = x.amax(2, keepdim=True)
            mxc = torch.where(oke[..., None], mxc, torch.zeros_like(mxc))
            e = torch.exp(x - mxc) * V
            pc = e / e.sum(2, keepdim=True).clamp_min(1e-30)
            den = torch.zeros(B, Hn, E.NCAT, device=S.device).scatter_add(2, cat[:, None].expand(-1, Hn, -1), e)
            pcc = e / den.gather(2, cat[:, None].expand(-1, Hn, -1)).clamp_min(1e-30)
            d1 = (pr * pc).amax(1)
            d2 = (pr * pcc).amax(1)
            own = torch.log1p(pc.sum(1)) / 3
            feats += [d1, d2, own]
            duals.append((d1, d2))
        a = S.masked_fill(~V, -float("inf")).argmax(1)  # B x M: best event per candidate
        bb = S.masked_fill(~V, -float("inf")).argmax(2)  # B x Hn: best candidate per event
        mut = (bb.gather(1, a) == torch.arange(Mn, device=S.device)[None]).float()
        feats.append(mut)
        d1, d2 = duals[1]
        feats += [E.rank_avg(d1, okc) - 0.5, E.rank_avg(d2, okc) - 0.5]
        x = torch.stack(feats, dim=-1)
        return x * okc[..., None]
