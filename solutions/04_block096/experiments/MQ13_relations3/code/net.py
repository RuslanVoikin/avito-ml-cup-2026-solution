"""MQ13: fine-grained relations on top of the full stack (MQ9 net with uh + res). Wrapper for bench/mini/mini.py --module;
subclasses experiments/MQ9_relations/code/net.py, nothing upstream edited.

Extra --net-args (each default off = exact MQ9 Net):
  ctype   contact-event pooling: candidate vs strong events (type != 1) vs views (type 1); source 1 vs other sources
  scat    same-category history attention (max-S, pool, recency of newest same-category event)
  fnn     candidate <-> k nearest feed-mates in f1..f5 rank space: their history match vs own
  cgraph  candidate's own position in the history similarity graph (neighbours cos > tau, cluster count)
(#1 explicit u.c is skipped: E048 L1 already has u.c and its rank.)
All features are no-grad; output layers zero-init; new modules created under fork_rng.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("mq9_net_mq13", ROOT / "experiments" / "MQ9_relations" / "code" / "net.py")
Q9 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(Q9)
E, Q6, unit = Q9.E, Q9.Q6, Q9.unit
Split, predict, flat_arrays, batches = Q9.Split, Q9.predict, Q9.flat_arrays, Q9.batches
ARMS = ("ctype", "scat", "fnn", "cgraph")
N_FEAT = {"ctype": 16, "scat": 10, "fnn": 8, "cgraph": 10}
LN257 = float(np.log(257.0))
VIEW_EV, SRC1 = 1, 1
CG_TAU = (0.9, 0.8)
NEG = -1e4


def pool(S, m, T=0.1):
    """max and soft-max pool over dim 1 (events) of S restricted to mask m (B x Hn x M). Returns mx, lse, any (B x M)."""
    anym = m.any(1)
    mx = S.masked_fill(~m, -float("inf")).amax(1)
    mx = torch.where(anym, mx, torch.zeros_like(mx))
    lg = (S / T).masked_fill(~m, -float("inf"))
    lse = T * (torch.logsumexp(torch.where(anym[:, None], lg, torch.zeros_like(lg)), dim=1) - torch.log(m.sum(1).clamp_min(1).float()))
    lse = torch.where(anym, lse, torch.zeros_like(lse))
    return mx, lse, anym


class Net(Q9.Net):
    def __init__(self, level, ctype=False, scat=False, fnn=False, cgraph=False, **kw):
        super().__init__(level, **kw)
        seed = kw.get("seed", 0)
        on = dict(ctype=ctype, scat=scat, fnn=fnn, cgraph=cgraph)
        self.arms3 = [k for k in ARMS if on[k]]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 13001)
            self.z_lin = nn.ModuleDict({k: nn.Linear(N_FEAT[k], E.HIDDEN) for k in self.arms3})
            for m in self.z_lin.values():
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        if self.arms3:
            self.head_in.register_forward_hook(lambda m, i, o: o + self.relations3())

    def relations3(self):
        b = self._b
        out = 0.0
        for k in self.arms3:
            out = out + self.z_lin[k](getattr(self, f"g_{k}")(b))
        return out

    def S_V(self, b):
        S = self._S[:, :-1].detach().float()
        hm, cm = b["hm"], b["cm"]
        V = hm[:, :, None] & cm[:, None, :]
        okc = cm & hm.any(1)[:, None]
        return S, V, okc

    # ---------------- ctype: contact-event pooling
    @torch.no_grad()
    def g_ctype(self, b):
        S, V, okc = self.S_V(b)
        strong = (b["hev"] != VIEW_EV)[:, :, None] & V
        view = (b["hev"] == VIEW_EV)[:, :, None] & V
        s1 = (b["hsrc"] == SRC1)[:, :, None] & V
        so = (b["hsrc"] != SRC1)[:, :, None] & V
        ms, ls, as_ = pool(S, strong)
        mv, lv, av = pool(S, view)
        both = as_ & av
        m1, l1, a1 = pool(S, s1)
        mo, lo, ao = pool(S, so)
        both2 = a1 & ao
        gm, gl = (ms - mv) * both, (ls - lv) * both
        gm2, gl2 = (m1 - mo) * both2, (l1 - lo) * both2
        x = torch.stack([ms, ls, mv, lv, gm, gl, as_.float(), av.float(), m1, l1, mo, lo, gm2, gl2,
                         E.rank_avg(gl, okc) - 0.5, E.rank_avg(gl2, okc) - 0.5], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]

    # ---------------- scat: same-category history attention
    @torch.no_grad()
    def g_scat(self, b):
        S, V, okc = self.S_V(b)
        cm, cat, hcat = b["cm"], b["cat"], b["hcat"]
        B, Hn, Mn = S.shape
        dev = S.device
        same = (hcat[:, :, None] == cat[:, None, :]) & V
        mx, lse, anys = pool(S, same)
        mall, _, _ = pool(S, V)
        cosr = b["H"] @ b["C"].transpose(1, 2)
        cmx, _, _ = pool(cosr, same)
        pos = torch.arange(Hn, device=dev)[None, :, None].expand(B, -1, Mn)
        newest = pos.masked_fill(~same, Hn).amin(1)  # B x M
        nw = newest.clamp_max(Hn - 1)
        s_new = S.gather(1, nw[:, None])[:, 0] * anys
        amx = S.masked_fill(~same, -float("inf")).argmax(1)
        l_new = torch.log1p(newest.float()) / LN257 * anys
        l_amx = torch.log1p(amx.float()) / LN257 * anys
        r = E.rank_avg(mx, okc)
        rc = E.rank_in_cat(r, cat, okc)[0]
        x = torch.stack([mx, lse, (mx - mall) * anys, cmx, l_new, s_new, l_amx, anys.float(), r - 0.5, rc - 0.5], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]

    # ---------------- fnn: feed-mates in f1..f5 rank space
    @torch.no_grad()
    def g_fnn(self, b):
        S, V, okc = self.S_V(b)
        cm, im, cat = b["cm"], b["in_m"], b["cat"]
        B, Hn, Mn = S.shape
        dev = S.device
        R = torch.stack([E.rank_avg(b["f"][..., i], im) for i in range(E.NUM_F)], dim=-1)  # B x M x 5
        D = torch.cdist(R, R)  # B x M x M
        eye = torch.eye(Mn, dtype=torch.bool, device=dev)[None]
        pair = okc[:, :, None] & okc[:, None, :] & ~eye
        Dm = D.masked_fill(~pair, float("inf"))
        smax, _, _ = pool(S, V)
        s0 = self._s.detach().float()
        s0 = s0.masked_fill(~okc, 0.0)
        s0z = E.z_in_feed(s0, okc)
        feats = []
        kmax = min(10, Mn - 1) if Mn > 1 else 0
        if kmax == 0:
            return torch.zeros(B, Mn, N_FEAT["fnn"], device=dev)
        dv, di = Dm.topk(kmax, dim=2, largest=False)
        valid = torch.isfinite(dv)
        out = {}
        for k in (5, 10):
            kk = min(k, kmax)
            w = valid[..., :kk].float()
            n = w.sum(2).clamp_min(1)
            g = lambda v: (v[:, None, :].expand(-1, Mn, -1).gather(2, di[..., :kk]) * w).sum(2) / n  # noqa: E731
            out[k] = (g(smax), g(s0z), (dv[..., :kk].nan_to_num(0, 0, 0) * w).sum(2) / n,
                      (cat[:, None, :].expand(-1, Mn, -1).gather(2, di[..., :kk]) == cat[..., None]).float().mul(w).sum(2) / n,
                      w.sum(2) > 0)
        m5, z5, d5, sc5, ok5 = out[5]
        m10, _, _, _, ok10 = out[10]
        dlt5 = (smax - m5) * ok5
        x = torch.stack([m5 * ok5, dlt5, m10 * ok10, (smax - m10) * ok10, (s0z - z5) * ok5, d5 * ok5, sc5 * ok5,
                         E.rank_avg(dlt5, okc) - 0.5], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]

    # ---------------- cgraph: candidate in the history similarity graph
    @torch.no_grad()
    def g_cgraph(self, b):
        H, C, hm, cm = b["H"], b["C"], b["hm"], b["cm"]
        B, Hn, _ = H.shape
        Mn = C.shape[1]
        dev = H.device
        okc = cm & hm.any(1)[:, None]
        cosr = (C @ H.transpose(1, 2))  # B x M x Hn
        G = H @ H.transpose(1, 2)  # B x Hn x Hn
        pos = torch.arange(Hn, device=dev)[None, None, :].expand(B, Mn, -1)
        feats, keep = [], {}
        for tau in CG_TAU:
            N = (cosr > tau) & hm[:, None, :] & cm[..., None]  # B x M x Hn
            Nf = N.float()
            A = ((G > tau) & hm[:, :, None] & hm[:, None, :]).float()
            A = torch.maximum(A, torch.eye(Hn, device=dev)[None] * hm[:, :, None].float())
            deg = torch.bmm(Nf, A)  # B x M x Hn: neighbours of i inside N_j (incl. self)
            ncl = (Nf / deg.clamp_min(1)).sum(2)
            n = Nf.sum(2)
            pairsum = (torch.bmm(Nf, G) * Nf).sum(2) - n  # off-diagonal sum (diag of G ~ 1)
            coh = torch.where(n > 1, pairsum / (n * (n - 1)).clamp_min(1), torch.zeros_like(n))
            newest = pos.masked_fill(~N, Hn).amin(2)
            l_new = torch.where(n > 0, torch.log1p(newest.float()) / LN257, torch.ones_like(n))
            feats += [torch.log1p(n) / 4, torch.log1p(ncl) / 4, coh, l_new]
            keep[tau] = (n, ncl)
        x = torch.stack(feats + [E.rank_avg(keep[CG_TAU[0]][0], okc) - 0.5, E.rank_avg(keep[CG_TAU[1]][1], okc) - 0.5], dim=-1)
        return torch.nan_to_num(x) * okc[..., None]
