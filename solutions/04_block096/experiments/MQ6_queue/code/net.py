"""MQ6: sixth model-level queue on mini bench M. Wrapper for bench/mini/mini.py --module; imports experiments/MQ1_queue/code/net.py
(which imports pipeline/E048_nn.py). Nothing upstream is edited; every option defaults to exact E049 behaviour.

Net options (--net-args):
  f2grp     pooling over candidates of the feed sharing the same f2 value (hidden ad group): 9 features -> zero-init Linear into head_in output
  convmeta  event type + source embeddings (8 channels) as extra inputs of the all-history per-pair conv (zero-init conv1 columns)
  kde       cross-user embedding-space density of the candidate against fixed banks of history events of the split (all / source 1),
            own feed excluded: 10 features + ranks in feed / in category -> zero-init Linear into head_in output
  histctx   per-event context from H·H^T (cluster size, continued interest, source-1 in cluster, same-category share) -> zero-init Linear into token
  rlast     curriculum: found-random batches only in the last 30% of the epoch (module-level batches())
  ftemp     learned per-feed inverse temperature in the training loss (zero-init), inference unchanged
New modules are created under torch.random.fork_rng.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
_sp = importlib.util.spec_from_file_location("mq1_net_mq6", ROOT / "experiments" / "MQ1_queue" / "code" / "net.py")
Q1 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(Q1)
E = Q1.E
predict, flat_arrays = E.predict, E.flat_arrays
feed_loss = Q1.feed_loss
BM_GROUP = Path(__file__).resolve().parents[3] / "data/cache/BM/train/group.npy"
KDE_K, KDE_CHUNK, KDE_T, KDE_TH = 8192, 4096, (0.05, 0.1), (0.6, 0.8)
D_META = 8
RLAST = {"on": False, "tail": 0.3}


def batches(ids, mlen, bs, seed):
    """rlast: ordinary batches first; the last 30% of steps = all found-random batches + the remaining ordinary ones, shuffled."""
    if not RLAST["on"]:
        return E.batches(ids, mlen, bs, seed)
    grp = np.load(BM_GROUP)
    rb = E.batches(ids[grp[ids] == 1], mlen, bs, seed)
    ob = E.batches(ids[grp[ids] == 0], mlen, bs, seed + 1000)
    n_tail = int(round(RLAST["tail"] * (len(rb) + len(ob))))
    n_o = max(n_tail - len(rb), 0)
    tail = rb + ob[len(ob) - n_o:]
    rng = np.random.default_rng(seed + 77)
    tail = [tail[i] for i in rng.permutation(len(tail))]
    print(f"rlast: {len(ob) - n_o} ordinary batches, then tail {len(tail)} ({len(rb)} random)", flush=True)
    return ob[:len(ob) - n_o] + tail


class Split(Q1.Split):
    """Adds the feed index of the batch and two fixed banks of history-event embeddings of this split (all events / source 1)."""

    def __init__(self, name, dev, extra=True, cache=None, emb_cpu=False):
        super().__init__(name, dev, extra, cache=cache, emb_cpu=emb_cpu)
        rng = np.random.default_rng(20261116)
        n_ev = len(self.hidx)
        pos = torch.from_numpy(rng.integers(0, n_ev, 600_000)).to(dev)
        valid = self.hidx[pos] >= 0
        src1 = valid & (self.hsrc[pos] == 1)
        self.kb = []
        for m in (valid, src1):
            p = pos[m][:KDE_K]
            owner = torch.searchsorted(self.hoff, p, right=True) - 1
            self.kb.append((self.emb(self.hidx[p]), owner))

    def batch(self, ids):
        b = super().batch(ids)
        b["fid"], b["kb"] = ids, self.kb
        return b


def group_ids(x, mask):
    """Dense per-row group index of equal values of x (B x M); padded slots share one extra group."""
    v = x.masked_fill(~mask, float("inf"))
    s, order = v.sort(dim=1)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    g = new.cumsum(1) - 1
    return torch.empty_like(g).scatter_(1, order, g)


class Net(Q1.Net):
    def __init__(self, level, f2grp=False, convmeta=False, kde=False, histctx=False, rlast=False, ftemp=False, **kw):
        super().__init__(level, **kw)
        seed = kw.get("seed", 0)
        self.f2grp, self.convmeta, self.kde, self.histctx, self.ftemp = f2grp, convmeta, kde, histctx, ftemp
        RLAST["on"] = bool(rlast)
        zero = lambda m: (nn.init.zeros_(m.weight), nn.init.zeros_(m.bias))  # noqa: E731
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 6601)
            if f2grp:
                self.g_lin = nn.Linear(9, E.HIDDEN)
                zero(self.g_lin)
            if kde:
                self.k_lin = nn.Linear(30, E.HIDDEN)
                zero(self.k_lin)
            if convmeta:
                self.cm_ev, self.cm_src = nn.Embedding(E.EV, D_META), nn.Embedding(E.SRC, D_META)
                old = self.conv1
                new = nn.Conv1d(5 + D_META, old.out_channels, old.kernel_size[0], padding=old.padding[0])
                with torch.no_grad():
                    new.weight.zero_()
                    new.weight[:, :5].copy_(old.weight)
                    new.bias.copy_(old.bias)
                self.conv1 = new
            if histctx:
                self.hc_lin = nn.Linear(8, E.D_TOK)
                zero(self.hc_lin)
                self.h_proj.register_forward_hook(lambda m, i, o: o + F.pad(self.hc_lin(self.hist_feats(self._b)), (0, 0, 0, 1)))
            if ftemp:
                self.ft_net = nn.Sequential(nn.Linear(6, 16), nn.GELU(), nn.Linear(16, 1))
                zero(self.ft_net[2])
        if f2grp or kde:
            self.head_in.register_forward_hook(lambda m, i, o: o + self.extras())

    # ---- items 1, 3: extra candidate features into head_in output
    def extras(self):
        b = self._b
        out = 0.0
        if self.f2grp:
            out = out + self.g_lin(self.grp_feats(b))
        if self.kde:
            out = out + self.k_lin(self.kde_feats(b))
        return out

    @torch.no_grad()
    def grp_feats(self, b):
        im, cm = b["in_m"], b["cm"]
        B, Mn = im.shape
        ok0 = cm & (b["hm"].any(1) | b["um"])[:, None]
        s0 = self._s.detach().masked_fill(~ok0, 0.0)
        zs = E.z_in_feed(s0, im)
        gid = group_ids(b["f"][..., 1], im)
        w = im.float()
        n = torch.zeros(B, Mn, device=im.device).scatter_add(1, gid, w)
        sm = torch.zeros(B, Mn, device=im.device).scatter_add(1, gid, zs * w)
        mx = torch.full((B, Mn), -float("inf"), device=im.device).scatter_reduce(1, gid, zs.masked_fill(~im, -float("inf")), "amax")
        gn = n.gather(1, gid).clamp_min(1)
        gmean = sm.gather(1, gid) / gn
        gmax = mx.gather(1, gid).masked_fill(~im, 0.0)
        r_s = E.rank_avg(s0, im)
        feats = [torch.log1p(gn) / 6, gn / b["nm"][:, None].float(), gmean, gmax, zs - gmean, E.rank_in_cat(r_s, gid, im)[0] - 0.5,
                 E.rank_in_cat(E.rank_avg(b["f"][..., 3], im), gid, im)[0] - 0.5, E.rank_in_cat(E.rank_avg(b["f"][..., 4], im), gid, im)[0] - 0.5,
                 E.rank_avg(gmean, im) - 0.5]
        return torch.stack(feats, dim=-1) * w[..., None]

    @torch.no_grad()
    def kde_feats(self, b):
        C, im, cm = b["C"], b["in_m"], b["cm"]
        fid = b["fid"]
        feats = []
        C = C.half()
        for bank, owner in b["kb"]:
            K = bank.shape[0]
            se = [0.0 for _ in KDE_T]
            cnt = [0.0 for _ in KDE_TH]
            mx = None
            for i in range(0, K, KDE_CHUNK):
                X = C @ bank[i:i + KDE_CHUNK].half().T  # B x M x chunk, fp16
                X = X.masked_fill((owner[i:i + KDE_CHUNK][None] == fid[:, None])[:, None, :], -1.0)
                for t, T in enumerate(KDE_T):
                    se[t] = se[t] + torch.exp((X - 1) / T).sum(-1, dtype=torch.float32)
                for t, th in enumerate(KDE_TH):
                    cnt[t] = cnt[t] + (X > th).sum(-1).float()
                m_ = X.amax(-1).float()
                mx = m_ if mx is None else torch.maximum(mx, m_)
            feats += [1 + T * torch.log(se[t] / K + 1e-30).clamp_min(-1 / T) for t, T in enumerate(KDE_T)]
            feats += [torch.log1p(c) / 6 for c in cnt] + [mx]
        x = torch.stack(feats, dim=-1) * cm[..., None]
        r, rc = E.ranks_pair(x, b["cat"], im)
        return torch.cat([x, r - 0.5, rc - 0.5], dim=-1) * im[..., None]

    # ---- item 4: per-event context from H·H^T
    @torch.no_grad()
    def hist_feats(self, b):
        H, hm, in_h = b["H"], b["hm"], b["in_h"]
        B, Hn = hm.shape
        dev = H.device
        G = H @ H.transpose(1, 2)
        ar = torch.arange(Hn, device=dev)
        valid = hm[:, :, None] & hm[:, None, :] & (ar[:, None] != ar[None, :])[None]
        newer = (ar[None, :] < ar[:, None])[None]  # column j is newer than row i
        n9 = ((G > 0.9) & valid).sum(-1).float()
        near = (G > 0.7) & valid
        n7 = near.sum(-1).float()
        mx_new = G.masked_fill(~(valid & newer), 0.0).amax(-1).clamp_min(0)
        mx_old = G.masked_fill(~(valid & ~newer), 0.0).amax(-1).clamp_min(0)
        n7_new = (near & newer).sum(-1).float()
        s1 = (near & (b["hsrc"] == 1)[:, None, :]).sum(-1).float()
        same = ((b["hcat"][:, :, None] == b["hcat"][:, None, :]) & in_h[:, None, :] & newer).sum(-1).float() / ar.clamp_min(1).float()[None]
        feats = [torch.log1p(n9) / 5, torch.log1p(n7) / 5, mx_new, mx_old, torch.log1p(n7_new) / 5, (s1 > 0).float(), s1 / n7.clamp_min(1), same]
        return torch.stack(feats, dim=-1) * in_h[..., None]

    # ---- item 2: passport channels in the all-history per-pair conv
    def shape_conv(self, b, S, have, ok):
        if not self.convmeta:
            return super().shape_conv(b, S, have, ok)
        B, Hn, M = S.shape
        im = b["in_m"]
        pos = torch.arange(Hn, device=S.device)
        with torch.no_grad():
            m = ok[:, None].float()
            n = m.sum(2, keepdim=True).clamp_min(1)
            mu = (S.detach() * m).sum(2, keepdim=True) / n
            sd = (((S.detach() - mu) ** 2 * m).sum(2, keepdim=True) / n).sqrt().clamp_min(1e-3)
            z = ((S.detach() - mu) / sd).clamp(-5, 5) * m * have[:, :, None]
            same = (b["hcat"][:, :, None] == b["cat"][:, None]) & have[:, :, None]
        lp = (torch.log1p(pos.float()) / np.log(E.USER_POS))[None, :, None].expand(B, -1, M)
        hv = have[:, :, None].expand(-1, -1, M).float()
        x = torch.stack([S * hv, z, same.float(), hv, lp], dim=-1).permute(0, 2, 1, 3)[im]  # N x H x 5
        hm = have[:, None].expand(-1, M, -1)[im]  # N x H
        meta = (self.cm_ev(b["hev"]) + self.cm_src(b["hsrc"])) * have[..., None]  # B x H x 8
        rows = torch.arange(B, device=S.device)[:, None].expand(-1, M)[im]  # N: feed of each candidate
        x = torch.cat([x, meta[rows]], dim=-1)  # N x H x 13
        x = F.gelu(self.conv1(x.permute(0, 2, 1)))
        x = x + F.gelu(self.conv2(x))
        x = x + F.gelu(self.conv3(x))
        nn_ = hm.sum(1, keepdim=True).clamp_min(1).float()
        mx = x.masked_fill(~hm[:, None], -float("inf")).amax(2)
        mx = torch.where(hm.any(1, keepdim=True), mx, torch.zeros_like(mx))
        mean = (x * hm[:, None]).sum(2) / nn_
        g = self.conv_out(torch.cat([mx, mean, x[:, :, 0]], dim=1))
        out = torch.zeros(B, M, E.CONV_OUT, device=S.device, dtype=g.dtype).masked_scatter(im[..., None], g)
        sc = self.conv_sc(out)
        r, rc = E.ranks_pair(sc, b["cat"], im)
        return [out, sc, r, rc]

    # ---- item 6: learned per-feed inverse temperature of the training loss
    def loss(self, b):
        if not self.ftemp:
            return super().loss(b)
        assert not (self.pop_a or self.aux_w or self.ls or self.tau != 1.0 or self.r_w != 1.0)
        L = self(b)
        m = b["in_m"]
        pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
        with torch.no_grad():
            Ld = L.detach().float()
            w = m.float()
            nm = w.sum(1).clamp_min(1)
            mu = (Ld * w).sum(1) / nm
            sd = (((Ld - mu[:, None]) ** 2 * w).sum(1) / nm).sqrt()
            mxv = Ld.masked_fill(~m, -float("inf")).amax(1)
            p = torch.softmax(Ld.masked_fill(~m, -float("inf")), dim=1)
            ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1) / torch.log(nm.clamp_min(2))
            x = torch.stack([torch.log(nm) / 6, torch.log1p(b["nh"].float()) / 6, sd.clamp_max(5) / 3, ((mxv - mu) / sd.clamp_min(1e-3)).clamp_max(10) / 5,
                             ent, b["um"].float()], dim=-1)
        lb = 1.5 * torch.tanh(self.ft_net(x)[:, 0] / 1.5)
        self._lb = lb.detach()
        return feed_loss(L * lb.exp()[:, None], pos, neg).mean()
