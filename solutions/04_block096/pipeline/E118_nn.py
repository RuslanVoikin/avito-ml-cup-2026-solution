"""E118 (H21): копия analysis/E048_nn.py (E049 = --shape conv --conv-k 1 --pair 8), новое только --loss: sm (как E048) или mix (E114):
softmax по ленте L2 + λ·LambdaLoss NDCG-Loss2++ (μ = 10, σ = 1, ранги по текущим скорам), функция lambda_feed_losses дословно из analysis/E114_nn.py.

  python -I pipeline/E118_nn.py train --level 2 --epochs 8 --seed 0 --pair 8 --shape conv --conv-k 1 --train-cache data/cache/b1_full --train-mod 1 \
      --no-holdout-train --emb-cpu --budget 14000 --max-min 0 --root runs/118_full_mix --tag fullmix --loss mix --lam 0.065

Ниже — исходное описание E048.
E048: профиль близостей S_ij = h_i W c_j к истории как вход MLP. Копия analysis/E047_nn.py, новое только --shape; без него модель та же (L2).

  python -I pipeline/E048_nn.py train --level 2 --seed 0 --epochs 4 --max-min 0 --shape prof --root runs/048_profile --tag prof

Все размеры, K, пороги и корзины заданы до запуска (пороги выбраны по перцентилям S на отложенных лентах train, E048_shape.py) и по val не подбираются.
--shape prof: верхние 16 S_ij, 5 квантилей, доли и счётчики выше 4 порогов; ранги в ленте и в категории ленты.
--shape near: те же 16 событий: S и ранги, номер в истории и его ранги, тип, источник, та же категория; общий кодировщик на слот, слоты плоско в MLP. Времени события в данных нет, возраст = номер.
--shape map: мягкая гистограмма S (10 корзин) по 9 корзинам давности (log2 номера): log-счётчики и отклонения в ленте и в категории ленты, плоско в MLP.
--shape conv: S по истории как сигнал кандидата: 1D-свёртка с расширением, пулы max, mean, новейшее событие; 4 скаляра и их ранги.
--conv-k: ширина ядра (1 — сеть на событие без порядка истории, остальное то же). --conv-lesion через запятую: s, z, same, lp (каналы), max, mean, new (пулы), zc (z считается внутри категории ленты, а не по всей ленте).
"""
import argparse
import math
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

CACHE = ROOT / "data" / "cache" / "b1"
DIM = 128
EV, SRC, NCAT = 32, 32, 64
USER_EV, USER_POS = 31, 256
# размеры фиксированы заранее, подбора нет
D_TOK, D_CAT, HIDDEN, HEADS, D_KEY, D_VAL = 64, 16, 256, 4, 16, 16
T_INIT = (0.02, 0.05, 0.1, 0.3)
PAIR_HIDDEN = 128
SHAPES = ("", "prof", "near", "map", "conv", "zsm")
PROF_K = 16
PROF_Q = (0.1, 0.25, 0.5, 0.75, 0.9)
PROF_TH = (0.3, 0.5, 0.7, 0.85)  # перцентили S на отложенных лентах train: 16%, 57%, 86%, 98%
PROF_PAD = -1.0  # S ниже почти не бывает: 0.1 перцентиль 0.08
NEAR_D, NEAR_OUT = 8, 12
MAP_AGES, MAP_BINS, MAP_LO, MAP_STEP = 9, 10, 0.1, 0.1  # центры корзин 0.1 ... 1.0
CONV_CH, CONV_OUT, CONV_SC = 16, 32, 4
ZSM_T = (0.25, 0.5, 1.0, 2.0)  # на шкале z; при малом T это максимум, при большом среднее
LESIONS = frozenset({"noqk", "linphi", "nog", "nod", "nocat", "norank", "noval", "nosum", "valuni", "valmeta", "valemb", "vcat", "vev", "vsrc", "vpos"})
NUM_F = 5


class Split:
    """Все массивы на GPU, батч собирается индексами без загрузчика."""

    def __init__(self, name, dev, extra=True, cache=None, emb_cpu=False):
        p = Path(cache or CACHE) / name
        self.emb_cpu = emb_cpu
        L = lambda k: np.load(p / f"{k}.npy")  # noqa: E731
        self.dev, self.extra = dev, extra
        self.feed, self.h250 = L("feed"), L("h250")
        mlen, hlen = L("mlen").astype(np.int64), L("hlen").astype(np.int64)
        self.mlen_np = mlen
        self.target_np, self.item_np = L("target"), L("item")
        cidx, hidx = L("cidx"), L("hidx")
        coff, hoff = np.r_[0, np.cumsum(mlen)], np.r_[0, np.cumsum(hlen)]
        self.coff_np = coff
        fid = np.repeat(np.arange(len(mlen)), mlen)
        ok = cidx >= 0
        self.npos = np.bincount(fid[ok], self.target_np[ok] > 0, len(mlen)).astype(np.int64)
        self.nneg = np.bincount(fid[ok], self.target_np[ok] == 0, len(mlen)).astype(np.int64)
        self.npos_all = np.bincount(fid, self.target_np > 0, len(mlen)).astype(np.int64)
        self.nneg_all = np.bincount(fid, self.target_np == 0, len(mlen)).astype(np.int64)
        hok = hidx >= 0
        self.nhist = np.bincount(np.repeat(np.arange(len(hlen)), hlen)[hok], minlength=len(hlen)).astype(np.int64)
        T = lambda a: torch.from_numpy(a).to(dev)  # noqa: E731
        if emb_cpu:
            self.E = torch.from_numpy(L("emb"))
        else:
            self.E = T(L("emb"))
            self.nrm = torch.cat([self.E[i:i + 2_000_000].float().norm(dim=1).clamp_min(1e-6) for i in range(0, len(self.E), 2_000_000)])
        self.U = T(L("user"))
        self.mlen, self.hlen, self.coff, self.hoff = T(mlen), T(hlen), T(coff), T(hoff)
        self.cidx, self.hidx, self.hev = T(cidx), T(hidx), T(L("hev"))
        self.target = T(self.target_np)
        if extra:
            self.f, self.cat, self.hcat, self.hsrc = T(L("f")), T(L("cat")), T(L("hcat")), T(L("hsrc"))

    def emb(self, idx):
        i = idx.clamp_min(0)
        if self.emb_cpu:
            e = self.E[i.cpu()].to(self.dev).float()
            return e / e.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return self.E[i].float() / self.nrm[i][..., None]

    def batch(self, ids):
        M, H = self.mlen[ids], self.hlen[ids]
        ar_m, ar_h = torch.arange(int(M.max()), device=self.dev), torch.arange(max(int(H.max()), 1), device=self.dev)
        in_m, in_h = ar_m[None] < M[:, None], ar_h[None] < H[:, None]
        cp = (self.coff[ids, None] + ar_m).clamp_max(len(self.cidx) - 1)
        hp = (self.hoff[ids, None] + ar_h).clamp_max(max(len(self.hidx) - 1, 0))
        cid, hid = self.cidx[cp], self.hidx[hp]
        cm, hm = in_m & (cid >= 0), in_h & (hid >= 0)
        u = self.U[ids].float()
        un = u.norm(dim=1, keepdim=True)
        b = dict(C=self.emb(cid) * cm[..., None], H=self.emb(hid) * hm[..., None], cm=cm, hm=hm, in_m=in_m, in_h=in_h, y=self.target[cp],
                 u=u / un.clamp_min(1e-6), um=un[:, 0] > 0, ar_h=ar_h, nm=M, nh=H)
        if self.extra:
            b.update(f=self.f[cp], cat=self.cat[cp].long().clamp(0, NCAT - 1), hcat=self.hcat[hp].long().clamp(0, NCAT - 1),
                     hsrc=self.hsrc[hp].long().clamp(0, SRC - 1), hev=self.hev[hp].long().clamp(0, EV - 1))
        return b


def rank_avg(x, mask):
    """Средний ранг в ленте в [0, 1]; ничьи получают среднее, поэтому порядок массива не просачивается."""
    v = x.masked_fill(~mask, float("inf"))
    s = v.sort(dim=1).values
    lo = torch.searchsorted(s, v, right=False).float()
    hi = torch.searchsorted(s, v, right=True).float()
    n = mask.sum(1, keepdim=True).float()
    return (((lo + hi - 1) / 2) / (n - 1).clamp_min(1)).masked_fill(~mask, 0.5)


def rank_in_cat(r, cat, mask):
    """Ранг внутри категории ленты по готовому рангу r в [0, 1]; второй выход — число кандидатов этой категории в ленте."""
    key = (cat.float() * 2 + r).masked_fill(~mask, float("inf"))
    s = key.sort(dim=1).values
    lo = torch.searchsorted(s, key, right=False).float()
    hi = torch.searchsorted(s, key, right=True).float()
    edge_l = (cat.float() * 2 - 0.5)
    edge_r = (cat.float() * 2 + 1.5)
    a = torch.searchsorted(s, edge_l).float()
    z = torch.searchsorted(s, edge_r).float()
    cnt = z - a
    return (((lo + hi - 1) / 2 - a) / (cnt - 1).clamp_min(1)).masked_fill(~mask, 0.5), cnt


def ranks_pair(x, cat, mask):
    """Ранг в ленте и в категории ленты по каждому столбцу x: B x M x C."""
    B, M, C = x.shape
    xf = x.detach().permute(0, 2, 1).reshape(B * C, M)
    mf, cf = mask.repeat_interleave(C, 0), cat.repeat_interleave(C, 0)
    r = rank_avg(xf, mf)
    rc = rank_in_cat(r, cf, mf)[0]
    return r.view(B, C, M).permute(0, 2, 1), rc.view(B, C, M).permute(0, 2, 1)


def z_groups(x, cat, mask):
    """Отклонение x (B x M x C) от среднего по категории ленты, в сд категории."""
    B, M, C = x.shape
    idx = cat[..., None].expand(-1, -1, C)
    w = mask[..., None].float().expand_as(x)
    n = torch.zeros(B, NCAT, C, device=x.device).scatter_add(1, idx, w)
    sm = torch.zeros(B, NCAT, C, device=x.device).scatter_add(1, idx, x * w)
    mu = (sm / n.clamp_min(1)).gather(1, idx)
    s2 = torch.zeros(B, NCAT, C, device=x.device).scatter_add(1, idx, (x - mu) ** 2 * w)
    sd = (s2 / n.clamp_min(1)).gather(1, idx).sqrt().clamp_min(1e-3)
    return ((x - mu) / sd).clamp(-5, 5) * w


def z_in_feed(x, mask):
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp_min(1)
    mu = (x * m).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-3)
    return (((x - mu) / sd).clamp(-5, 5)) * m


class Knots(nn.Module):
    """Кусочно-линейная функция на K голов: линейная часть и изломы; без индексных обращений, у них медленный обратный ход на сотнях миллионов пар."""

    def __init__(self, k, knots, identity=True):
        super().__init__()
        self.knots = knots
        self.lin = nn.Parameter(torch.full((k,), 1.0 if identity else 0.0))
        self.w = nn.Parameter(torch.zeros(k, len(knots)))

    def forward(self, x):
        """x: B x A x C -> B x K x A x C"""
        y = self.lin[None, :, None, None] * x[:, None]
        for r, t in enumerate(self.knots):
            y = y + self.w[:, r][None, :, None, None] * F.relu(x[:, None] - t)
        return y


class Block(nn.Module):
    def __init__(self, d, drop=0.1):
        super().__init__()
        self.n, self.a, self.b, self.d = nn.LayerNorm(d), nn.Linear(d, d * 2), nn.Linear(d * 2, d), nn.Dropout(drop)

    def forward(self, x):
        return x + self.d(self.b(F.gelu(self.a(self.n(x)))))


class Net(nn.Module):
    def __init__(self, level, meta=True, lesions=(), heads=HEADS, t_init=T_INIT, pair=0, pair_only=False, comp=False, shape="", conv_k=5, conv_lesion=()):
        super().__init__()
        assert shape in SHAPES, shape
        self.shape, self.conv_les = shape, frozenset(conv_lesion)
        assert self.conv_les <= {"s", "z", "same", "lp", "max", "mean", "new", "zc"}, self.conv_les
        self.pair, self.pair_only, self.comp = pair, pair_only, comp
        self.level, self.meta = level, meta  # meta=False: токен события без категории, типа и источника, без b_k (лесион)
        self.les, self.heads = frozenset(lesions), heads
        assert self.les <= LESIONS, self.les - LESIONS
        self.W = nn.Parameter(torch.eye(DIM))
        self.log_T = nn.Parameter(torch.tensor(float(np.log(0.1))))
        self.raw_d = nn.Parameter(torch.tensor(float(np.log(0.99 / 0.01))))
        self.log_a = nn.Parameter(torch.tensor(float(np.log(10.0))))
        self.u_w = nn.Parameter(torch.tensor(1.0))
        if level < 1:
            return
        self.cat_e = nn.Embedding(NCAT, D_CAT)
        self.c_proj = nn.Linear(DIM, D_TOK)
        self.u_proj = nn.Linear(DIM, D_TOK // 2)
        n_num = NUM_F * 4 + 4 + 8 + 2  # f, ранг, отклонение, ранг в категории; контекст; s и dot с рангами; флаги
        n_in = D_TOK + D_CAT + D_TOK // 2 + n_num
        if level >= 2:
            d = D_TOK
            self.h_proj = nn.Linear(DIM, d)
            self.h_cat, self.h_ev, self.h_src, self.h_pos = nn.Embedding(NCAT, d), nn.Embedding(EV, d), nn.Embedding(SRC, d), nn.Embedding(USER_POS + 1, d)
            self.h_miss = nn.Parameter(torch.zeros(d))
            self.h_norm = nn.LayerNorm(d)
            self.q_net = nn.Sequential(nn.Linear(D_TOK + D_CAT + NUM_F * 4 + 4, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, d))
            self.gate = nn.Linear(d, heads)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, 0.5413)  # softplus = 1
            self.phi = Knots(heads, (0.4, 0.7, 0.9), identity=True)
            self.key_h = nn.Linear(d, heads * D_KEY)
            self.key_q = nn.Linear(d, heads * D_KEY)
            nn.init.zeros_(self.key_h.weight)
            nn.init.zeros_(self.key_h.bias)
            self.same_cat = nn.Parameter(torch.zeros(heads))
            self.head_T = nn.Parameter(torch.tensor(t_init).log())
            self.head_d = nn.Parameter(torch.full((heads,), float(np.log(0.99 / 0.01))))
            self.val_h = nn.Linear(d, heads * D_VAL)
            n_in += heads * (2 + D_VAL)
        if pair:
            n_in += 2 + D_VAL
        if comp:
            n_in += heads * 3
        n_in += {"": 0, "prof": (PROF_K + len(PROF_Q)) * 3 + len(PROF_TH) * 4, "near": PROF_K * NEAR_OUT, "map": MAP_AGES * MAP_BINS * 3, "conv": CONV_OUT + CONV_SC * 3, "zsm": len(ZSM_T) * 3}[shape]
        self.head_in = nn.Linear(n_in, HIDDEN)
        self.block1 = Block(HIDDEN)
        self.block2 = Block(HIDDEN)
        self.out_norm = nn.LayerNorm(HIDDEN)
        self.out = nn.Linear(HIDDEN, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if pair:  # после остальных модулей, чтобы их инициализация не менялась
            self.pair_prod = nn.Linear(DIM, D_TOK)
            self.pair_net = nn.Sequential(nn.Linear(3 * D_TOK + 2, PAIR_HIDDEN), nn.GELU(), nn.Linear(PAIR_HIDDEN, PAIR_HIDDEN), nn.GELU(), nn.Linear(PAIR_HIDDEN, 1 + D_VAL))
            self.pair_logT = nn.Parameter(torch.tensor(float(np.log(0.1))))
        if comp:
            self.comp_T = nn.Parameter(torch.tensor(t_init).log())
            self.comp_d = nn.Parameter(torch.full((heads,), float(np.log(0.99 / 0.01))))
        if shape == "near":
            self.near_ev, self.near_src, self.near_pos = nn.Embedding(EV, NEAR_D), nn.Embedding(SRC, NEAR_D), nn.Embedding(USER_POS, NEAR_D)
            self.near_net = nn.Sequential(nn.Linear(8 + 3 * NEAR_D, 32), nn.GELU(), nn.Linear(32, NEAR_OUT))
        if shape == "conv":
            self.conv1 = nn.Conv1d(5, CONV_CH, conv_k, padding=conv_k // 2)
            self.conv2 = nn.Conv1d(CONV_CH, CONV_CH, conv_k, padding=conv_k // 2 * 2, dilation=2)
            self.conv3 = nn.Conv1d(CONV_CH, CONV_CH, conv_k, padding=conv_k // 2 * 4, dilation=4)
            self.conv_out = nn.Linear(CONV_CH * 3, CONV_OUT)
            self.conv_sc = nn.Linear(CONV_OUT, CONV_SC)
        if shape == "zsm":
            self.zsm_T = nn.Parameter(torch.tensor(ZSM_T).log())
            self.zsm_d = nn.Parameter(torch.full((len(ZSM_T),), float(np.log(0.99 / 0.01))))

    def similarity(self, b):
        """S: B x (H+1) x M, последняя строка — пользователь."""
        Hu = torch.cat([b["H"], b["u"][:, None]], dim=1) @ self.W
        return Hu @ b["C"].transpose(1, 2)

    def s_bilinear(self, b, S):
        """Формула E036 с user. Возвращает скор (где нет событий, -inf не допускается: флаг ok)."""
        T = self.log_T.exp()
        ld = F.logsigmoid(self.raw_d)
        x = S[:, :-1] * (ld * b["ar_h"]).exp()[None, :, None]
        x = (x / T).masked_fill(~b["hm"][:, :, None], -float("inf"))
        # лента без событий и без пользователя: строка пользователя остаётся нулевой, иначе logsumexp пуст и градиент NaN
        drop_u = ~b["um"] & b["hm"].any(1)
        xu = (self.u_w * S[:, -1:] / T).masked_fill(drop_u[:, None, None], -float("inf"))
        return T * torch.logsumexp(torch.cat([x, xu], dim=1), dim=1)

    def tokens(self, b):
        """Токены событий и строка пользователя: B x H1 x d, а также сырые векторы, категории и маска."""
        B, Hn = b["H"].shape[:2]
        dev = b["H"].device
        pad = lambda v, x: torch.cat([x, torch.full((B, 1), v, device=dev, dtype=x.dtype)], dim=1)  # noqa: E731
        hcat, hev, hsrc = pad(0, b["hcat"]), pad(USER_EV, b["hev"]), pad(0, b["hsrc"])
        pos = torch.arange(Hn + 1, device=dev)
        pos = torch.where(pos == Hn, USER_POS, pos).clamp_max(USER_POS)
        H_raw = torch.cat([b["H"], b["u"][:, None]], dim=1)
        miss = torch.cat([b["in_h"] & ~b["hm"], ~b["um"][:, None]], dim=1)
        te = self.h_proj(H_raw) + miss[..., None] * self.h_miss
        tm_ = self.h_pos(pos)[None]
        if self.meta:
            tm_ = tm_ + self.h_cat(hcat) + self.h_ev(hev) + self.h_src(hsrc)
        tok = self.h_norm(te + tm_)
        self._val_tok = self.h_norm(tm_) if "valmeta" in self.les else self.h_norm(te) if "valemb" in self.les else tok
        one = {"vcat": lambda: self.h_cat(hcat), "vev": lambda: self.h_ev(hev), "vsrc": lambda: self.h_src(hsrc), "vpos": lambda: self.h_pos(pos)[None].expand_as(te)}
        for k_, f_ in one.items():
            if k_ in self.les:
                self._val_tok = self.h_norm(f_())
        tm = torch.cat([b["in_h"], torch.ones((B, 1), dtype=torch.bool, device=dev)], dim=1)  # токен пользователя всегда есть, иначе softmax пуст
        return tok, H_raw, hcat, pos, tm, ~miss

    def attention(self, b, q, S, tk):
        tok, _, hcat, pos, tm, _ = tk
        B, Hn, M = S.shape[0], b["H"].shape[1], S.shape[2]
        dev = S.device
        K_ = self.heads
        g = torch.ones((B, Hn + 1, K_), device=dev) if "nog" in self.les else F.softplus(self.gate(tok))  # B x H1 x K
        idx = pos.float().where(pos != USER_POS, torch.zeros_like(pos, dtype=torch.float))
        dec = torch.ones((K_, Hn + 1), device=dev) if "nod" in self.les else (F.logsigmoid(self.head_d)[:, None] * idx[None]).exp()  # K x H1
        g = g.permute(0, 2, 1) * dec[None]  # B x K x H1
        phi = self.phi.lin[None, :, None, None] * S[:, None] if "linphi" in self.les else self.phi(S)  # B x K x H1 x M
        x = g[..., None] * phi
        if "noqk" not in self.les:
            kh = self.key_h(tok).view(B, Hn + 1, K_, D_KEY).permute(0, 2, 1, 3)
            kq = self.key_q(q).view(B, M, K_, D_KEY).permute(0, 2, 3, 1)
            x = x + kh @ kq / D_KEY ** 0.5
        if self.meta and "nocat" not in self.les:
            x = x + self.same_cat[None, :, None, None] * (hcat[:, :, None] == b["cat"][:, None, :])[:, None]
        T = self.head_T.exp()[None, :, None, None]
        x = (x / T).masked_fill(~tm[:, None, :, None], -float("inf"))
        sm = (T[:, :, 0] * torch.logsumexp(x, dim=2)).permute(0, 2, 1)  # B x M x K
        if "valuni" in self.les:
            y = (dec[None, :, :, None] / T).masked_fill(~tm[:, None, :, None], -float("inf"))
            p = torch.softmax(y, dim=2).expand(-1, -1, -1, M).permute(0, 1, 3, 2)
        else:
            p = torch.softmax(x, dim=2).permute(0, 1, 3, 2)  # B x K x M x H1
        val = self.val_h(self._val_tok).view(B, Hn + 1, K_, D_VAL).permute(0, 2, 1, 3)  # B x K x H1 x dv
        v = (p @ val).permute(0, 2, 1, 3).flatten(2)  # B x M x K*dv
        return sm, v

    def competition(self, b, S, tk):
        """Кандидаты конкурируют за событие: softmax по столбцам S вместо суммы по строкам. Выход: B x M x K."""
        _, _, _, pos, _, have = tk
        cm = b["cm"]
        T = self.comp_T.exp()[None, :, None, None]
        x = (S[:, None] / T).masked_fill(~cm[:, None, None, :], -float("inf"))
        x = torch.where(cm.any(1)[:, None, None, None], x, torch.zeros_like(x))  # лента без эмбеддингов кандидатов: равные доли
        P = torch.softmax(x, dim=3)  # B x K x H1 x M
        idx = pos.float().where(pos != USER_POS, torch.zeros_like(pos, dtype=torch.float))
        w = (F.logsigmoid(self.comp_d)[:, None] * idx[None]).exp()[None] * have[:, None].float()  # B x K x H1
        c = (w[..., None] * P).sum(2) / w.sum(2, keepdim=True).clamp_min(1e-6)  # B x K x M
        return (c * b["nm"][:, None, None].float()).permute(0, 2, 1)

    def pair_scores(self, b, q, S, tk):
        """Попарная сеть по K ближайшим к кандидату событиям. Выход: скор B x M x 1 и вектор B x M x dv."""
        tok, H_raw, hcat, _, _, have = tk
        M = S.shape[2]
        k = min(self.pair, S.shape[1])
        with torch.no_grad():
            top_v, top_i = S.masked_fill(~have[:, :, None], -float("inf")).topk(k, dim=1)  # B x k x M
            sel = torch.isfinite(top_v)
            same = (hcat[:, :, None] == b["cat"][:, None, :]).gather(1, top_i).float()
        S_sel = S.gather(1, top_i)  # градиент к W идёт
        take = lambda x: x.unsqueeze(2).expand(-1, -1, M, -1).gather(1, top_i[..., None].expand(-1, -1, -1, x.shape[-1]))  # noqa: E731
        ti, hi = take(tok), take(H_raw)
        prod = self.pair_prod(hi * b["C"][:, None])
        qq = q[:, None].expand(-1, k, -1, -1)
        o = self.pair_net(torch.cat([ti, qq, prod, S_sel[..., None], same[..., None]], dim=-1)) * sel[..., None]  # B x k x M x (1+dv)
        T = self.pair_logT.exp()
        p = (o[..., 0] / T).masked_fill(~sel, -float("inf"))
        p = torch.where(sel.any(1, keepdim=True), p, torch.zeros_like(p))  # у кандидата нет пар: нулевой скор и нулевой вектор
        s = T * torch.logsumexp(p, dim=1)
        w = torch.softmax(p, dim=1)[..., None]
        return s, (w * o[..., 1:]).sum(1)

    def shape_prof(self, b, S, have, ok):
        B, Hn, M = S.shape
        with torch.no_grad():
            srt, si = S.detach().masked_fill(~have[:, :, None], -float("inf")).sort(dim=1, descending=True)
            n = have.sum(1)  # B
            cnt = torch.stack([((S.detach() >= t) & have[:, :, None]).sum(1).float() for t in PROF_TH], dim=-1)  # B x M x t
        k = min(PROF_K, Hn)
        top = S.gather(1, si[:, :k]).permute(0, 2, 1)  # B x M x k, градиент к W идёт
        sel = (torch.arange(k, device=S.device)[None] < n[:, None])[:, None]  # B x 1 x k
        qi = torch.stack([(((1 - q) * (n - 1).clamp_min(0).float()).long()) for q in PROF_Q], dim=1)  # B x q
        qv = S.gather(1, si.gather(1, qi[:, :, None].expand(-1, -1, M))).permute(0, 2, 1)
        qsel = (n > 0)[:, None, None]
        vals = torch.cat([top, S.new_full((B, M, PROF_K - k), PROF_PAD), qv], dim=-1)
        keep = torch.cat([sel.expand(-1, M, -1), torch.zeros((B, M, PROF_K - k), dtype=torch.bool, device=S.device), qsel.expand(-1, M, len(PROF_Q))], dim=-1) & ok[..., None]
        vals = vals.where(keep, S.new_tensor(PROF_PAD))
        lc = torch.log1p(cnt) / 6
        share = cnt / n[:, None, None].clamp_min(1).float()
        r, rc = ranks_pair(vals, b["cat"], ok)
        rl, rlc = ranks_pair(lc, b["cat"], ok)
        return [vals, r, rc, share, lc, rl, rlc]

    def shape_near(self, b, S, have, ok):
        B, Hn, M = S.shape
        k = min(PROF_K, Hn)
        with torch.no_grad():
            tv, ti = S.detach().masked_fill(~have[:, :, None], -float("inf")).topk(k, dim=1)  # B x k x M
            sel = torch.isfinite(tv) & ok[:, None]
            if k < PROF_K:
                sel = torch.cat([sel, torch.zeros((B, PROF_K - k, M), dtype=torch.bool, device=S.device)], dim=1)
                ti = torch.cat([ti, torch.zeros((B, PROF_K - k, M), dtype=ti.dtype, device=S.device)], dim=1)
        pick = lambda x: x[:, :, None].expand(-1, -1, M).gather(1, ti)  # noqa: E731
        s_top = S.gather(1, ti.clamp_max(Hn - 1)).where(sel, S.new_tensor(PROF_PAD)).permute(0, 2, 1)  # B x M x K
        pos = ti.permute(0, 2, 1)
        lp = (torch.log1p(pos.float()) / np.log(USER_POS)) * sel.permute(0, 2, 1)
        with torch.no_grad():
            r, rc = ranks_pair(s_top, b["cat"], ok)
            # ранг номера ближайшего события: у кого среди кандидатов близкое событие новее
            rp, rpc = ranks_pair(lp.where(sel.permute(0, 2, 1), torch.full_like(lp, 2.0)), b["cat"], ok)
        same = (pick(b["hcat"]) == b["cat"][:, None]).permute(0, 2, 1)
        sl = sel.permute(0, 2, 1)
        ev, src = pick(b["hev"]).permute(0, 2, 1), pick(b["hsrc"]).permute(0, 2, 1)
        num = torch.stack([s_top, r, rc, lp, rp, rpc, (same & sl).float(), sl.float()], dim=-1)  # B x M x K x 8
        emb = torch.cat([self.near_ev(ev), self.near_src(src), self.near_pos(pos.clamp_max(USER_POS - 1))], dim=-1) * sl[..., None]
        return [self.near_net(torch.cat([num, emb], dim=-1)).flatten(2)]

    def shape_map(self, b, S, have, ok):
        B, Hn, M = S.shape
        x = ((S - MAP_LO) / MAP_STEP).clamp(0, MAP_BINS - 1)
        lo = x.detach().floor().long().clamp_max(MAP_BINS - 2)
        fr = x - lo
        pos = torch.arange(Hn, device=S.device)
        ab = torch.where(pos == 0, 0, torch.floor(torch.log2(pos.clamp_min(1).float())).long() + 1).clamp_max(MAP_AGES - 1)
        idx = (ab[None, :, None] * MAP_BINS + lo).permute(0, 2, 1)  # B x M x H
        w = (have[:, :, None] & ok[:, None]).float().permute(0, 2, 1)
        fr = fr.permute(0, 2, 1)
        c = torch.zeros(B, M, MAP_AGES * MAP_BINS, device=S.device, dtype=S.dtype)
        c = c.scatter_add(2, idx, (1 - fr) * w).scatter_add(2, idx + 1, fr * w)
        lc = torch.log1p(c) / 3
        with torch.no_grad():
            d = lc.detach()
            z = torch.stack([z_in_feed(d[..., j], ok) for j in range(d.shape[-1])], dim=-1)
            zc = z_groups(d, b["cat"], ok)
        return [lc, z, zc]

    def shape_conv(self, b, S, have, ok):
        B, Hn, M = S.shape
        im = b["in_m"]
        pos = torch.arange(Hn, device=S.device)
        with torch.no_grad():
            m = ok[:, None].float()
            n = m.sum(2, keepdim=True).clamp_min(1)
            mu = (S.detach() * m).sum(2, keepdim=True) / n
            sd = (((S.detach() - mu) ** 2 * m).sum(2, keepdim=True) / n).sqrt().clamp_min(1e-3)
            z = ((S.detach() - mu) / sd).clamp(-5, 5) * m * have[:, :, None]
            if "zc" in self.conv_les:  # насколько кандидат выделяется для этого события среди кандидатов своей категории
                z = z_groups(S.detach().permute(0, 2, 1), b["cat"], ok).permute(0, 2, 1) * have[:, :, None]
            same = (b["hcat"][:, :, None] == b["cat"][:, None]) & have[:, :, None]
        lp = (torch.log1p(pos.float()) / np.log(USER_POS))[None, :, None].expand(B, -1, M)
        hv = have[:, :, None].expand(-1, -1, M).float()
        L_ = self.conv_les
        ch = [(S * hv) * ("s" not in L_), z * ("z" not in L_), same.float() * ("same" not in L_), hv, lp * ("lp" not in L_)]
        x = torch.stack(ch, dim=-1).permute(0, 2, 1, 3)[im]  # N x H x 5
        hm = have[:, None].expand(-1, M, -1)[im]  # N x H
        x = F.gelu(self.conv1(x.permute(0, 2, 1)))
        x = x + F.gelu(self.conv2(x))
        x = x + F.gelu(self.conv3(x))  # N x C x H
        nn_ = hm.sum(1, keepdim=True).clamp_min(1).float()
        mx = x.masked_fill(~hm[:, None], -float("inf")).amax(2)
        mx = torch.where(hm.any(1, keepdim=True), mx, torch.zeros_like(mx))
        mean = (x * hm[:, None]).sum(2) / nn_
        g = self.conv_out(torch.cat([mx * ("max" not in L_), mean * ("mean" not in L_), x[:, :, 0] * ("new" not in L_)], dim=1))
        out = torch.zeros(B, M, CONV_OUT, device=S.device, dtype=g.dtype).masked_scatter(im[..., None], g)
        sc = self.conv_sc(out)
        r, rc = ranks_pair(sc, b["cat"], im)
        return [out, sc, r, rc]

    def shape_zsm(self, b, S, have, ok):
        """Простая форма контраста: взвешенное степенное среднее z_ij по истории, без сети на событие."""
        pos = torch.arange(S.shape[1], device=S.device).float()
        with torch.no_grad():
            m = ok[:, None].float()
            n = m.sum(2, keepdim=True).clamp_min(1)
            mu = (S.detach() * m).sum(2, keepdim=True) / n
            sd = (((S.detach() - mu) ** 2 * m).sum(2, keepdim=True) / n).sqrt().clamp_min(1e-3)
            z = ((S.detach() - mu) / sd).clamp(-5, 5) * m
        T = self.zsm_T.exp()[None, :, None, None]
        lw = F.logsigmoid(self.zsm_d)[None, :, None] * pos[None, None]  # 1 x K x H
        lw = lw.masked_fill(~have[:, None], -float("inf"))
        some = have.any(1)
        lw = torch.where(some[:, None, None], lw, torch.zeros_like(lw))  # лента без событий: logsumexp не пуст, выход обнуляется ниже
        v = T[:, :, 0] * (torch.logsumexp(z[:, None] / T + lw[..., None], dim=2) - torch.logsumexp(lw, dim=2, keepdim=False)[..., None])  # B x K x M
        v = (v * ok[:, None].float() * some[:, None, None].float()).permute(0, 2, 1)  # B x M x K
        r, rc = ranks_pair(v, b["cat"], b["in_m"])
        return [v, r, rc]

    def forward(self, b):
        S = self.similarity(b)
        s = self.s_bilinear(b, S)
        a = self.log_a.exp()
        if self.level == 0:
            return a * s
        im = b["in_m"]
        ok = b["cm"] & (b["hm"].any(1) | b["um"])[:, None]
        s0 = s.masked_fill(~ok, 0.0)
        with torch.no_grad():
            feats, cat_cnt = [], None
            for i in range(NUM_F):
                f = b["f"][..., i]
                r = rank_avg(f, im)
                rc, cat_cnt = rank_in_cat(r, b["cat"], im)
                feats += [f, r, z_in_feed(f, im), rc]
            nm = b["nm"][:, None].float()
            ctx = [torch.log1p(b["nh"][:, None].float()).expand_as(cat_cnt) / 6, torch.log(nm).expand_as(cat_cnt) / 6, cat_cnt / nm, torch.log1p(cat_cnt) / 6]
            num = torch.stack(feats + ctx, dim=-1)
            d_u = (b["u"][:, None] @ b["C"].transpose(1, 2))[:, 0]
            r_s, r_u = rank_avg(s0, ok), rank_avg(d_u, b["cm"])
            sc = torch.stack([s0, z_in_feed(s0, ok), r_s, rank_in_cat(r_s, b["cat"], ok)[0], d_u, r_u, S[:, -1], rank_avg(S[:, -1], b["cm"])], dim=-1)
            flags = torch.stack([~b["cm"], (~ok) & b["cm"]], dim=-1).float()
        cp = self.c_proj(b["C"])
        ce = self.cat_e(b["cat"])
        up = self.u_proj(b["u"])[:, None].expand(-1, cp.shape[1], -1)
        parts = [cp, ce, up, num, sc, flags]
        if self.level >= 2:
            q = self.q_net(torch.cat([cp, ce, num], dim=-1))
            tk = self.tokens(b)
            if self.pair_only:
                sm = torch.zeros((*S.shape[::2], self.heads), device=S.device)
                v = torch.zeros((*S.shape[::2], self.heads * D_VAL), device=S.device)
            else:
                sm, v = self.attention(b, q, S, tk)
            with torch.no_grad():
                r_sm = torch.stack([rank_avg(sm[..., k], im) for k in range(self.heads)], dim=-1)
            if "norank" in self.les:
                r_sm = torch.zeros_like(r_sm)
            if "noval" in self.les:
                v = torch.zeros_like(v)
            if "nosum" in self.les:
                sm = torch.zeros_like(sm)
            parts += [sm, r_sm, v]
            if self.pair:
                ps, pv = self.pair_scores(b, q, S, tk)
                with torch.no_grad():
                    r_ps = rank_avg(ps, im)
                parts += [ps[..., None], r_ps[..., None], pv]
            if self.comp:
                c = self.competition(b, S, tk)
                with torch.no_grad():
                    r_c = torch.stack([rank_avg(c[..., k].detach(), b["cm"]) for k in range(self.heads)], dim=-1)
                    rc_c = torch.stack([rank_in_cat(r_c[..., k], b["cat"], b["cm"])[0] for k in range(self.heads)], dim=-1)
                parts += [torch.log(c * b["cm"][..., None] + 0.01), r_c, rc_c]
            if self.shape:
                # только события, без строки пользователя; кандидат без эмбеддинга получает заполнитель
                have = tk[-1][:, :-1]
                ok_ev = b["cm"] & have.any(1)[:, None]
                parts += getattr(self, f"shape_{self.shape}")(b, S[:, :-1], have, ok_ev)
        t = self.block2(self.block1(self.head_in(torch.cat(parts, dim=-1))))
        return a * s0 + self.out(self.out_norm(t))[..., 0]

    def loss(self, b):
        L = self(b)
        m = b["cm"] if self.level == 0 else b["in_m"]
        if getattr(self, "loss_kind", "sm") == "mix":
            return mix_feed_losses(L, m, b["y"], self.loss_lam, self.loss_mu).mean()
        pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
        neg_ls = torch.logsumexp(L.masked_fill(~neg, -float("inf")), dim=1, keepdim=True)
        lp = F.softplus(neg_ls - L.masked_fill(~pos, 0.0)) * pos
        return (lp.sum(1) / pos.sum(1)).mean()


LN2 = math.log(2.0)


def lambda_feed_losses(L, m, y, mu=10.0, sigma=1.0):
    """NDCG-Loss2++ на ленту (дословно analysis/E114_nn.py). L: B x M логиты, m: маска кандидатов, y: метки. Возвращает B лоссов."""
    B, Mx = L.shape
    dev = L.device
    pos, neg = m & (y > 0), m & (y == 0)
    with torch.no_grad():
        Ld = L.detach().float().masked_fill(~m, -float("inf"))
        order = Ld.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(1, Mx + 1, device=dev).expand(B, Mx).contiguous())
        invD = 1.0 / torch.log2(1.0 + rank.float())  # B x M
        disc = 1.0 / torch.log2(torch.arange(2, Mx + 2, device=dev, dtype=torch.float32))
        idcg = torch.cat([torch.zeros(1, device=dev), disc.cumsum(0)])[pos.sum(1)]  # B
        G = pos.float() / idcg.clamp_min(1e-9)[:, None]
        pm = pos[:, :, None] & neg[:, None, :]
        rho = (invD[:, :, None] - invD[:, None, :]).abs()
        k = (rank[:, :, None] - rank[:, None, :]).abs().float()
        delta = (1.0 / torch.log2(1.0 + k).clamp_min(1e-9) - 1.0 / torch.log2(2.0 + k)).abs()
        w = ((mu * delta + rho) * G[:, :, None]).masked_fill(~pm, 0.0)
    d = (L[:, :, None] - L[:, None, :]).float().masked_fill(~pm, 0.0)
    return -(w * F.logsigmoid(sigma * d)).sum((1, 2)) / LN2


def mix_feed_losses(L, m, y, lam, mu=10.0):
    """E114 MIX: softmax L2 на ленту + λ·NDCG-Loss2++ на ленту."""
    pos, neg = m & (y > 0), m & (y == 0)
    neg_ls = torch.logsumexp(L.masked_fill(~neg, -float("inf")), dim=1, keepdim=True)
    sm = (F.softplus(neg_ls - L.masked_fill(~pos, 0.0)) * pos).sum(1) / pos.sum(1)
    return sm + lam * lambda_feed_losses(L, m, y, mu=mu)


def predict(model, D, ids, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            b = D.batch(ids[i:i + bs])
            s = model(b)
            mask = b["cm"] if model.level == 0 else b["in_m"]
            s = s.masked_fill(~mask | ~torch.isfinite(s), float("nan"))
            out.append(s[b["in_m"]].float().cpu().numpy())
    model.train()
    return np.concatenate(out)


def flat_arrays(D, ids_np):
    st = D.coff_np
    idx = np.concatenate([np.arange(st[i], st[i + 1]) for i in ids_np])
    return np.repeat(ids_np, D.mlen_np[ids_np]), D.target_np[idx].astype(np.float64), D.item_np[idx]


def batches(ids, mlen, bs, seed):
    """Перемешивание с группировкой по длине ленты: внутри 50 батчей ленты сортируются по M, чтобы не платить за паддинг."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    out = []
    chunk = bs * 50
    for i in range(0, len(perm), chunk):
        part = perm[i:i + chunk]
        part = part[np.argsort(mlen[part], kind="stable")]
        out += [part[j:j + bs] for j in range(0, len(part) - bs + 1, bs)]
    rng.shuffle(out)
    return out


def train(args):
    from lab import ndcg_per_feed

    torch.set_num_threads(5)
    torch.manual_seed(args.seed)
    dev = args.dev
    tag = args.tag or ("+".join(sorted(args.lesion)) if args.lesion else "ctrl") + (f"_h{args.heads}" if args.heads != HEADS else "")
    name = f"{tag}_s{args.seed}" + ("_smoke" if args.limit else "")
    out = ROOT / args.root / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    extra = args.level >= 1
    tr, va = Split("train", dev, extra, cache=args.train_cache, emb_cpu=args.emb_cpu), Split("val", dev, extra)
    print("загружено", round(time.time() - t0), "сек, GPU", round((torch.cuda.memory_allocated() if dev == "cuda" else 0) / 2**30, 2), "ГБ", flush=True)

    if args.level == 0:
        usable = (tr.nhist > 0) & (tr.npos > 0) & (tr.nneg > 0)
    else:
        usable = (tr.npos_all > 0) & (tr.nneg_all > 0)
    tr_ids = np.flatnonzero((tr.h250 % args.train_mod == 0) & usable & ~(args.no_holdout_train & (tr.h250 == 1)))
    in_ids = np.flatnonzero(tr.h250 == 0)
    out_ids = np.flatnonzero(tr.h250 == 1)
    va_ids = np.arange(len(va.feed))
    if args.limit:
        tr_ids = np.random.default_rng(0).permutation(tr_ids)[: args.limit]
    print("лент обучения", len(tr_ids), "контроль в обучении/отложено", len(in_ids), len(out_ids), flush=True)
    vf, vt, vi = flat_arrays(va, va_ids)
    infl, outfl = flat_arrays(tr, in_ids), flat_arrays(tr, out_ids)
    nd = lambda fl, s: float(ndcg_per_feed(fl[0], s.astype(np.float64), fl[1]).mean())  # noqa: E731

    model = Net(args.level, meta=args.meta, lesions=args.lesion, heads=args.heads, t_init=tuple(args.t_init), pair=args.pair, pair_only=args.pair_only, comp=args.comp, shape=args.shape, conv_k=args.conv_k, conv_lesion=args.conv_lesion).to(dev)
    model.loss_kind, model.loss_lam, model.loss_mu = args.loss, args.lam, args.mu
    print("лосс", args.loss, "λ", args.lam, "μ", args.mu, flush=True)
    va_t = torch.from_numpy(va_ids).to(dev)
    init = nd((vf, vt), predict(model, va, va_t))
    print("val до обучения", round(init, 5), "параметров", sum(p.numel() for p in model.parameters()), flush=True)

    scal = [model.log_T, model.raw_d, model.log_a, model.u_w]
    rest = [p for n, p in model.named_parameters() if n != "W" and not any(p is q for q in scal)]
    groups = [{"params": scal, "lr": args.lr_scalar}, {"params": [model.W], "lr": args.lr_w}]
    if rest:
        groups.append({"params": rest, "lr": args.lr_net})
    opt = torch.optim.Adam(groups)
    steps = args.epochs * (len(tr_ids) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * min(t, steps) / max(steps, 1))))
    epochs_log = []
    n_step = 0
    for ep in range(args.epochs):
        bl = batches(tr_ids, tr.mlen_np, args.bs, args.seed + ep)
        run, n, te = 0.0, 0, time.time()
        for ids in bl:
            # длинные ленты не влезают одним куском: тот же батч по частям с накоплением градиента, веса лент те же
            opt.zero_grad(set_to_none=True)
            nsub = int(np.ceil(len(ids) * tr.mlen_np[ids].max() / args.budget)) if args.level >= 2 else 1
            loss = 0.0
            for part in np.array_split(ids, nsub):
                li = model.loss(tr.batch(torch.from_numpy(part).to(dev))) * (len(part) / len(ids))
                li.backward()
                loss += li.item()
            if args.level >= 1:
                nn.utils.clip_grad_norm_(rest, 5.0)
            opt.step()
            sched.step()
            run, n, n_step = run + loss, n + 1, n_step + 1
            if not np.isfinite(run):
                raise RuntimeError(f"лосс не конечен, шаг {n_step}")
            if n % 300 == 0:
                print(f"ep{ep} шаг {n}/{len(bl)} лосс {run / n:.4f} a {model.log_a.exp().item():.2f} {(time.time() - te) / n * 1000:.0f} мс/шаг, GPU пик {(torch.cuda.max_memory_allocated() if dev == 'cuda' else 0) / 2**30:.1f} ГБ", flush=True)
        row = {"epoch": ep, "train_loss": run / max(n, 1), "val_ndcg": nd((vf, vt), predict(model, va, va_t)), "sec": round(time.time() - te)}
        epochs_log.append(row)
        print(row, flush=True)
        if args.max_min and (time.time() - t0) / 60 > args.max_min:
            print("лимит времени, остановка на эпохе", ep, flush=True)
            break

    s_val = predict(model, va, va_t)
    s_in = predict(model, tr, torch.from_numpy(in_ids).to(dev))
    s_out = predict(model, tr, torch.from_numpy(out_ids).to(dev))
    pl.DataFrame({"feed_id": va.feed[vf].astype(np.int32), "item_id": vi.astype(np.int32), "score": s_val}).write_parquet(out / "val_pred.parquet")
    params = {
        "level": args.level, "loss": args.loss, "lam": args.lam, "mu": args.mu, "lesion": sorted(args.lesion), "heads": args.heads, "t_init": args.t_init, "pair": args.pair, "pair_only": args.pair_only, "comp": args.comp, "shape": args.shape, "conv_k": args.conv_k, "conv_lesion": sorted(args.conv_lesion), "train_mod": args.train_mod, "seed": args.seed, "epochs": args.epochs, "bs": args.bs, "lr_w": args.lr_w, "lr_scalar": args.lr_scalar, "lr_net": args.lr_net,
        "train_feeds": len(tr_ids), "steps": steps, "init_val": init, "epochs_log": epochs_log,
        "T": model.log_T.exp().item(), "d": torch.sigmoid(model.raw_d).item(), "a": model.log_a.exp().item(), "u_w": model.u_w.item(),
        "ndcg_val": nd((vf, vt), s_val), "ndcg_train_in": nd(infl, s_in), "ndcg_train_out": nd(outfl, s_out),
        "sec": round(time.time() - t0), "gpu_peak_gb": round((torch.cuda.max_memory_allocated() if dev == "cuda" else 0) / 2**30, 1),
    }
    if args.level >= 2:
        params["head_T"] = model.head_T.exp().tolist()
        params["head_d"] = torch.sigmoid(model.head_d).tolist()
    torch.save({"level": args.level, "lesion": sorted(args.lesion), "heads": args.heads, "t_init": list(args.t_init), "pair": args.pair, "pair_only": args.pair_only, "comp": args.comp, "shape": args.shape, "conv_k": args.conv_k, "conv_lesion": sorted(args.conv_lesion), "meta": args.meta, "loss": args.loss, "lam": args.lam, "mu": args.mu, "state": model.state_dict()}, out / "model.pt")
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in params.items() if k != "epochs_log"}, ensure_ascii=False), flush=True)


def load_model(run, dev):
    """Сеть из <run>/model.pt: архитектура — из ключей чекпойнта, веса — state. Общая для predict-test и predict-val."""
    ck = torch.load(Path(run) / "model.pt", map_location=dev, weights_only=True)
    model = Net(ck["level"], meta=ck.get("meta", True), lesions=ck["lesion"], heads=ck["heads"], t_init=tuple(ck["t_init"]), pair=ck["pair"], pair_only=ck["pair_only"], comp=ck["comp"], shape=ck["shape"], conv_k=ck.get("conv_k", 5), conv_lesion=ck.get("conv_lesion", ())).to(dev)
    model.load_state_dict(ck["state"])
    return model, ck


def predict_test(args):
    dev = "cuda"
    model, ck = load_model(args.run, dev)
    te = Split("test", dev, ck["level"] >= 1)
    ids = np.arange(len(te.feed))
    s = predict(model, te, torch.from_numpy(ids).to(dev))
    f, _, it = flat_arrays(te, ids)
    pl.DataFrame({"feed_id": te.feed[f].astype(np.int32), "item_id": it.astype(np.int32), "score": s.astype(np.float32)}).write_parquet(Path(args.run) / "test_pred.parquet")
    print("test строк", len(s), "NaN", int(np.isnan(s).sum()))


def predict_val(args):
    """Вывод без обучения: <run>/val_pred.parquet из готового <run>/model.pt — тот же код, что в конце train (predict по всему val
    батчами по 128 в порядке лент кэша), те же строки, порядок, столбцы и типы. Обучение не запускается.
    params.json пишется, только если его нет (метрики обучения и NDCG на train без обучения не восстановить: в нём ключи чекпойнта и ndcg_val)."""
    from lab import ndcg_per_feed

    torch.set_num_threads(5)
    dev = args.dev
    run = Path(args.run)
    model, ck = load_model(run, dev)
    va = Split("val", dev, ck["level"] >= 1)
    va_ids = np.arange(len(va.feed))
    vf, vt, vi = flat_arrays(va, va_ids)
    s_val = predict(model, va, torch.from_numpy(va_ids).to(dev))
    pl.DataFrame({"feed_id": va.feed[vf].astype(np.int32), "item_id": vi.astype(np.int32), "score": s_val}).write_parquet(run / "val_pred.parquet")
    nd = float(ndcg_per_feed(vf, s_val.astype(np.float64), vt).mean())
    print("val из чекпойнта", run / "model.pt", "строк", len(s_val), "NaN", int(np.isnan(s_val).sum()), "NDCG", round(nd, 5), flush=True)
    if not (run / "params.json").exists():
        params = {k: v for k, v in ck.items() if k != "state"} | {"из_чекпойнта": True, "ndcg_val": nd}
        (run / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--level", type=int, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--bs", type=int, default=512)
    t.add_argument("--lr-w", type=float, default=3e-4)
    t.add_argument("--lr-scalar", type=float, default=1e-2)
    t.add_argument("--lr-net", type=float, default=1e-3)
    t.add_argument("--limit", type=int, default=0)
    t.add_argument("--no-meta", dest="meta", action="store_false", help="лесион: без категории, типа и источника событий")
    t.add_argument("--lesion", type=lambda x: [y for y in x.split(",") if y], default=[], help="лесионы через запятую")
    t.add_argument("--heads", type=int, default=HEADS)
    t.add_argument("--t-init", type=float, nargs="+", default=list(T_INIT))
    t.add_argument("--root", default="runs/042_lesions")
    t.add_argument("--tag", default="")
    t.add_argument("--train-cache", default="")
    t.add_argument("--train-mod", type=int, default=5)
    t.add_argument("--emb-cpu", action="store_true")
    t.add_argument("--pair", type=int, default=0)
    t.add_argument("--pair-only", action="store_true")
    t.add_argument("--no-holdout-train", action="store_true", help="не брать в обучение отложенные ленты h250 == 1")
    t.add_argument("--comp", action="store_true")
    t.add_argument("--shape", default="", choices=SHAPES)
    t.add_argument("--conv-k", type=int, default=5)
    t.add_argument("--conv-lesion", type=lambda x: [y for y in x.split(",") if y], default=[])
    t.add_argument("--budget", type=int, default=40000, help="предел B*M в одном куске батча, из-за памяти GPU")
    t.add_argument("--max-min", type=float, default=20.0, help="лимит минут на прогон: после него обучение заканчивается на конце эпохи")
    t.add_argument("--dev", default="cuda", help="cpu — только для проверки на крошечной выборке")
    t.add_argument("--loss", default="sm", choices=["sm", "mix"])
    t.add_argument("--lam", type=float, default=0.065)
    t.add_argument("--mu", type=float, default=10.0)
    q = sp.add_parser("predict-test")
    q.add_argument("--run", required=True)
    v = sp.add_parser("predict-val", help="val_pred.parquet из готового <run>/model.pt, без обучения")
    v.add_argument("--run", required=True)
    v.add_argument("--dev", default="cuda", help="cpu — только для проверки")
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "predict-val":
        predict_val(args)
    else:
        predict_test(args)


if __name__ == "__main__":
    main()
