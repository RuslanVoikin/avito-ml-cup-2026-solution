"""Ранкер-трансформер trank: кандидаты читают историю пользователя вниманием и видят друг друга внутри ленты.

Вход — тензоры ленты из nextrec_bench/data.gather (B лент, до M кандидатов, до H событий истории, 0 — самое свежее)
и плотные признаки кандидата X [B, M, x_dim], уже нормированные и обрезанные.

Схема (ширина d):
  1. токен пользователя и токены событий истории -> один блок самовнимания по [пользователь, история];
  2. токен кандидата = контентный эмбеддинг, его произведение с user_embedding, категория, MLP от X;
  3. выборка: 16 ближайших по косинусу событий истории, мягкий выбор среди них и «пустого» слота, прибавка к токену;
  4. два раза подряд: перекрёстное внимание кандидатов к [пользователь, история] (косинус прибавлен к логитам внимания),
     затем самовнимание по кандидатам ленты (без позиций: порядок кандидатов скор не меняет);
  5. скор = MLP от токена + линейная часть от X; вспомогательная голова той же формы нужна только в обучении.
Каждый выход внимания умножается на вентиль sigmoid(Linear(запрос)). Головы и softmax выборки считаются в fp32.

Идеи архитектуры взяты из открытого разбора hivaze/avito-personal-ranking-2026, код написан заново.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NCAT, NEV, NSRC, DIM = 64, 32, 32, 128   # размеры словарей кэша (pipeline/E048_nn.py)
REC_BUCKETS = 9                          # корзины давности floor(log2(1 + номер события)) для 256 событий: 0..8
NEG = -1e4                               # «минус бесконечность», безопасная для bf16
ACT = "gelu"                             # активация FFN, MLP признаков и голов: "gelu" / "silu" / "relu"; train.py задаёт до сборки модели
NORM = "ln"                              # нормализация токенов и блоков: "ln" — LayerNorm, "rms" — RMSNorm (без центрирования и сдвига)


def _act():
    return {"gelu": nn.GELU, "silu": nn.SiLU, "relu": nn.ReLU}[ACT]()


def _norm(d):
    return {"ln": nn.LayerNorm, "rms": nn.RMSNorm}[NORM](d)


class Attention(nn.Module):
    """Многоголовое внимание с раздельными матрицами Q, K, V, добавкой к логитам и вентилем на выходе."""

    def __init__(self, d, heads, dropout, gate=True):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.gate = nn.Linear(d, d) if gate else None
        self.drop = dropout

    def forward(self, x, ctx, key_mask, bias=None):
        """x [B, Lq, d] — запросы, ctx [B, Lk, d] — ключи и значения, key_mask [B, Lk] (True — настоящий токен),
        bias [B, heads, Lq, Lk] или None — добавка к логитам."""
        B, Lq, _ = x.shape
        Lk = ctx.shape[1]
        sp = lambda t, L: t.view(B, L, self.h, self.dk).transpose(1, 2)  # noqa: E731
        qh = sp(self.q(x), Lq)
        mask = torch.zeros(B, 1, 1, Lk, device=x.device, dtype=qh.dtype).masked_fill(~key_mask[:, None, None, :], NEG)
        if bias is not None:
            mask = mask + bias.to(qh.dtype)
        a = F.scaled_dot_product_attention(qh, sp(self.k(ctx), Lk), sp(self.v(ctx), Lk), attn_mask=mask,
                                           dropout_p=self.drop if self.training else 0.0)
        out = self.o(a.transpose(1, 2).reshape(B, Lq, -1))
        return out * torch.sigmoid(self.gate(x)) if self.gate is not None else out


class FFN(nn.Module):
    def __init__(self, d, dropout, mult=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, mult * d), _act(), nn.Dropout(dropout), nn.Linear(mult * d, d))

    def forward(self, x):
        return self.net(x)


class AttnBlock(nn.Module):
    """pre-LN: x + внимание(LN(x), контекст), затем x + FFN(LN(x))."""

    def __init__(self, d, heads, dropout, gate=True, ff=2):
        super().__init__()
        self.n1, self.n2 = _norm(d), _norm(d)
        self.attn, self.ffn, self.drop = Attention(d, heads, dropout, gate), FFN(d, dropout, ff), nn.Dropout(dropout)

    def forward(self, x, ctx, key_mask, bias=None):
        q = self.n1(x)
        x = x + self.drop(self.attn(q, q if ctx is None else ctx, key_mask, bias))
        return x + self.drop(self.ffn(self.n2(x)))


class Retrieval(nn.Module):
    """Выборка top-k ближайших по косинусу событий истории и мягкий выбор среди них (и «пустого» слота)."""

    def __init__(self, d, k=16, dk=64, sig=False):
        super().__init__()
        self.k, self.sig = k, sig     # sig: веса событий sigmoid(логит − порог) без нормировки — сумма помнит, сколько событий близко
        self.key = nn.Linear(DIM, dk)
        self.a = nn.Parameter(torch.tensor(4.0))
        self.beta = nn.Embedding(NEV, 1)
        self.sink = nn.Parameter(torch.zeros(1))
        self.e_ev, self.e_src, self.e_rec = nn.Embedding(NEV, d), nn.Embedding(NSRC, d), nn.Embedding(REC_BUCKETS, d)
        self.diff = nn.Sequential(nn.Linear(dk, 128), _act(), nn.Linear(128, d))
        self.norm = _norm(d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.beta.weight)

    def forward(self, C, H, cos, hmask, hev, hsrc):
        """C [B, M, 128], H [B, Hn, 128], cos [B, M, Hn], hmask [B, Hn] — событие есть и с эмбеддингом."""
        B, M, Hn = cos.shape
        k = min(self.k, Hn)
        top, idx = cos.float().masked_fill(~hmask[:, None, :], -2.0).topk(k, dim=-1)        # [B, M, k]
        ok = top > -1.5
        g = lambda t: torch.gather(t[:, None, :].expand(B, M, Hn), 2, idx)                    # noqa: E731  [B, Hn] -> [B, M, k]
        kc, kh = self.key(C), self.key(H)                                                     # [B, M, dk], [B, Hn, dk]
        kj = torch.gather(kh[:, None].expand(B, M, Hn, -1), 2, idx[..., None].expand(-1, -1, -1, kh.shape[-1]))
        dlt = kc[:, :, None, :] - kj                                                          # [B, M, k, dk]
        ev = g(hev)
        with torch.autocast("cuda", enabled=False):
            logit = -(dlt.float() ** 2).sum(-1) + self.a * top + self.beta(ev).squeeze(-1).float()
            logit = torch.cat([logit.masked_fill(~ok, -1e9), self.sink.expand(B, M, 1)], -1)
            if self.sig:
                w = torch.sigmoid(logit[..., :k] - self.sink) * ok
            else:
                w = logit.softmax(-1)[..., :k]                                                # вес «пустого» слота отброшен
        pos = torch.arange(Hn, device=cos.device)[None].expand(B, Hn)
        rec = torch.log2(1.0 + g(pos).float()).floor().long().clamp_max(REC_BUCKETS - 1)
        val = self.norm(self.e_ev(ev) + self.e_src(g(hsrc)) + self.e_rec(rec) + self.diff(dlt))
        return self.out((w[..., None].to(val.dtype) * val).sum(2))


class Holders(nn.Module):
    """№ 378, графовый блок: кандидат читает своих «держателей» — других пользователей train, у которых это объявление лежит
    в истории (выборка соседей по двудольному графу «пользователь — объявление», trank/build_gn.py, граф «с отставанием»).
    Токен держателя: его user_embedding, тип и источник события, корзина номера события в его истории, давность его ленты
    в днях и три скаляра — косинус его user_embedding с моим, с эмбеддингом кандидата и их произведение. Мягкий выбор среди
    K держателей и «пустого» слота (запрос — токен кандидата, оба косинуса прибавлены к логитам со своим весом), сумма
    значений и число рёбер объявления идут в токен кандидата через слои с нулевым стартом."""

    def __init__(self, d, dk=64, adj=0, lean=False):
        super().__init__()
        self.dk, self.lean = dk, lean      # lean: без давности ленты держателя и числа рёбер — входов, зависящих от глубины графа
        self.u = nn.Linear(DIM, d)
        self.e_ev, self.e_src, self.e_rec, self.e_gap = nn.Embedding(NEV, d), nn.Embedding(NSRC, d), nn.Embedding(REC_BUCKETS, d), nn.Embedding(32, d)
        self.sc = nn.Linear(3, d)
        # второй шаг по графу: соседние события истории держателя (объявления рядом с X) — их эмбеддинги и близость к моей истории
        self.adj = nn.Linear(DIM, d) if adj else None
        self.adj_sc = nn.Linear(3, d) if adj else None
        self.norm = _norm(d)
        self.q, self.k = nn.Linear(d, dk, bias=False), nn.Linear(d, dk, bias=False)
        self.a = nn.Parameter(torch.zeros(3))
        self.sink = nn.Parameter(torch.zeros(1))
        self.val = nn.Sequential(nn.Linear(d, d), _act())
        self.out, self.cnt = nn.Linear(d, d), nn.Linear(2, d)
        for m in (self.out, self.cnt):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, c, C, H, hval, u, b, p="g"):
        """p — приставка ключей батча («g» — граф train с отставанием, «q» — пул лент того же периода). c [B, M, d] — токен кандидата, C [B, M, 128], H [B, Hn, 128], u [B, 128]; b: gU [B, M, K, 128] (нули — держателя нет),
        gok [B, M, K], gmeta [B, M, K, 4] (номер события, тип, источник, давность), gcnt [B, M]; с adj — gA [B, M, K, A, 128]."""
        U, ok, m = b[p + "U"], b[p + "ok"], b[p + "meta"]
        cuu = (U * u[:, None, None, :]).sum(-1)
        cuc = (U * C[:, :, None, :]).sum(-1)
        rec = torch.log2(1.0 + m[..., 0].float()).floor().long().clamp_max(REC_BUCKETS - 1)
        t = (self.u(U) + self.e_ev(m[..., 1].clamp(0, NEV - 1)) + self.e_src(m[..., 2].clamp(0, NSRC - 1)) + self.e_rec(rec)
             + (0 if self.lean else self.e_gap(m[..., 3].clamp(0, 31))) + self.sc(torch.stack([cuu, cuc, cuu * cuc], -1).to(U.dtype)))
        cah = torch.zeros_like(cuu)
        if self.adj is not None and p == "g" and "gA" in b:
            A = b["gA"]                                                               # [B, M, K, A, 128], нули — события нет
            has = (A.abs().sum(-1) > 0)
            na = has.sum(-1).clamp_min(1)
            # близость соседних объявлений держателя к моей истории: по каждому — максимум косинуса по моим событиям
            sim = torch.einsum("bmkad,bhd->bmkah", A, H).masked_fill(~hval[:, None, None, None, :], -1.0).max(-1).values.clamp_min(-1) * has
            cah = sim.max(-1).values
            cac = (A * C[:, :, None, None, :]).sum(-1)                                 # и к самому кандидату
            t = t + self.adj(A.sum(3) / na[..., None]) + self.adj_sc(torch.stack([cah, sim.sum(-1) / na, cac.sum(-1) / na], -1).to(U.dtype))
        t = self.norm(t)
        qk = (self.q(c)[:, :, None, :] * self.k(t)).sum(-1) / math.sqrt(self.dk)
        with torch.autocast("cuda", enabled=False):
            logit = qk.float() + self.a[0] * cuu.float() + self.a[1] * cuc.float() + self.a[2] * cah.float()
            logit = torch.cat([logit.masked_fill(~ok, -1e9), self.sink.expand(*ok.shape[:2], 1)], -1)
            w = logit.softmax(-1)[..., :-1]                                           # вес «пустого» слота отброшен
        pooled = (w[..., None].to(t.dtype) * self.val(t)).sum(2)
        has = ok.any(-1).float()
        cf = torch.stack([has, has if self.lean else torch.log1p(b[p + "cnt"].float()) / 5.0], -1)
        return self.out(pooled) + self.cnt(cf.to(pooled.dtype))


class NumEmb(nn.Module):
    """Периодические эмбеддинги чисел (PLR, Gorishniy et al. 2022): x -> [sin, cos](2π·c·x) -> свой линейный слой на признак + ReLU."""

    def __init__(self, n, k=8, e=4, sigma=0.3):
        super().__init__()
        self.freq = nn.Parameter(torch.randn(n, k) * sigma)
        self.w = nn.Parameter(torch.randn(n, 2 * k, e) / math.sqrt(2 * k))
        self.b = nn.Parameter(torch.zeros(n, e))
        self.out = n * e

    def forward(self, x):
        z = 2 * math.pi * self.freq.to(x.dtype) * x[..., None]
        z = torch.cat([z.sin(), z.cos()], -1)
        return F.relu(torch.einsum("bmfk,fke->bmfe", z, self.w.to(x.dtype)) + self.b.to(x.dtype)).flatten(-2)


class TRank(nn.Module):
    def __init__(self, x_dim, d=128, heads=4, layers=2, dropout=0.1, retrieval=True, cand_attn=True, cos_bias=True, gates=True,
                 aux_head=True, domain=False, topk=16, hist_max=256, dom_lin=False, cc_bias=False, hist_layers=1, num_emb=0,
                 x_layers=2, id_buckets=0, id_dim=32, retr_sig=False, iv_dim=0, memb=False, past=False, hold=False, nxt=False,
                 id_cand=True, id_cdet=False, id_drop=0.0, id_xfit=False, gn=False, gn_adj=0, gn_lean=False, gn_pool=False, ff_mult=2):
        super().__init__()
        self.d, self.heads, self.x_dim = d, heads, x_dim
        self.use_cand_attn, self.use_cos_bias = cand_attn, cos_bias
        # история
        self.user = nn.Linear(DIM, d)
        self.h_item = nn.Linear(DIM, d)
        self.h_ev, self.h_src, self.h_cat = nn.Embedding(NEV, d), nn.Embedding(NSRC, d), nn.Embedding(NCAT, d)
        self.h_rec = nn.Embedding(hist_max, d)
        self.h_miss = nn.Parameter(torch.zeros(d))
        self.h_norm = _norm(d)
        self.hist_block = AttnBlock(d, heads, dropout, gates, ff_mult)
        self.hist_more = nn.ModuleList(AttnBlock(d, heads, dropout, gates, ff_mult) for _ in range(hist_layers - 1))
        self.ctx_norm = _norm(d)
        # кандидат
        self.c_item = nn.Linear(2 * DIM, d)
        self.c_cat = nn.Embedding(NCAT, d)
        self.num_emb = NumEmb(x_dim, e=num_emb) if num_emb else None
        xin = x_dim + (self.num_emb.out if num_emb else 0)
        mid = [m for _ in range(x_layers - 2) for m in (nn.Linear(2 * d, 2 * d), _act())]
        self.c_x = nn.Sequential(nn.Linear(xin, 2 * d), _act(), *mid, nn.Linear(2 * d, d))
        # обучаемые эмбеддинги ID объявления (№ 1050; кандидат и события истории — одна таблица, старт с нуля); 0 — «неизвестное».
        # id_cdet: вектор кандидата читается без градиента в таблицу — её учат только события истории
        self.id_emb = nn.Embedding(id_buckets + 1, id_dim, padding_idx=0) if id_buckets else None
        self.id_emb2 = nn.Embedding(id_buckets + 1, id_dim, padding_idx=0) if (id_buckets and id_xfit) else None
        self.id_cand, self.id_cdet, self.id_drop = id_cand, id_cdet, id_drop
        if id_buckets:
            nn.init.zeros_(self.id_emb.weight)
            if id_xfit:
                nn.init.zeros_(self.id_emb2.weight)
            self.id_h = nn.Linear(id_dim, d, bias=False)
            if id_cand:
                self.id_c = nn.Linear(id_dim, d, bias=False)
        self.c_miss = nn.Parameter(torch.zeros(d))
        self.c_norm = _norm(d)
        self.domain = nn.Embedding(2, d) if domain else None   # 0 — лента в порядке прода, 1 — случайный порядок
        if domain:
            nn.init.zeros_(self.domain.weight)
        self.retr = Retrieval(d, topk, sig=retr_sig) if retrieval else None
        self.gn = Holders(d, adj=gn_adj, lean=gn_lean) if gn else None      # № 378: держатели кандидата (графовый блок)
        self.gq = Holders(d) if gn_pool else None                           # то же по пулу лент того же периода (val ∪ test)
        # поведенческие векторы (item2vec с отставанием): в токены кандидата и событий, их косинус — добавка к логитам внимания
        self.iv = iv_dim > 0
        if self.iv:
            self.iv_c, self.iv_h = nn.Linear(iv_dim, d, bias=False), nn.Linear(iv_dim, d, bias=False)
            self.iv_f = nn.Linear(4, d)
            self.iv_s = nn.Parameter(torch.zeros(layers, heads))
            nn.init.zeros_(self.iv_f.weight)
            nn.init.zeros_(self.iv_f.bias)
        # прошлая лента того же пользователя (trank/build_past.py): её показы — вторая последовательность контекста. Токен показа:
        # эмбеддинг, категория, «кликнут / нет», корзина позиции, пауза между лентами; косинус кандидата с показом идёт в логиты
        # внимания со своим весом у кликнутых и некликнутых (с нуля); сводка близости к прошлым показам — в токен кандидата (с нуля)
        self.past = past
        if past:
            self.p_item, self.p_cat, self.p_clk = nn.Linear(DIM, d), nn.Embedding(NCAT, d), nn.Embedding(2, d)
            self.p_pos, self.p_gap = nn.Embedding(REC_BUCKETS, d), nn.Linear(1, d)
            self.p_miss = nn.Parameter(torch.zeros(d))
            self.p_norm = _norm(d)
            self.p_s = nn.Parameter(torch.zeros(layers, heads, 2))
            self.p_feat = nn.Linear(8, d)
            nn.init.zeros_(self.p_feat.weight)
            nn.init.zeros_(self.p_feat.bias)
        self.cross = nn.ModuleList(AttnBlock(d, heads, dropout, gates, ff_mult) for _ in range(layers))
        self.selfa = nn.ModuleList(AttnBlock(d, heads, dropout, gates, ff_mult) for _ in range(layers)) if cand_attn else None
        self.s_head = nn.Parameter(torch.linspace(0, 8, heads).repeat(layers, 1)) if cos_bias else None
        self.cc_head = nn.Parameter(torch.zeros(layers, heads)) if (cc_bias and cand_attn) else None   # косинус между кандидатами в их самовнимании
        # головы (fp32)
        mk = lambda: nn.Sequential(_norm(d), nn.Linear(d, d), _act(), nn.Linear(d, 1))  # noqa: E731
        self.head, self.lin = mk(), nn.Linear(x_dim, 1)
        self.aux = mk() if aux_head else None
        # голова «строка из ленты прода или из случайной» на токене кандидата до внимания; её логиты после forward — в memb_out
        self.memb = mk() if memb else None
        self.memb_out = None
        # голова «объявление держит в истории другой пользователь val ∪ test» на контентной части токена кандидата (эмбеддинг,
        # его произведение с user_embedding, категория — без плотных признаков, где этот счётчик уже есть); логиты — в hold_out
        self.hold = mk() if hold else None
        self.hold_out = None
        # вторая вспомогательная голова на итоговом токене: два скора ленты — «с кандидатом позже было любое событие» и «было
        # событие глубже просмотра» (trank/build_next.py); логиты [B, M, 2] — в next_out
        self.nxt = nn.Sequential(_norm(d), nn.Linear(d, d), _act(), nn.Linear(d, 2)) if nxt else None
        self.next_out = None
        nn.init.zeros_(self.lin.weight)
        # линейная поправка скора только для случайных лент (domain = 1): веса плотных признаков в случайном порядке — свои
        self.lin_r = nn.Linear(x_dim, 1, bias=False) if dom_lin else None
        if dom_lin:
            nn.init.zeros_(self.lin_r.weight)

    def id_vec(self, ids, fold):
        """Вектор ID [B, L, id_dim]. Крест-накрест (id_xfit): лента части f читает значение таблицы чужой части, градиент идёт в
        таблицу своей части (значение — чужое, производная — своя); без части ленты (оценка) — среднее двух таблиц."""
        if self.id_emb2 is None:
            return self.id_emb(ids)
        e0, e1 = self.id_emb(ids), self.id_emb2(ids)
        if fold is None or not self.training:
            return 0.5 * (e0 + e1)
        f = fold.bool()[:, None, None]
        own, other = torch.where(f, e1, e0), torch.where(f, e0, e1)
        return other.detach() + own - own.detach()

    def forward(self, b, X, domain=None, want_aux=False):
        """b — батч gather; X [B, M, x_dim]; domain [B] (0/1) или None. Возвращает скор [B, M] (fp32) и скор всп. головы или None."""
        C, H, u = b["C"], b["H"], b["u"]
        in_m, in_h = b["in_m"], b["in_h"]
        B, M, Hn = C.shape[0], C.shape[1], H.shape[1]
        hval = in_h & b["hm"]
        cosH = torch.einsum("bmd,bhd->bmh", C, H)                                   # 0, где эмбеддинга нет
        cosU = (C * u[:, None, :]).sum(-1, keepdim=True)
        # контекст: [пользователь, история]
        pos = torch.arange(Hn, device=C.device).clamp_max(self.h_rec.num_embeddings - 1)
        ht = self.h_item(H) + self.h_ev(b["hev"]) + self.h_src(b["hsrc"]) + self.h_cat(b["hcat"]) + self.h_rec(pos)[None]
        if self.id_emb is not None:
            hid, cid = b["hid_h"], b["cid_h"]
            if self.training and self.id_drop > 0:
                hid = hid * (torch.rand(hid.shape, device=hid.device) >= self.id_drop)
                cid = cid * (torch.rand(cid.shape, device=cid.device) >= self.id_drop)
            ht = ht + self.id_h(self.id_vec(hid, b.get("idf")))
        if self.iv:
            ht = ht + self.iv_h(b["ivh"])
        ht = self.h_norm(ht + (~b["hm"])[..., None] * self.h_miss)
        ctx = torch.cat([self.user(u)[:, None, :], ht], 1)
        kmask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=C.device), in_h], 1)
        ctx = self.hist_block(ctx, None, kmask)
        for blk in self.hist_more:
            ctx = blk(ctx, None, kmask)
        ctx = self.ctx_norm(ctx)
        # кандидаты
        xin = X if self.num_emb is None else torch.cat([X, self.num_emb(X)], -1)
        c = self.c_item(torch.cat([C, C * u[:, None, :]], -1)) + self.c_cat(b["cat"])
        if self.hold is not None and want_aux:
            with torch.autocast("cuda", enabled=False):
                self.hold_out = self.hold(c.float()).squeeze(-1)
        c = c + self.c_x(xin)
        if self.id_emb is not None and self.id_cand:
            vid = self.id_vec(cid, b.get("idf"))
            c = c + self.id_c(vid.detach() if self.id_cdet else vid)
        cosV = None
        if self.iv:
            vc, vh = b["ivc"], b["ivh"] * in_h[..., None]
            cv = torch.einsum("bmd,bhd->bmh", vc, vh)                                 # косинус; 0, где вектора нет
            hv = (vh.abs().sum(-1) > 0)[:, None, :]
            hasc = (vc.abs().sum(-1, keepdim=True) > 0).float()
            mx = cv.masked_fill(~hv, -1.0).max(-1, keepdim=True).values.clamp_min(-1) * hasc
            t5 = cv.masked_fill(~hv, 0.0).topk(min(5, Hn), -1).values.mean(-1, keepdim=True) * hasc
            share = hv.float().mean(-1, keepdim=True).expand(B, M, 1)
            c = c + self.iv_c(vc) + self.iv_f(torch.cat([mx, t5, hasc, share], -1).to(c.dtype))
            cosV = torch.cat([torch.zeros(B, M, 1, device=C.device, dtype=cv.dtype), cv], -1)[:, None]
        cosP = None
        if self.past and "P" in b:
            P, in_p, clk = b["P"], b["in_p"], b["pclk"]
            gap = torch.log1p(b["pgap"].float())[:, None] / 3.0                           # [B, 1]
            pt = (self.p_item(P) + self.p_cat(b["pcat"]) + self.p_clk(clk) + self.p_gap(gap.to(P.dtype))[:, None, :]
                  + self.p_pos(torch.log2(1.0 + b["ppos"].float()).floor().long().clamp(0, REC_BUCKETS - 1)))
            pt = self.p_norm(pt + (~b["pm"])[..., None] * self.p_miss)
            ctx, kmask = torch.cat([ctx, pt], 1), torch.cat([kmask, in_p], 1)
            cp = torch.einsum("bmd,bkd->bmk", C, P)                                       # 0, где эмбеддинга нет
            ok = (in_p & b["pm"])[:, None, :]
            isc, isn = ok & (clk > 0)[:, None, :], ok & (clk == 0)[:, None, :]
            mx = lambda m: (v := cp.masked_fill(~m, -2.0).max(-1).values).masked_fill(v < -1.5, 0.0)   # noqa: E731
            mean = lambda m: (cp * m).sum(-1) / m.sum(-1).clamp_min(1)                    # noqa: E731
            t5 = cp.masked_fill(~isn, -2.0).topk(min(5, cp.shape[-1]), -1).values
            t5 = (t5 * (t5 > -1.5)).sum(-1) / (t5 > -1.5).sum(-1).clamp_min(1)
            same = (b["cat"][:, :, None] == b["pcat"][:, None, :]) & in_p[:, None, :]
            sc = lambda m: (same & m).float().sum(-1) / m.float().sum(-1).clamp_min(1)    # noqa: E731
            has = in_p.any(1)[:, None].expand(B, M).float()
            pf = torch.stack([mx(isc), mean(isc), mx(isn), t5, sc((clk > 0)[:, None, :] & in_p[:, None, :]),
                              sc((clk == 0)[:, None, :] & in_p[:, None, :]), has, gap.expand(B, M) * has], -1)
            c = c + self.p_feat(pf.to(c.dtype))
            cosP = cp, clk
        c = self.c_norm(c + (~b["cm"])[..., None] * self.c_miss)
        if self.memb is not None and want_aux:
            with torch.autocast("cuda", enabled=False):
                self.memb_out = self.memb(c.float()).squeeze(-1)
        dom = None
        if self.domain is not None and domain is not None:
            dom = self.domain(domain)[:, None, :]
            c = c + dom
        if self.retr is not None:
            c = c + self.retr(C, H, cosH, hval, b["hev"], b["hsrc"])
        c0 = c
        if self.gn is not None and "gU" in b:
            c = c + self.gn(c0, C, H, hval, u, b)
        if self.gq is not None and "qU" in b:
            c = c + self.gq(c0, C, H, hval, u, b, "q")
        cos = torch.cat([cosU, cosH], -1) if self.use_cos_bias else None            # [B, M, 1 + Hn]
        cosC = torch.einsum("bmd,bnd->bmn", C, C)[:, None] if self.cc_head is not None else None
        for i, blk in enumerate(self.cross):
            bias = self.s_head[i].view(1, -1, 1, 1) * cos[:, None] if cos is not None else None
            if cosP is not None:
                bp = self.p_s[i][:, cosP[1]].permute(1, 0, 2)[:, :, None, :] * cosP[0][:, None]          # [B, heads, M, K]
                bias = torch.cat([bias if bias is not None else torch.zeros(B, self.heads, M, 1 + Hn, device=C.device, dtype=bp.dtype), bp], -1)
            if cosV is not None:
                bias = self.iv_s[i].view(1, -1, 1, 1) * cosV + (0 if bias is None else bias)
            c = blk(c, ctx, kmask, bias)
            if self.selfa is not None:
                c = self.selfa[i](c, None, in_m, None if cosC is None else self.cc_head[i].view(1, -1, 1, 1) * cosC)
        if dom is not None:
            c = c + dom
        with torch.autocast("cuda", enabled=False):
            cf, Xf = c.float(), X.float()
            s = self.head(cf).squeeze(-1) + self.lin(Xf).squeeze(-1)
            if self.lin_r is not None and domain is not None:
                s = s + domain[:, None].float() * self.lin_r(Xf).squeeze(-1)
            a = self.aux(cf).squeeze(-1) if (want_aux and self.aux is not None) else None
            if self.nxt is not None and want_aux:
                self.next_out = self.nxt(cf)
        return s, a


def split_params(model):
    """Матрицы линейных слоёв (обе размерности > 1) — для Muon; всё остальное — для AdamW."""
    lin = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear) and min(m.weight.shape) > 1}
    mu = [p for p in model.parameters() if id(p) in lin]
    rest = [p for p in model.parameters() if id(p) not in lin]
    return mu, rest


def lr_at(step, total, base, warmup=500, cool=0.2, floor=0.03):
    """Разогрев warmup шагов, постоянный шаг, на последней доле cool — base·(floor + (1 − floor)·(1 − sqrt(прогресс остывания)))."""
    if step < warmup:
        return base * (step + 1) / warmup
    start = int(total * (1 - cool))
    if step < start:
        return base
    p = (step - start) / max(total - start, 1)
    return base * (floor + (1 - floor) * (1 - math.sqrt(p)))
