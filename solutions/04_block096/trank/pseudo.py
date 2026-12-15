"""Псевдо-ленты из истории пользователя (общий код для trank/pretrain.py и вспомогательного лосса train.py).

Позитив — событие № k истории (k случаен среди k_max самых свежих подходящих событий), контекст — события старше него,
негативы — позитивы других лент батча (neg_src="batch") или некликнутые кандидаты своей ленты (neg_src="feed").
Плотные признаки X — нули, user_embedding — нули (он посчитан по всей истории и выдаёт позитив).
В историях событие (источник 1, тип 1) — просмотр объявления из ленты рекомендаций, то есть прошлый клик в ленте:
87% кликов ленты train находятся в более поздней истории того же пользователя именно такими событиями.
"""
import torch

CFG = dict(neg=63, hard=0.5, k_max=32, min_ctx=4, new_cos=0.98, src_only=-1, type_only=-1, type_skip=(), neg_src="batch")


def make(b, gen, x_dim, neg=63, hard=0.5, k_max=32, min_ctx=4, new_cos=0.98, src_only=-1, type_only=-1, type_skip=(), neg_src="batch"):
    """Батч gather -> псевдо-ленты: позитив — событие k истории, контекст — события старше, негативы — позитивы других лент."""
    H, hm, in_h = b["H"], b["hm"], b["in_h"]
    B, Hn = in_h.shape
    dev = H.device
    hlen = in_h.sum(1)
    ar = torch.arange(Hn, device=dev)[None]
    ok = in_h & hm & (ar < k_max) & (ar + 1 + min_ctx <= hlen[:, None])
    if new_cos > 0:
        K = min(k_max, Hn)
        cs = torch.einsum("bkd,bhd->bkh", H[:, :K], H)                                              # [B, K, Hn]
        older = (ar[:, None, :] > ar[:, :K, None]) & (in_h & hm)[:, None, :]
        ok[:, :K] &= ~((cs > new_cos) & older).any(-1)
    for t in type_skip:
        ok = ok & (b["hev"] != t)
    if src_only >= 0 or type_only >= 0:
        pref = ok & ((b["hsrc"] == src_only) | (src_only < 0)) & ((b["hev"] == type_only) | (type_only < 0))
        ok = pref if neg_src == "feed" else torch.where(pref.any(1, keepdim=True), pref, ok)
    keep = ok.any(1)
    k = torch.multinomial(ok.float() + (~keep)[:, None].float(), 1, generator=gen).squeeze(1)       # [B]
    rows = torch.arange(B, device=dev)
    tgt, tcat = H[rows, k], b["hcat"][rows, k]
    # контекст: события k + 1 ...
    idx = (k[:, None] + 1 + ar).clamp_max(Hn - 1)
    in2 = (k[:, None] + 1 + ar) < hlen[:, None]
    g = lambda t: torch.gather(t, 1, idx)                                                           # noqa: E731
    H2 = torch.gather(H, 1, idx[..., None].expand(-1, -1, H.shape[-1])) * in2[..., None]
    # только ленты с позитивом
    sel = torch.nonzero(keep).squeeze(1)
    n = len(sel)
    tgt, tcat = tgt[sel], tcat[sel]
    ctx = {"H": H2[sel], "u": torch.zeros_like(b["u"][sel]), "in_h": in2[sel], "hm": (g(hm) & in2)[sel], "hev": (g(b["hev"]) * in2)[sel],
           "hsrc": (g(b["hsrc"]) * in2)[sel], "hcat": (g(b["hcat"]) * in2)[sel]}
    iv = "ivc" in b
    if iv:
        tv = b["ivh"][rows, k][sel]
        ctx["ivh"] = (torch.gather(b["ivh"], 1, idx[..., None].expand(-1, -1, b["ivh"].shape[-1])) * in2[..., None])[sel]
    if neg_src == "feed":       # негативы — некликнутые кандидаты своей ленты, не больше neg случайных
        neg_ok = (b["in_m"] & b["cm"] & (b["y"] < 0.5))[sel]
        Cf, catf = b["C"][sel], b["cat"][sel]
        neg_ok &= (Cf * tgt[:, None, :]).sum(-1) < 0.999
        kk = min(neg, neg_ok.shape[1])
        pick = (torch.rand(neg_ok.shape, device=dev, generator=gen) + neg_ok.float()).topk(kk, dim=1).indices
        nm = torch.gather(neg_ok, 1, pick)
        C = torch.cat([tgt[:, None, :], torch.gather(Cf, 1, pick[..., None].expand(-1, -1, Cf.shape[-1])) * nm[..., None]], 1)
        in_m = torch.cat([torch.ones(n, 1, dtype=torch.bool, device=dev), nm], 1)
        y = torch.zeros(n, 1 + kk, device=dev)
        y[:, 0] = 1
        if iv:
            vf = b["ivc"][sel]
            ctx["ivc"] = torch.cat([tv[:, None, :], torch.gather(vf, 1, pick[..., None].expand(-1, -1, vf.shape[-1])) * nm[..., None]], 1)
        return ctx | {"C": C, "in_m": in_m, "cm": in_m.clone(), "cat": torch.cat([tcat[:, None], torch.gather(catf, 1, pick) * nm], 1), "y": y,
                      "X": torch.zeros(n, 1 + kk, x_dim, device=dev)}
    order = torch.argsort(tcat * 1_000_003 + torch.randint(0, 1_000_003, (n,), device=dev, generator=gen))   # по категории, внутри случайно
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n, device=dev)
    nh = int(neg * hard)
    off = torch.cat([torch.arange(1, nh // 2 + 1, device=dev), -torch.arange(1, nh - nh // 2 + 1, device=dev)])
    hard = order[(rank[:, None] + off[None]) % n]                                                   # [n, nh] соседи по категории
    rnd = (torch.arange(n, device=dev)[:, None] + torch.randint(1, n, (n, neg - nh), device=dev, generator=gen)) % n
    cand = torch.cat([torch.arange(n, device=dev)[:, None], hard, rnd], 1)                          # [n, 1 + neg], столбец 0 — позитив
    C = tgt[cand]
    dup = (C * tgt[:, None, :]).sum(-1) > 0.999                                                     # тот же предмет у другого пользователя — не негатив
    dup[:, 0] = False
    in_m = ~dup
    y = torch.zeros(n, 1 + neg, device=dev)
    y[:, 0] = 1
    if iv:
        ctx["ivc"] = tv[cand] * in_m[..., None]
    out = ctx | {"C": C * in_m[..., None], "in_m": in_m, "cm": in_m.clone(), "cat": tcat[cand], "y": y}
    out["X"] = torch.zeros(n, 1 + neg, x_dim, device=dev)
    return out


def comp(b, gen, x_dim, neg=63, hard=0.5, keep_u=True):
    """Псевдо-ленты «состав ленты» (метки кликов не читаются): позитив — случайный кандидат своей ленты (его отобрал прод для этого
    пользователя), контекст — вся история ленты и user_embedding (keep_u; он не выдаёт позитив — посчитан по истории), негативы —
    такие же позитивы других лент батча: доля hard — соседи по категории позитива, остальные — случайные. Негатив, который есть и
    среди кандидатов своей ленты (тот же предмет), из псевдо-ленты убирается. Батч лучше брать из лент одного дня (pretrain PT_DAY)."""
    C, in_c = b["C"], b["in_m"] & b["cm"]
    B = C.shape[0]
    dev = C.device
    keep = in_c.any(1) & b["in_h"].any(1)
    j = torch.multinomial(in_c.float() + (~in_c.any(1))[:, None].float(), 1, generator=gen).squeeze(1)
    rows = torch.arange(B, device=dev)
    sel = torch.nonzero(keep).squeeze(1)
    n = len(sel)
    tgt, tcat = C[rows, j][sel], b["cat"][rows, j][sel]
    ctx = {k: b[k][sel] for k in ("H", "in_h", "hm", "hev", "hsrc", "hcat")}
    ctx["u"] = b["u"][sel] if keep_u else torch.zeros_like(b["u"][sel])
    iv = "ivc" in b
    if iv:
        tv = b["ivc"][rows, j][sel]
        ctx["ivh"] = b["ivh"][sel]
    order = torch.argsort(tcat * 1_000_003 + torch.randint(0, 1_000_003, (n,), device=dev, generator=gen))
    rank = torch.empty_like(order)
    rank[order] = torch.arange(n, device=dev)
    nh = int(neg * hard)
    off = torch.cat([torch.arange(1, nh // 2 + 1, device=dev), -torch.arange(1, nh - nh // 2 + 1, device=dev)])
    hn = order[(rank[:, None] + off[None]) % n]
    rnd = (torch.arange(n, device=dev)[:, None] + torch.randint(1, n, (n, neg - nh), device=dev, generator=gen)) % n
    cand = torch.cat([torch.arange(n, device=dev)[:, None], hn, rnd], 1)                            # [n, 1 + neg], столбец 0 — позитив
    Cn = tgt[cand]
    own = C[sel].to(Cn.dtype) * in_c[sel][..., None]
    dup = torch.einsum("nkd,nmd->nkm", Cn.float(), own.float()).amax(-1) > 0.999                   # предмет есть в своей ленте
    dup[:, 0] = False
    in_m = ~dup
    y = torch.zeros(n, 1 + neg, device=dev)
    y[:, 0] = 1
    out = ctx | {"C": Cn * in_m[..., None], "in_m": in_m, "cm": in_m.clone(), "cat": tcat[cand], "y": y,
                 "X": torch.zeros(n, 1 + neg, x_dim, device=dev)}
    if iv:
        out["ivc"] = tv[cand] * in_m[..., None]
    return out
