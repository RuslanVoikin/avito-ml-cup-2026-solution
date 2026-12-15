"""heur2 — ещё ~200 эвристик кандидата, считаются на лету по самой ленте и истории (без таблиц), dense-признак "heur2".

Вход — батч data.gather: C [B, M, D] / H [B, H, D] — нормированные контентные эмбеддинги кандидатов и событий истории
(0 — нет эмбеддинга, событие 0 — самое свежее), cm / hm — есть ли эмбеддинг, in_m / in_h — маски, f [B, M, 5], cat [B, M],
hcat / hsrc / hev [B, H], u [B, D], nm / nh. Выход — [B, M, N2] и список имён NAMES (тот же порядок).

Группы (префикс имени):
  d_  форма распределения косинуса к истории: std, средние top-k, k-й максимум, доли выше порогов, разрыв, энтропия softmax
  a_  «паспорт» лучшего события: давность, источник, тип, категория, сила интереса (сколько похожих событий), конкуренция
  w_  окна и затухания: max по окнам, степени затухания, средние с весами давности, тренд, LSE с затуханием
  s_  источники и типы событий: окна, доли, средние
  c_  центроиды: косинус к центроиду последних 5 / 20 событий, старых, источника 1, типа 1, своей категории, главной оси,
      центроиду ленты и своей категории в ленте, персонализация (история минус лента)
  n_  кандидат среди кандидатов ленты: плотность соседей, дубли, релевантность и f соседей
  r_  соревнование кандидатов за события истории: softmax по кандидатам, выигранные события, запас, взаимный NN, dual softmax
  k_  категория в истории: окна, ранг частоты, отношение долей, давность первого появления, источники, затухания, визиты
  f_  f1–f5 относительно ленты: ничьи, место в размахе, z в категории, ранг в группе f2, разности
  u_  user_embedding
  g_  контекст ленты (одно значение на ленту)
  t_  ранги и z новых сильных признаков в ленте и в категории
  i_  максимумы с весом силы интереса и специфичности события
  x_  точные повторы, пары соседних событий, второе лучшее событие, сравнение с плотностью самой истории
"""
import torch

NEG = -1e4
CHUNK = 192  # лент за проход: B x M x H тензоров одновременно живёт около десятка


def _rank(x, mask):
    v = x.masked_fill(~mask, float("inf"))
    s = v.sort(dim=1).values
    lo = torch.searchsorted(s, v.contiguous(), right=False).float()
    hi = torch.searchsorted(s, v.contiguous(), right=True).float()
    n = mask.sum(1, keepdim=True).float()
    return (((lo + hi - 1) / 2) / (n - 1).clamp_min(1)).masked_fill(~mask, 0.5)


def _z(x, mask):
    m = mask.float()
    n = m.sum(1, keepdim=True).clamp_min(1)
    mu = (x * m).sum(1, keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-3)
    return (((x - mu) / sd).clamp(-5, 5)) * m


def _grp_stats(x, key, mask, ncls):
    """Среднее и std x по группам key внутри ленты (по маске), разнесённые обратно на кандидатов; и размер группы."""
    oh = torch.nn.functional.one_hot(key, ncls).float() * mask[..., None].float()  # B M K
    n = oh.sum(1)  # B K
    s = (oh * x[..., None]).sum(1)
    q = (oh * (x * x)[..., None]).sum(1)
    mu = s / n.clamp_min(1)
    sd = (q / n.clamp_min(1) - mu * mu).clamp_min(0).sqrt()
    g = lambda t: t.gather(1, key)  # noqa: E731
    return g(mu), g(sd), g(n)


def _z_grp(x, key, mask, ncls):
    mu, sd, n = _grp_stats(x, key, mask, ncls)
    return (((x - mu) / sd.clamp_min(1e-3)).clamp(-5, 5) * (n > 1)) * mask


def _rank_pair(x, same, mask):
    """Ранг x среди кандидатов той же группы (same [B, M, M] — пара в одной группе), в [0, 1]; одиночка -> 0.5."""
    sm = same & mask[:, None, :] & mask[:, :, None]
    lt = ((x[:, None, :] < x[:, :, None]) & sm).sum(-1).float()
    eq = ((x[:, None, :] == x[:, :, None]) & sm).sum(-1).float()
    n = sm.sum(-1).float()
    return torch.where(n > 1, (lt + (eq - 1) / 2) / (n - 1).clamp_min(1), torch.full_like(n, 0.5))


def _norm(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def _feats(b):
    C, H, hm, im, cm, ih = b["C"], b["H"], b["hm"], b["in_m"], b["cm"], b["in_h"]
    B, M, Hn = C.shape[0], C.shape[1], H.shape[1]
    dev = C.device
    ncat = int(max(b["cat"].max().item(), b["hcat"].max().item())) + 1
    out = {}

    def add(name, v):
        if v.dim() == 1:
            v = v[:, None]
        out[name] = torch.nan_to_num(v.float().expand(B, M), nan=0.0, posinf=0.0, neginf=0.0)

    ar = torch.arange(Hn, device=dev).float()
    hmf = hm.float()
    V = cm[:, :, None] & hm[:, None, :]  # B M H
    Vf = V.float()
    has = V.any(-1)
    nV = Vf.sum(-1).clamp_min(1)
    fx = lambda v: torch.where(has, v, torch.zeros_like(v))  # noqa: E731
    cos = C @ H.transpose(1, 2)
    negc = cos.masked_fill(~V, NEG)
    smax, am = negc.max(-1)
    smax = fx(smax)
    ok = im & cm
    lfx = lambda v: torch.where(v > -1e3, v, torch.zeros_like(v))  # noqa: E731

    # ---------------- d_: распределение косинуса к истории
    mean = (cos * Vf).sum(-1) / nV
    add("d_std", fx((((cos - mean[..., None]) ** 2) * Vf).sum(-1) / nV).sqrt())
    K = min(20, Hn)
    tk = negc.topk(K, -1).values
    tkv = (tk > -1e3).float()
    for k in (2, 10, 20):
        kk = min(k, K)
        add(f"d_top{k}m", fx((tk[..., :kk] * tkv[..., :kk]).sum(-1) / tkv[..., :kk].sum(-1).clamp_min(1)))
    for k in (3, 5):
        add(f"d_k{k}", lfx(tk[..., k - 1]) if K >= k else torch.zeros_like(smax))
    for t in (0.5, 0.6, 0.7, 0.95):
        add(f"d_fr{int(t * 100)}", ((cos > t) & V).sum(-1) / nV)
    for t in (0.95, 0.99):
        add(f"d_n{int(t * 100)}", torch.log1p(((cos > t) & V).sum(-1).float()))
    s2 = lfx(tk[..., 1]) if K > 1 else smax
    add("d_gap1", fx(smax - s2))
    add("d_gapm", fx(smax - mean))
    for T in (0.05, 0.1):
        p = torch.softmax(negc / T, -1)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
        add(f"d_ent{int(T * 100):02d}", fx(ent / torch.log(nV + 1)))
    del p
    add("d_min", fx(cos.masked_fill(~V, 1e4).min(-1).values))
    add("d_frneg", ((cos < 0) & V).sum(-1) / nV)
    add("d_mean10", lfx((cos[..., :10] * Vf[..., :10]).sum(-1) / Vf[..., :10].sum(-1).clamp_min(1)))
    add("d_std20", ((((cos[..., :20] - (cos[..., :20] * Vf[..., :20]).sum(-1, keepdim=True) / Vf[..., :20].sum(-1, keepdim=True).clamp_min(1)) ** 2)
                     * Vf[..., :20]).sum(-1) / Vf[..., :20].sum(-1).clamp_min(1)).sqrt())
    add("d_top3m_l20", lfx(negc[..., :20].topk(min(3, min(20, Hn)), -1).values.clamp_min(NEG).mean(-1)))
    add("d_fr80_l20", ((cos[..., :20] > 0.8) & V[..., :20]).sum(-1) / Vf[..., :20].sum(-1).clamp_min(1))
    add("d_n90_l50", torch.log1p(((cos[..., :50] > 0.9) & V[..., :50]).sum(-1).float()))
    add("d_n70", torch.log1p(((cos > 0.7) & V).sum(-1).float()))
    w8 = cos.clamp_min(0) ** 8 * Vf
    add("d_eidx", torch.log1p((w8 * ar).sum(-1) / w8.sum(-1).clamp_min(1e-6)))
    del w8

    # ---------------- a_: паспорт лучшего события
    g = lambda t: t.gather(1, am)  # noqa: E731  [B, H] -> [B, M] по лучшему событию
    nh_eff = ih.sum(1, keepdim=True).float().clamp_min(1)
    add("a_logidx", fx(torch.log1p(am.float())))
    add("a_exp5", fx(torch.exp(-am.float() / 5)))
    add("a_exp30", fx(torch.exp(-am.float() / 30)))
    add("a_relidx", fx(am.float() / nh_eff))
    asrc, aev, acat = g(b["hsrc"]), g(b["hev"]), g(b["hcat"])
    for s in (0, 1, 2):
        add(f"a_src{s}", fx((asrc == s).float()))
    for e in (1, 2, 3, 4):
        add(f"a_ev{e}", fx((aev == e).float()))
    add("a_samecat", fx((acat == b["cat"]).float()))
    add("a_ties", fx(torch.log1p(((negc >= smax[..., None] - 0.02) & V).sum(-1).float())))
    HH = H @ H.transpose(1, 2)
    hp = hm[:, :, None] & hm[:, None, :]
    cnt_h = ((HH > 0.9) & hp).sum(-1).float()  # B H: сколько событий истории похожи на событие (сила интереса)
    hh_nn = HH.masked_fill(~hp | torch.eye(Hn, dtype=torch.bool, device=dev)[None], NEG).max(-1).values  # ближайшее другое событие
    add("a_icnt", fx(torch.log1p(g(cnt_h))))
    ncand_h = ((cos > 0.8) & V).sum(1).float()  # B H: сколько кандидатов похожи на событие
    add("a_ncand", fx(torch.log1p(g(ncand_h))))

    # ---------------- w_: окна и затухания
    for lo, hi in ((0, 2), (0, 30), (0, 50), (0, 100), (20, Hn), (50, Hn)):
        if lo < Hn:
            add(f"w_max{lo}_{hi if hi < Hn else 'end'}", lfx(negc[..., lo:hi].max(-1).values))
        else:
            add(f"w_max{lo}_{'end' if hi >= Hn else hi}", torch.zeros_like(smax))
    for gm in (0.9, 0.95, 0.999):
        add(f"w_dec{gm}", fx((cos * gm ** ar).masked_fill(~V, NEG).max(-1).values))
    add("w_hyp5", fx((cos / (1 + ar / 5)).masked_fill(~V, NEG).max(-1).values))
    for tau in (5, 50):
        wt = torch.exp(-ar / tau) * Vf
        add(f"w_rmean{tau}", fx((cos * wt).sum(-1) / wt.sum(-1).clamp_min(1e-6)))
    add("w_scnt80", torch.log1p((((cos > 0.8) & V).float() * torch.exp(-ar / 10)).sum(-1)))
    m10 = lfx(negc[..., :10].max(-1).values)
    m1050 = lfx(negc[..., 10:50].max(-1).values) if Hn > 10 else torch.zeros_like(smax)
    add("w_trend", m10 - m1050)
    add("w_lse05_e5", fx(0.05 * torch.logsumexp((negc - 0.05 * ar / 5) / 0.05, -1)))
    add("w_lse02_l20", lfx(0.02 * torch.logsumexp(negc[..., :20] / 0.02, -1)))
    add("w_lse05_l20", lfx(0.05 * torch.logsumexp(negc[..., :20] / 0.05, -1)))
    add("w_sharp10", fx(0.1 * torch.logsumexp(negc / 0.1, -1) - smax))

    # ---------------- s_: источники и типы событий
    src, ev = b["hsrc"][:, None, :], b["hev"][:, None, :]
    mxm = lambda m: lfx(negc.masked_fill(~m, NEG).max(-1).values)  # noqa: E731
    l10 = (ar < 10)[None, None, :]
    add("s_src1_l10", mxm((src == 1) & l10))
    add("s_src0_l10", mxm((src == 0) & l10))
    hi8 = (cos > 0.8) & V
    add("s_fr_src1_hi", (hi8 & (src == 1)).sum(-1) / hi8.sum(-1).clamp_min(1))
    add("s_src3", mxm(src == 3))
    add("s_src4", mxm(src == 4))
    s1 = (V & (src == 1)).float()
    add("s_src1_mean", (cos * s1).sum(-1) / s1.sum(-1).clamp_min(1))
    add("s_src1_n80", torch.log1p((hi8 & (src == 1)).sum(-1).float()))
    add("s_src1_ev1", mxm((src == 1) & (ev == 1)))
    add("s_src1_dec09", lfx((cos * 0.9 ** ar).masked_fill(~(V & (src == 1)), NEG).max(-1).values))
    add("s_lse05_src1d", lfx(0.05 * torch.logsumexp((negc.masked_fill(src != 1, NEG) - 0.05 * ar / 10) / 0.05, -1)))
    del s1, hi8

    # ---------------- c_: центроиды
    def cen(w):  # w [B, H] веса событий -> косинус кандидата с нормированным центроидом
        w = w * hmf
        v = _norm((w[..., None] * H).sum(1))
        return torch.where(cm & (w.sum(1, keepdim=True) > 0), (C * v[:, None, :]).sum(-1), torch.zeros_like(smax))

    hmean = _norm((hmf[..., None] * H).sum(1))
    add("c_last5", cen((ar < 5).float()[None].expand(B, Hn)))
    add("c_last20", cen((ar < 20).float()[None].expand(B, Hn)))
    add("c_old20", cen((ar >= 20).float()[None].expand(B, Hn)))
    add("c_src1", cen((b["hsrc"] == 1).float()))
    add("c_ev1", cen((b["hev"] == 1).float()))
    add("c_rec10", cen(torch.exp(-ar / 10)[None].expand(B, Hn)))
    oh_h = torch.nn.functional.one_hot(b["hcat"], ncat).float() * hmf[..., None]  # B H K
    ccent = _norm(oh_h.transpose(1, 2) @ H)  # B K D
    cc_v = ccent.gather(1, b["cat"][..., None].expand(B, M, C.shape[-1]))
    cat_has = oh_h.sum(1).gather(1, b["cat"]) > 0
    add("c_samecat", torch.where(cm & cat_has, (C * cc_v).sum(-1), torch.zeros_like(smax)))
    del cc_v, ccent
    v = _norm(torch.randn(B, C.shape[-1], device=dev, generator=torch.Generator(device=dev).manual_seed(0)))
    Hw = H * hmf[..., None]
    for _ in range(8):  # главная ось истории (степенной метод)
        v = _norm(((Hw @ v[..., None]).squeeze(-1)[..., None] * Hw).sum(1))
    add("c_pc1", torch.where(cm, (C * v[:, None, :]).sum(-1).abs(), torch.zeros_like(smax)))
    okf = ok.float()
    fmean = _norm((okf[..., None] * C).sum(1))
    cf = torch.where(cm, (C * fmean[:, None, :]).sum(-1), torch.zeros_like(smax))
    add("c_feed", cf)
    oh_c = torch.nn.functional.one_hot(b["cat"], ncat).float() * okf[..., None]  # B M K
    fcc = _norm(oh_c.transpose(1, 2) @ C).gather(1, b["cat"][..., None].expand(B, M, C.shape[-1]))
    add("c_feedcat", torch.where(cm, (C * fcc).sum(-1), torch.zeros_like(smax)))
    del fcc
    ch = torch.where(cm, (C * hmean[:, None, :]).sum(-1), torch.zeros_like(smax))
    add("c_pers", ch - cf)
    add("c_hmean", ch)

    # ---------------- n_: кандидат среди кандидатов ленты
    S = C @ C.transpose(1, 2)
    pm = ok[:, :, None] & ok[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
    npm = pm.sum(-1).float().clamp_min(1)
    for t in (0.5, 0.8, 0.9):
        add(f"n_fr{int(t * 100)}", ((S > t) & pm).sum(-1) / npm)
    add("n_dup97", torch.log1p(((S > 0.97) & pm).sum(-1).float()))
    Sn = S.masked_fill(~pm, NEG)
    add("n_s2", lfx(Sn.topk(min(2, M), -1).values[..., -1]) if M > 1 else torch.zeros_like(smax))
    samec = b["cat"][:, :, None] == b["cat"][:, None, :]
    add("n_cen_same", (S * (pm & samec)).sum(-1) / (pm & samec).sum(-1).clamp_min(1))
    add("n_cen_other", (S * (pm & ~samec)).sum(-1) / (pm & ~samec).sum(-1).clamp_min(1))
    nb8 = ((S > 0.8) & pm).float()
    add("n_nb_smax", (nb8 * smax[:, None, :]).sum(-1) / nb8.sum(-1).clamp_min(1))
    w4 = S.clamp_min(0) ** 4 * pm
    add("n_w4_smax", (w4 * smax[:, None, :]).sum(-1) / w4.sum(-1).clamp_min(1e-6))
    nb9 = (S > 0.9) & pm
    add("n_best_dup", torch.where(nb9.any(-1), smax - smax[:, None, :].masked_fill(~nb9, NEG).max(-1).values, torch.zeros_like(smax)))
    f = b["f"]
    add("n_nb_f5", (nb8 * f[..., 4][:, None, :]).sum(-1) / nb8.sum(-1).clamp_min(1))
    add("n_nb_f4", (nb8 * f[..., 3][:, None, :]).sum(-1) / nb8.sum(-1).clamp_min(1))
    nb7 = ((S > 0.7) & pm).float()
    add("n_nb_beat", (nb7 * (smax[:, None, :] > smax[:, :, None])).sum(-1) / nb7.sum(-1).clamp_min(1))
    add("n_maxS_smax", lfx((S * smax[:, None, :]).masked_fill(~pm, NEG).max(-1).values))
    del S, Sn, w4, nb7, nb8, nb9, pm

    # ---------------- r_: соревнование кандидатов за события истории
    negm = cos.masked_fill(~V, NEG)  # по оси кандидатов
    hw = hmf[:, None, :]
    for T, w, nm_ in ((0.05, hw, "r_rev05"), (0.05, hw * 0.9 ** ar, "r_rev05d"), (0.1, hw, "r_rev10"),
                      (0.02, hw * (b["hsrc"] == 1).float()[:, None, :], "r_rev02s1")):
        P = torch.softmax(negm / T, 1) * Vf
        add(nm_, (P * w).sum(-1) / w.sum(-1).clamp_min(1e-6))
    del P
    wv, wm = negm.max(1)  # B H: лучший кандидат события
    won = torch.zeros(B, M, device=dev).scatter_add_(1, wm, hmf * (wv > -1e3))
    wonr = torch.zeros(B, M, device=dev).scatter_add_(1, wm, hmf * (wv > -1e3) * torch.exp(-ar / 10))
    add("r_won", torch.log1p(won) * ok)
    add("r_wonr", wonr * ok)
    t2 = negm.topk(min(2, M), 1).values  # B 2 H
    second = t2[:, -1] if M > 1 else torch.full_like(wv, NEG)
    best_other = torch.where(torch.arange(M, device=dev)[None, :, None] == wm[:, None, :], second[:, None, :], wv[:, None, :])
    add("r_margin", lfx((cos - best_other.clamp_min(-1)).masked_fill(~V, NEG).max(-1).values))
    del best_other
    add("r_mnn", fx((wm.gather(1, am) == torch.arange(M, device=dev)[None]).float()))
    ds = torch.softmax(negc / 0.05, -1) * torch.softmax(negm / 0.05, 1) * Vf
    add("r_dual05", ds.max(-1).values)
    del ds
    col = cos.gather(2, am[:, None, :].expand(B, M, M))  # col[b, m', m] = cos(кандидат m', лучшее событие m)
    add("r_bestshare", fx(1.0 / ((col >= (smax[:, None, :] - 0.02)) & ok[:, :, None]).sum(1).float().clamp_min(1)))
    del col

    # ---------------- k_: категория в истории
    same = (b["cat"][:, :, None] == b["hcat"][:, None, :]) & ih[:, None, :]
    sf = same.float()
    ihf = ih.float()
    for w_ in (3, 5, 10, 50):
        add(f"k_l{w_}", sf[..., :w_].sum(-1) / ihf[:, :w_].sum(-1, keepdim=True).clamp_min(1))
    cc = (torch.nn.functional.one_hot(b["hcat"], ncat).float() * ihf[..., None]).sum(1)  # B K
    own = cc.gather(1, b["cat"])
    add("k_frank", torch.log1p((cc[:, None, :] > own[..., None]).sum(-1).float()))
    add("k_istop", (own >= cc.max(1, keepdim=True).values).float() * (own > 0))
    add("k_relmax", own / cc.max(1, keepdim=True).values.clamp_min(1))
    fcnt = (torch.nn.functional.one_hot(b["cat"], ncat).float() * im[..., None]).sum(1).gather(1, b["cat"])
    nmf, nhf = b["nm"][:, None].float(), ihf.sum(1, keepdim=True).clamp_min(1)
    add("k_lratio", torch.log((fcnt / nmf + 1e-3) / (own / nhf + 1e-3)))
    anys = same.any(-1)
    oldest = torch.where(same, ar, torch.full_like(ar, -1)).max(-1).values
    newest = torch.where(same, ar, torch.full_like(ar, 1e4)).min(-1).values
    add("k_oldest", torch.where(anys, torch.log1p(oldest), torch.full_like(oldest, -1)))
    add("k_span", torch.where(anys, torch.log1p(oldest - newest), torch.zeros_like(oldest)))
    for s in (0, 2):
        ms = ih & (b["hsrc"] == s)
        add(f"k_src{s}", (same & ms[:, None, :]).sum(-1) / ms.sum(1, keepdim=True).clamp_min(1))
    for tau in (3, 30):
        wd = torch.exp(-ar / tau) * ihf
        add(f"k_dec{tau}", (sf * wd[:, None, :]).sum(-1) / wd.sum(1, keepdim=True).clamp_min(1e-6))
    mo = lfx(negc.masked_fill(same, NEG).max(-1).values)
    ms_ = lfx(negc.masked_fill(~same, NEG).max(-1).values)
    add("k_smax_other", mo)
    add("k_same_minus_other", torch.where(anys & has, ms_ - mo, torch.zeros_like(mo)))
    sv = (same & V).float()
    add("k_same_mean", (cos * sv).sum(-1) / sv.sum(-1).clamp_min(1))
    s50 = same[..., :50]
    add("k_visits50", (s50[..., :-1] & ~s50[..., 1:]).sum(-1).float() + s50[..., -1].float() if s50.shape[-1] > 1 else s50.float().sum(-1))
    add("k_lse05_same", lfx(0.05 * torch.logsumexp(negc.masked_fill(~same, NEG) / 0.05, -1)))
    del sv, same, sf

    # ---------------- f_: f1–f5 относительно ленты
    imf = im.float()
    big = 1e9
    for i in range(5):
        x = f[..., i]
        lo = x.masked_fill(~im, big).min(1, keepdim=True).values
        hi_ = x.masked_fill(~im, -big).max(1, keepdim=True).values
        add(f"f_pct{i + 1}", ((x - lo) / (hi_ - lo).clamp_min(1e-6)) * imf)
        add(f"f_zcat{i + 1}", _z_grp(x, b["cat"], im, ncat))
    f2 = f[..., 1]
    same_f2 = f2[:, :, None] == f2[:, None, :]
    for i in (0, 2, 3, 4):
        x = f[..., i]
        add(f"f_tie{i + 1}", torch.log(((x[:, :, None] == x[:, None, :]) & im[:, None, :]).sum(-1).clamp_min(1).float()))
        add(f"f_rf2_{i + 1}", _rank_pair(x, same_f2, im))
    f4 = f[..., 3]
    add("f_f4_ismax", (f4 >= f4.masked_fill(~im, -big).max(1, keepdim=True).values).float() * imf)
    add("f_f4_ismin", (f4 <= f4.masked_fill(~im, big).min(1, keepdim=True).values).float() * imf)
    add("f_f5_m_f4", f[..., 4] - f4)
    add("f_f1_m_f3", f[..., 0] - f[..., 2])
    add("f_f1_x_f3", f[..., 0] * f[..., 2])
    sm2 = same_f2 & im[:, None, :] & im[:, :, None]
    add("f_f2g_f5gap", f[..., 4].masked_fill(~im, -big)[:, None, :].masked_fill(~sm2, -big).max(-1).values.clamp_min(-1) - f[..., 4])
    add("f_f2g_bestsim", (smax >= smax[:, None, :].masked_fill(~sm2, NEG).max(-1).values).float() * imf)
    del sm2, same_f2
    top5 = smax.masked_fill(~ok, NEG).topk(min(5, M), 1).indices
    add("f_f5_vs_top5", f[..., 4] - f[..., 4].gather(1, top5).mean(1, keepdim=True))
    add("f_f4_vs_top5", f4 - f4.gather(1, top5).mean(1, keepdim=True))

    # ---------------- u_: user_embedding
    u = b["u"]
    ud = torch.where(cm, (C * u[:, None, :]).sum(-1), torch.zeros_like(smax))
    add("u_zcat", _z_grp(ud, b["cat"], ok, ncat))
    ur = _norm(u - fmean)
    add("u_resid", torch.where(cm, (C * ur[:, None, :]).sum(-1), torch.zeros_like(smax)))
    ue = (H * u[:, None, :]).sum(-1).masked_fill(~hm, NEG).argmax(1)  # событие истории, ближайшее к user_embedding
    add("u_event", fx(cos.gather(2, ue[:, None, None].expand(B, M, 1)).squeeze(-1)))

    # ---------------- g_: контекст ленты (константа на ленту)
    l20 = hm[:, :20]
    p20 = l20[:, :, None] & l20[:, None, :] & ~torch.eye(min(20, Hn), dtype=torch.bool, device=dev)[None]
    add("g_hdiv", (HH[:, :20, :20] * p20).sum((1, 2)) / p20.sum((1, 2)).clamp_min(1))
    S2 = C @ C.transpose(1, 2)
    pmf = ok[:, :, None] & ok[:, None, :]
    add("g_fdiv", (S2 * pmf).sum((1, 2)) / pmf.sum((1, 2)).clamp_min(1))
    del S2, pmf
    add("g_align", (smax * okf).sum(1) / okf.sum(1).clamp_min(1))
    add("g_smaxmax", smax.masked_fill(~ok, -1).max(1).values.clamp_min(0))
    add("g_n90", torch.log1p(((smax > 0.9) & ok).sum(1).float()))
    add("g_src1", ((b["hsrc"] == 1) & ih).sum(1) / ih.sum(1).clamp_min(1))
    add("g_ev1", ((b["hev"] == 1) & ih).sum(1) / ih.sum(1).clamp_min(1))
    pc = cc / cc.sum(1, keepdim=True).clamp_min(1)
    add("g_hent", -(pc * torch.log(pc.clamp_min(1e-12))).sum(1))
    fcat = (torch.nn.functional.one_hot(b["cat"], ncat).float() * imf[..., None]).sum(1)
    add("g_fncat", torch.log((fcat > 0).sum(1).float().clamp_min(1)))
    add("g_uh", (u * hmean).sum(-1))
    h5 = _norm((H[:, :5] * hmf[:, :5, None]).sum(1))
    add("g_h5f", (h5 * fmean).sum(-1))
    add("g_noemb", ((~cm) & im).sum(1) / im.sum(1).clamp_min(1))

    # ---------------- i_: сила интереса и специфичность события
    li = torch.log1p(cnt_h)[:, None, :]
    add("i_wmax", lfx((cos * li / li.max(-1, keepdim=True).values.clamp_min(1e-6)).masked_fill(~V, NEG).max(-1).values))
    add("i_rep3", lfx(negc.masked_fill((cnt_h < 3)[:, None, :], NEG).max(-1).values))
    add("i_single", lfx(negc.masked_fill((cnt_h > 1)[:, None, :], NEG).max(-1).values))
    wi = cnt_h[:, None, :] * Vf
    add("i_wmean", (cos * wi).sum(-1) / wi.sum(-1).clamp_min(1e-6))
    add("i_spec", lfx((cos / torch.log(2 + ncand_h)[:, None, :]).masked_fill(~V, NEG).max(-1).values))

    # ---------------- x_: повторы, пары событий, второе событие, плотность истории
    dup = (cos > 0.999) & V
    first = torch.where(dup, ar, torch.full_like(ar, 1e4)).min(-1).values
    add("x_dup_rec", torch.where(dup.any(-1), torch.exp(-first / 10), torch.zeros_like(first)))
    add("x_dup_src1", (dup & (src == 1)).any(-1).float())
    del dup
    if Hn > 2:
        add("x_last2", lfx(negc[..., 1]))
        add("x_last3", lfx(negc[..., 2]))
        pair = torch.minimum(negc[..., :-1], negc[..., 1:])
        add("x_pairmin", lfx(pair.max(-1).values))
        add("x_pairavg", lfx(((negc[..., :-1] + negc[..., 1:]) / 2).max(-1).values))
    else:
        for n_ in ("x_last2", "x_last3", "x_pairmin", "x_pairavg"):
            add(n_, torch.zeros_like(smax))
    am2 = negc.topk(min(2, Hn), -1).indices[..., -1]
    add("x_am2_log", fx(torch.log1p(am2.float())))
    add("x_am2_src1", fx((b["hsrc"].gather(1, am2) == 1).float()))
    nn_mean = (lfx(hh_nn) * hmf).sum(1, keepdim=True) / hmf.sum(1, keepdim=True).clamp_min(1)
    add("x_vs_hdens", fx(smax - nn_mean))
    add("x_diffmax", lfx((cos - (cos * okf[..., None]).sum(1, keepdim=True) / okf.sum(1).clamp_min(1)[:, None, None])
                         .masked_fill(~V, NEG).max(-1).values))
    add("x_ncat_higher", torch.log1p(((smax[:, None, :] > smax[:, :, None]) & samec & ok[:, None, :]).sum(-1).float()))
    del samec

    # ---------------- t_: ранги и z сильных новых признаков
    for nm_ in ("d_top10m", "r_rev05", "c_last5", "c_rec10", "i_wmax", "k_dec3", "r_margin", "w_dec0.9", "c_samecat"):
        add(f"t_r_{nm_}", _rank(out[nm_], im))
        add(f"t_z_{nm_}", _z(out[nm_], im))
    for nm_, val in (("smax", smax), ("d_top10m", out["d_top10m"]), ("r_rev05", out["r_rev05"])):
        add(f"t_zc_{nm_}", _z_grp(val, b["cat"], im, ncat))
    return out


NAMES = None
# 40 признаков heur2 с наибольшим gain в LightGBM lambdarank (num + sim + heur + pack + heur2, 70 тыс. лент M, 500 раундов;
# runs/heur2_screen/n70000/importance.tsv) — dense-признак "heur2top"
TOP40 = ["u_zcat", "f_f5_m_f4", "t_z_w_dec0.9", "r_rev05d", "r_rev02s1", "i_single", "f_zcat1", "f_f5_vs_top5", "f_f1_m_f3", "t_zc_r_rev05",
         "t_r_r_margin", "u_resid", "t_z_c_last5", "f_pct5", "f_zcat4", "w_trend", "n_nb_f4", "f_f4_vs_top5", "g_ev1", "t_zc_smax",
         "t_zc_d_top10m", "r_margin", "u_event", "f_pct3", "g_hdiv", "f_zcat2", "g_uh", "t_z_c_rec10", "s_fr_src1_hi", "f_pct4",
         "f_f2g_f5gap", "f_zcat5", "i_spec", "x_diffmax", "g_smaxmax", "t_z_c_samecat", "t_r_c_last5", "f_pct1", "n_cen_same", "t_r_r_rev05"]


def heur2_feats(b, chunk=CHUNK):
    """[B, M, N2] по лентам батча частями по chunk лент (ограничивает память B x M x H)."""
    global NAMES
    B = b["C"].shape[0]
    parts = []
    for s in range(0, B, chunk):
        sub = {k: (v[s:s + chunk] if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == B else v) for k, v in b.items()}
        o = _feats(sub)
        if NAMES is None:
            NAMES = list(o)
        parts.append(torch.stack([o[n] for n in NAMES], -1))
        del o
    Mx = max(p.shape[1] for p in parts)
    parts = [torch.nn.functional.pad(p, (0, 0, 0, Mx - p.shape[1])) for p in parts]
    return torch.cat(parts, 0)
