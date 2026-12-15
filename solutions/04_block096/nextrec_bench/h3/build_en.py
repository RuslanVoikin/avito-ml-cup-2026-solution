"""Группа en: «эхо соседей по эмбеддингу». Проба (probe_en.py, val): рост f5 у почти-дублей кандидата (cos top1 0.96) при
показах ДРУГИМ — кандидат кликают реже (AUC внутри ленты рост − падение 0.495, оба дня; corr с ec_dn 0.01; покрытие 35%).

Для каждого объявления кэша — top-K соседей по cos внутри той же категории среди объявлений пула (кроме самого себя):
  val/test — объявления val ∪ test (эмбеддинги из кэшей b1/val, b1/test);
  train    — объявления пула ec (случайные ленты train, ≤ 7169 в день; эмбеддинги из competition/train/item_embeddings).
У соседа n на момент ленты (окно ec [d−3, d+4], свой uid исключён): b = есть след. и пред. показ другому,
d = f5(след.) − f5(пред.).  Веса w = max(cos, 0).

Колонки (float16):  en_up, en_down, en_upmdown  Σ w·[d>0] / (Σ w·b + 0.5), то же для d<0, разность
                    en_dn      Σ w·b·d / (Σ w·b + 0.5)
                    en_cov     число соседей с b / K;  en_nx  Σ w·[есть след. показ] / K
                    en_dup     Σ_(cos>0.9) ([d>0] − [d<0]);  en_ndup число соседей с cos > 0.9;  en_top1  cos ближайшего

  python -I nextrec_bench/h3/build_en.py b1_val b1_test BM_train [b1_full_train]
  EN_WORKERS=8 — построчная часть в 8 процессов (результат тот же); EN_OUT=<каталог> — писать не в data/cache/H3F (проверка)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ec as E  # noqa: E402

K = 16
NM = ["en_up", "en_down", "en_upmdown", "en_dn", "en_cov", "en_nx", "en_dup", "en_ndup", "en_top1"]
dev = "cuda"
log = E.log
if os.environ.get("EN_OUT"):
    E.OUT = Path(os.environ["EN_OUT"])


def cache_items(path):
    """Уникальные объявления кэша: item, категория, эмбеддинг (int8)."""
    it = np.load(path / "item.npy", mmap_mode="r")
    ci = np.load(path / "cidx.npy", mmap_mode="r")
    cat = np.load(path / "cat.npy", mmap_mode="r")
    us, cs, es = [], [], []
    emb = np.load(path / "emb.npy", mmap_mode="r")
    for s in range(0, len(it), 20_000_000):
        a = np.asarray(it[s:s + 20_000_000]).astype(np.int64)
        c = np.asarray(ci[s:s + 20_000_000]).astype(np.int64)
        m = c >= 0
        u, j = np.unique(a[m], return_index=True)
        us.append(u); cs.append(np.asarray(cat[s:s + 20_000_000])[m][j].astype(np.int64)); es.append(c[m][j])
    u = np.concatenate(us)
    uu, j = np.unique(u, return_index=True)
    cidx = np.concatenate(es)[j]
    o = np.argsort(cidx)  # чтение emb по возрастанию индекса
    E_ = np.empty((len(uu), 128), np.int8)
    E_[o] = emb[cidx[o]]
    return uu, np.concatenate(cs)[j], E_


def pool_items(kind):
    if kind == "vt":
        parts = [cache_items(E.R / f"data/cache/b1/{s}") for s in ("val", "test")]
        u = np.r_[parts[0][0], parts[1][0]]
        uu, j = np.unique(u, return_index=True)
        return uu, np.r_[parts[0][1], parts[1][1]][j], np.r_[parts[0][2], parts[1][2]][j]
    ids = E.train_pool_feeds()
    df = (pl.scan_parquet(str(E.R / "data/competition/train/impressions/*.parquet"))
          .select("feed_id", "item_id", "item_id__embedding_idx", "category_id").filter(pl.col("feed_id").is_in(ids.implode()))
          .collect().explode(["item_id", "item_id__embedding_idx", "category_id"], empty_as_null=True)
          .filter(pl.col("item_id__embedding_idx") >= 0).unique("item_id").sort("item_id"))
    mm = np.memmap(E.R / "data/competition/train/item_embeddings/data.memmap", np.int8, "r", shape=(81557944, 128))
    ei = df["item_id__embedding_idx"].to_numpy().astype(np.int64)
    o = np.argsort(ei)
    EM = np.empty((len(ei), 128), np.int8)
    EM[o] = mm[ei[o]]
    return df["item_id"].to_numpy().astype(np.int64), df["category_id"].to_numpy().astype(np.int64), EM


def norm(x):
    t = torch.from_numpy(x).to(dev).float()
    return (t / t.norm(dim=1, keepdim=True).clamp_min(1e-6)).half()


def knn(q_it, q_cat, q_emb, p_it, p_cat, p_emb):
    """top-K соседей (индексы в пуле, cos) внутри категории, без самого объявления."""
    NB = np.full((len(q_it), K), -1, np.int64)
    SC = np.zeros((len(q_it), K), np.float32)
    for c in np.unique(q_cat):
        qi, pi = np.flatnonzero(q_cat == c), np.flatnonzero(p_cat == c)
        if len(pi) < 2:
            continue
        P = norm(p_emb[pi])
        pit = torch.from_numpy(p_it[pi]).to(dev)
        k = min(K, len(pi) - 1)
        bs = max(64, min(4096, int(3e8 // len(pi))))
        with torch.no_grad():
            for s in range(0, len(qi), bs):
                q = qi[s:s + bs]
                S = norm(q_emb[q]) @ P.T
                S.masked_fill_(torch.from_numpy(q_it[q]).to(dev)[:, None] == pit[None], -2)
                v, ix = S.topk(k, dim=1)
                NB[q, :k] = pi[ix.cpu().numpy()]
                SC[q, :k] = v.float().cpu().numpy()
        del P, pit
    return NB, SC


_G = {}
WORKERS = int(os.environ.get("EN_WORKERS", "1"))    # число процессов на построчную часть (после поиска соседей)


def _chunk(job):
    """Строки лент [a, b): статистики соседей -> срез общего файла. Данные — в _G (наследуются при fork)."""
    a, b = job
    g = _G
    PL, NB, SC, q_it, p_it, fo, ml = g["PL"], g["NB"], g["SC"], g["q_it"], g["p_it"], g["fo"], g["ml"]
    lo, hi = fo[a], fo[b]
    rep = ml[a:b]
    it = np.asarray(g["item"][lo:hi]).astype(np.int64)
    ts, uid, day = np.repeat(g["fts"][a:b], rep), np.repeat(g["fuid"][a:b], rep), np.repeat(g["fday"][a:b], rep)
    pos = np.searchsorted(q_it, it)
    ok = (pos < len(q_it)) & (q_it[np.minimum(pos, len(q_it) - 1)] == it)
    pos = np.minimum(pos, len(q_it) - 1)
    n = len(it)
    W, UP, DN, D, CNT, NX, DUP, NDUP = (np.zeros(n) for _ in range(8))
    f0 = np.zeros((n, 5), np.float32)
    for k in range(K):
        nbi = NB[pos, k]
        has = ok & (nbi >= 0)
        w = np.where(has, np.maximum(SC[pos, k], 0), 0.0)
        r = E.drift(PL, np.where(has, p_it[np.maximum(nbi, 0)], -1), ts, uid, f0, day)
        bb = has & (r["nx"] >= 0) & (r["pv"] >= 0)
        d = np.where(bb, PL["f"][np.maximum(r["nx"], 0), 4].astype(np.float64) - PL["f"][np.maximum(r["pv"], 0), 4], 0.0)
        up, dn = (bb & (d > 0)), (bb & (d < 0))
        W += w * bb; UP += w * up; DN += w * dn; D += w * d; CNT += bb; NX += w * (has & (r["nx"] >= 0))
        dup = has & (SC[pos, k] > 0.9)
        DUP += np.where(dup, up.astype(np.float64) - dn, 0.0); NDUP += dup
    top1 = np.where(ok, SC[pos, 0], 0.0)
    B = np.stack([UP / (W + .5), DN / (W + .5), (UP - DN) / (W + .5), D / (W + .5), CNT / K, NX / K, DUP, NDUP, top1], 1)
    X = np.load(g["tmpf"], mmap_mode="r+")
    X[lo:hi] = np.clip(np.nan_to_num(B), -6e4, 6e4).astype(np.float16)
    X.flush()
    del X
    return int(hi)


def build(tags):
    (E.OUT / "en_names.json").write_text(json.dumps(NM))
    cur = None
    for tag in tags:
        path, split = E.SPL[tag]
        kind = "train" if split == "train" else "vt"
        if cur != kind:
            PL = E.pool_train() if kind == "train" else E.pool_valtest()
            p_it, p_cat, p_emb = pool_items(kind)
            cur = kind
            log("pool", kind, "shows", len(PL["key"]), "items", len(p_it))
        q_it, q_cat, q_emb = cache_items(path)
        NB, SC = knn(q_it, q_cat, q_emb, p_it, p_cat, p_emb)
        del q_emb
        log(tag, "knn", len(q_it), "top1 cos", round(float(SC[:, 0].mean()), 3), ">0.9", round(float((SC[:, 0] > 0.9).mean()), 3))
        feed = np.load(path / "feed.npy")
        ml = np.load(path / "mlen.npy").astype(np.int64)
        item = np.load(path / "item.npy", mmap_mode="r")
        fts, fuid, fday = E.feed_meta(split, feed)
        N = len(item)
        fo = np.r_[0, np.cumsum(ml)]
        tmpf = E.OUT / f"en_{tag}.tmp.npy"
        X = np.lib.format.open_memmap(tmpf, "w+", np.float16, (N, len(NM)))
        X.flush()
        del X
        step = E.CH // 2 if WORKERS <= 1 else 1_000_000
        edges = np.unique(np.r_[np.searchsorted(fo, np.arange(0, N, step)), len(feed)])
        _G.update(PL=PL, NB=NB, SC=SC, q_it=q_it, p_it=p_it, item=item, fts=fts, fuid=fuid, fday=fday, fo=fo, ml=ml, tmpf=tmpf)
        jobs = list(zip(edges[:-1].tolist(), edges[1:].tolist()))
        if WORKERS <= 1:
            for j in jobs:
                log(tag, _chunk(j), "/", N)
        else:       # куски независимы и считаются на процессоре: дочерние процессы (fork) делят память родителя, CUDA не трогают
            import multiprocessing as mp
            with mp.get_context("fork").Pool(WORKERS) as pool:
                for i, hi in enumerate(pool.imap_unordered(_chunk, jobs)):
                    if i % 8 == 0 or i == len(jobs) - 1:
                        log(tag, "кусков", i + 1, "/", len(jobs))
        os.replace(tmpf, E.OUT / f"en_{tag}.npy")
        S = np.asarray(np.load(E.OUT / f"en_{tag}.npy", mmap_mode="r")[::7]).astype(np.float64)
        log(tag, "mean", dict(zip(NM, np.round(S.mean(0), 4).tolist())), "nz", dict(zip(NM, np.round((S != 0).mean(0), 3).tolist())))
        if tag == "b1_val":
            y = np.load(path / "target.npy"); fid = np.repeat(feed, ml)
            Xv = np.load(E.OUT / f"en_{tag}.npy").astype(np.float64)
            log("val AUC within feed", {c: round(E.auc_within(fid, y, Xv[:, j]), 4) for j, c in enumerate(NM)})


if __name__ == "__main__":
    build(sys.argv[1:])
