"""Данные стенда NextRec: готовые кэши лент -> признаки ленты на GPU -> батчи строк в формате NextRec.

Кэши (формат pipeline/E048_nn.Split, читаются через mmap, в память целиком не грузятся):
  M  data/cache/BM/train       мини-стенд: 723 тыс. лент, 61 млн кандидатов (bench/mini/prepare.py)
  A  data/cache/b1_full/train  весь train: 3.15 млн лент, 247 млн кандидатов
  val / test  data/cache/b1/{val,test}

Батч собирается по лентам: признаки, которым нужна вся лента (ранги и z внутри ленты, близость кандидата к истории),
считаются на GPU по всем кандидатам ленты, потом лента разворачивается в строки «кандидат + его контекст»,
и в train остаётся доля негативов NEG_RATE. Готовый батч — словарь {"features", "labels", "keys", "schema"}, который
NextRec принимает от DataLoader как есть, поэтому model.fit / evaluate / predict работают штатно.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, IterableDataset

CODE = Path(__file__).resolve().parents[1]
DROOT = Path(__file__).resolve().parents[1]
NEXTREC_SITE = DROOT / "data" / "cache" / "venv_nextrec" / "site"

DATASETS = {"M": DROOT / "data/cache/BM/train", "A": DROOT / "data/cache/b1_full/train"}
EVAL_CACHE = DROOT / "data/cache/b1"
VAL_DAY = DROOT / "runs/064_random_train/val_day.parquet"
EID_DIR = DROOT / "data/cache/nextrec_eid"  # общие замороженные таблицы контентных эмбеддингов для cand_eid / hist_eid

# ранги и z внутри ленты — те же функции, что в сетях исследования (pipeline/E048_nn.py)
_spec = importlib.util.spec_from_file_location("e048_nn", CODE / "pipeline" / "E048_nn.py")
NN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NN)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import heur2 as H2  # noqa: E402

DIM, NUM_F = NN.DIM, NN.NUM_F
NCAT, NSRC, NEV = NN.NCAT, NN.SRC, NN.EV
SIM_HIST = 256  # близость sim считается по всей истории (в кэше до 256 событий)
NBIN = 11  # корзины log2 для hlen_bin / mlen_bin (0 — пустышка)

# ширина dense-признаков и словари sparse/sequence; id сдвинуты на +1, 0 = пустышка
HEUR_DIR = DROOT / "data/cache/HEUR"  # табличные эвристики по строкам кэшей: pack_<кэш>.npy (build_pack.py)
PACK_TAG = ""  # "lag12" / "lag6": pack, где COEC и число показов посчитаны с отставанием (build_pack_lag.py); вместе с группой h3_lg12 / h3_lg6
N_HEUR, N_PACK, N_HEUR2 = 26, 14, 202
USE_PACK = False  # run.py включает, если "pack" есть в DENSE
DENSE_DIMS = {"num": NUM_F * 4 + 4, "sim": 13, "u": DIM, "cand_emb": DIM, "hist_mean": DIM, "heur": N_HEUR, "pack": N_PACK * 2,
              "heur2": N_HEUR2, "heur2top": len(H2.TOP40)}
# heur2 по группам (префикс имени) — каждая группа отдельным dense-полем h2_<группа>. Для M, val, test столбцы читаются из
# float16-кэша data/cache/H2F/h2_<кэш>.npy (sweep/build_h2.py), для A считаются на лету тем же heur2.heur2_feats
H2F_DIR = DROOT / "data/cache/H2F"
USE_H2 = False  # run.py включает, если в DENSE есть группа h2_*
H2_NAMES = __import__("json").loads((H2F_DIR / "names.json").read_text()) if (H2F_DIR / "names.json").exists() else []
H2_PREFIX = {"d": "d", "a": "a", "w": "w", "s": "s", "c": "c", "n": "n", "r": "r", "k": "k", "f": "f", "ug": "ug", "t": "t", "ix": "ix"}
H2_GROUPS = {f"h2_{g}": [i for i, n in enumerate(H2_NAMES) if n.split("_")[0] in g] for g in H2_PREFIX}
DENSE_DIMS |= {g: len(ix) for g, ix in H2_GROUPS.items()}
SPARSE_VOCAB = {"cat": NCAT + 1, "hlen_bin": NBIN, "mlen_bin": NBIN}
SEQ_VOCAB = {"hist_cat": NCAT + 1, "hist_src": NSRC + 1, "hist_ev": NEV + 1}
SEQ_SRC = {"hist_cat": "hcat", "hist_src": "hsrc", "hist_ev": "hev", "hist_eid": "hid"}  # имя последовательности -> массив батча
SEQ_SHARED = {"hist_cat": "cat", "hist_eid": "cand_eid"}  # общая таблица с sparse-признаком (DIN/BST/DIEN: пара «история — кандидат»)
EID_FEATURES = ("cand_eid", "hist_eid")  # словарь = строки общей таблицы (eid_table), задаётся при её загрузке
DENSE_INFO = {
    "num": "f1–f5, их ранг и z в ленте, ранг в категории ленты; log длины истории и ленты, доля и log числа кандидатов своей категории",
    "sim": "готовая близость кандидата к истории (cos): max, 4 сглаженных max, max по 8 свежим, cos с последним, max по источнику 1, "
           "cos с user_embedding, ранг и z max в ленте, ранг сглаженного max, есть ли история",
    "u": "user_embedding (нормирован)",
    "cand_emb": "контентный эмбеддинг кандидата (нормирован, 0 если нет)",
    "hist_mean": "средний эмбеддинг событий истории (до 256)",
    "heur": "эвристики из самой ленты: max cos с затуханием, второй max, число событий с cos > 0.9 / 0.8, max по 3 свежим, max по источникам "
            "0 / 2 / прочим и по типу события, контраст события по ленте (zmax), мягкая сумма совпадений, max в своей категории, доли категории "
            "в истории, центральность кандидата в ленте, группа f2, ранги",
    "pack": "табличные эвристики (build_pack.py): совместные появления all / ev1, H32, COEC объявления по train; значение и z в ленте",
    "heur2": "ещё 202 эвристики из самой ленты (heur2.py): форма распределения близости к истории, паспорт лучшего события, окна и "
             "затухания, источники, центроиды, соседи в ленте, соревнование кандидатов за события, категория, f относительно ленты, "
             "user_embedding, контекст ленты, ранги и z",
    "heur2top": "40 признаков heur2 с наибольшим gain в LightGBM (heur2.TOP40); считаются все 202, берутся 40",
}
H2_INFO = {"d": "форма распределения близости к истории", "a": "паспорт лучшего события", "w": "окна и затухания",
           "s": "источники и типы событий", "c": "центроиды", "n": "соседи в ленте", "r": "соревнование кандидатов за события",
           "k": "категория в истории", "f": "f1–f5 относительно ленты", "ug": "user_embedding и контекст ленты",
           "t": "ранги и z сильных признаков", "ix": "сила интереса, специфичность, повторы"}
DENSE_INFO |= {f"h2_{g}": f"heur2, группа {g}: {t}" for g, t in H2_INFO.items()}
# новые группы признаков (nextrec_bench/h3/build_<группа>.py): data/cache/H3F/<группа>_<кэш>.npy float16 [строк кэша, k] +
# <группа>_names.json; каждая группа — dense-поле h3_<группа>
H3F_DIR = DROOT / "data/cache/H3F"
H3_INFO = {"pr": "пары других людей: ко-ретривал и клик-связи h -> X", "ox": "другие держат объявление в истории: окна, источники, свежесть",
           "ag": "возраст объявлений истории (t_c по f4), вкус к возрасту, время ленты", "ec": "дрейф f5 при следующих показах другим (серое)",
           "lb": "свежие метки объявления у других за два размеченных дня до показа", "rf": "флаг случайной ленты (val/test — 1)",
           "en": "эхо соседей по эмбеддингу: дрейф f5 почти-дублей кандидата у других"}
H3_GROUPS = {f"h3_{f.name[:-11]}": __import__("json").loads(f.read_text()) for f in sorted(H3F_DIR.glob("*_names.json"))} if H3F_DIR.exists() else {}
USE_H3 = []  # run.py: группы h3_* из DENSE
IV_DIR = DROOT / "data/cache/IV"  # поведенческие векторы объявлений «с отставанием» (trank/build_iv.py): iv_c_<кэш>.npy по строкам кандидатов,
IV_KIND = "iv"                    # "iv" — только обученная таблица; "ivf" — плюс свёрнутые векторы редких объявлений
USE_IV = False                    # iv_h_<кэш>.npy по событиям истории; int8, вектор нормирован и умножен на 127, нули — вектора нет
DENSE_DIMS |= {g: len(n) for g, n in H3_GROUPS.items()}
DENSE_INFO |= {g: f"h3, {H3_INFO.get(g[3:], g[3:])}: " + ", ".join(n) for g, n in H3_GROUPS.items()}
SCHEMA = {"feature_scopes": {}, "feature_layout": "flat", "label_format": "pointwise", "list_size": None}


class FeedCache:
    """Кэш лент одного сплита: массивы через mmap, счётчики по лентам в памяти."""

    def __init__(self, path, name):
        p = Path(path)
        L = lambda k: np.load(p / f"{k}.npy", mmap_mode="r")  # noqa: E731
        self.name, self.path = name, p
        self.feed, self.h250 = np.asarray(L("feed")), np.asarray(L("h250"))
        self.mlen, self.hlen = np.asarray(L("mlen")).astype(np.int64), np.asarray(L("hlen")).astype(np.int64)
        self.coff, self.hoff = np.r_[0, np.cumsum(self.mlen)], np.r_[0, np.cumsum(self.hlen)]
        self.cidx, self.hidx, self.f, self.cat, self.target, self.item = (L(k) for k in ("cidx", "hidx", "f", "cat", "target", "item"))
        self.hcat, self.hsrc, self.hev = L("hcat"), L("hsrc"), L("hev")
        self.E, self.U = L("emb"), L("user")
        pk = HEUR_DIR / f"pack{PACK_TAG}_{p.parent.name}_{p.name}.npy"
        self.pack = np.load(pk, mmap_mode="r") if USE_PACK and pk.exists() else None
        hp = H2F_DIR / f"h2_{p.parent.name}_{p.name}.npy"
        self.h2 = np.load(hp, mmap_mode="r") if USE_H2 and hp.exists() else None
        self.h3 = {g: np.load(H3F_DIR / f"{g[3:]}_{p.parent.name}_{p.name}.npy", mmap_mode="r") for g in USE_H3}
        self.ivc = np.load(IV_DIR / f"{IV_KIND}_c_{p.parent.name}_{p.name}.npy", mmap_mode="r") if USE_IV else None
        self.ivh = np.load(IV_DIR / f"{IV_KIND}_h_{p.parent.name}_{p.name}.npy", mmap_mode="r") if USE_IV else None
        assert self.ivc is None or (len(self.ivc) == int(self.mlen.sum()) and len(self.ivh) == int(self.hlen.sum())), "векторы IV не от этого кэша"
        for g, x in self.h3.items():
            assert x.shape == (int(self.mlen.sum()), len(H3_GROUPS[g])), (g, x.shape)
        self.set_target(self.target)

    def set_target(self, target):
        """Метки строк (mmap / массив по строкам кэша) и счётчики позитивов / негативов лент; run.PSEUDO подменяет их псевдометками."""
        self.target = target
        pos = np.zeros(len(self.feed), np.int64)
        for s in range(0, len(self.feed), 200_000):  # по кускам: у A 247 млн строк
            e = min(s + 200_000, len(self.feed))
            t = np.asarray(self.target[self.coff[s]:self.coff[e]]) > 0
            pos[s:e] = np.add.reduceat(t.astype(np.int32), self.coff[s:e] - self.coff[s])
        self.npos, self.nneg = pos, self.mlen - pos

    def __len__(self):
        return len(self.feed)

    def rows(self, ids):
        """Номера строк кандидатов лент ids подряд (порядок лент сохраняется)."""
        return ranges(self.coff[ids], self.mlen[ids])

    def flat_meta(self, ids):
        """feed_id, item_id, target для строк лент ids в том же порядке, в каком их выдаёт загрузчик."""
        r = self.rows(ids)
        return np.repeat(self.feed[ids], self.mlen[ids]), np.asarray(self.item[r]), np.asarray(self.target[r]).astype(np.float64)


def ranges(starts, lens):
    """Конкатенация arange(starts[i], starts[i] + lens[i])."""
    st = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens)
    return st + np.arange(lens.sum())


def load_split(name, dataset="M"):
    path = DATASETS[dataset] if name == "train" else EVAL_CACHE / name
    return FeedCache(path, name)


def eid_table(dataset, dim, sample=2_000_000, seed=0):
    """Общая таблица контентных эмбеддингов train(dataset) + val + test, сжатая до dim: float32 [1 + N, dim], строка 0 — пустышка.
    Строки каждого сплита (его emb.npy) идут подряд со смещением offsets[сплит]: id = offset + cidx (или hidx).
    Эмбеддинги нормируются и проецируются на dim главных осей SVD без центрирования, так скалярные произведения
    приближают косинусы исходных 128-мерных векторов. Строится один раз (~2 мин) и кэшируется в EID_DIR."""
    import json
    EID_DIR.mkdir(parents=True, exist_ok=True)
    path, meta = EID_DIR / f"{dataset}_d{dim}.npy", EID_DIR / f"{dataset}_d{dim}.json"
    if path.exists() and meta.exists():
        info = json.loads(meta.read_text())
        return np.load(path, mmap_mode="r"), info
    srcs = {"train": DATASETS[dataset], "val": EVAL_CACHE / "val", "test": EVAL_CACHE / "test"}
    Es = {k: np.load(v / "emb.npy", mmap_mode="r") for k, v in srcs.items()}
    offsets, n = {}, 1
    for k, E in Es.items():
        offsets[k], n = n, n + len(E)
    norm = lambda a: (a := a.astype(np.float32)) / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)  # noqa: E731
    rng = np.random.default_rng(seed)
    X = np.concatenate([norm(np.asarray(E[np.sort(rng.choice(len(E), max(sample * len(E) // (n - 1), 1), replace=False))]))
                        for E in Es.values()])
    w, V = np.linalg.eigh(X.T.astype(np.float64) @ X)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order[:dim]].astype(np.float32)
    a, b = X[rng.integers(0, len(X), 200_000)], X[rng.integers(0, len(X), 200_000)]
    corr = float(np.corrcoef((a * b).sum(1), ((a @ V) * (b @ V)).sum(1))[0, 1])
    tmp = path.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, dim))
    out[0] = 0
    for k, E in Es.items():
        for s in range(0, len(E), 2_000_000):
            out[offsets[k] + s: offsets[k] + s + min(2_000_000, len(E) - s)] = norm(np.asarray(E[s:s + 2_000_000])) @ V
    out.flush()
    del out
    tmp.rename(path)
    info = {"rows": n, "dim": dim, "offsets": offsets, "energy": float(w[:dim].sum() / w.sum()), "cos_corr": corr,
            "sources": {k: str(v) for k, v in srcs.items()}}
    meta.write_text(json.dumps(info, indent=1))
    return np.load(path, mmap_mode="r"), info


def val_days(cache):
    """День val (22 / 24) для каждой ленты кэша val."""
    return (pl.DataFrame({"feed_id": cache.feed}).join(pl.read_parquet(VAL_DAY), on="feed_id", how="left", maintain_order="left")["day"]
            .to_numpy())


TRAIN_META = DROOT / "data/cache/E236/tr_lists_all.parquet"   # feed_id, timestamp всех лент train
TRAIN_POST = DROOT / "runs/064_random_train/select2.parquet"  # апостериорная вероятность случайного порядка ленты (E064)


def train_meta(cache):
    """Для каждой ленты кэша train: день месяца по Москве (в train есть 6–14 и 17–19 сентября, 15–16 пусты) и post —
    вероятность того, что лента показана в случайном порядке (среднее двух половин отбора E064; найденные случайные — post > 0.5)."""
    m = pl.read_parquet(TRAIN_META, columns=["feed_id", "timestamp"])
    s = pl.read_parquet(TRAIN_POST, columns=["feed_id", "post2_A", "post2_B"])
    d = (pl.DataFrame({"feed_id": cache.feed}).join(m, on="feed_id", how="left", maintain_order="left")
         .join(s, on="feed_id", how="left", maintain_order="left"))
    assert d["timestamp"].null_count() == 0, "лента train без времени"
    dom = ((d["timestamp"].to_numpy().astype(np.int64) + 10800) // 86400 - 20696).astype(np.int32)  # 20702 = 6 сентября 2026
    post = ((d["post2_A"] + d["post2_B"]) / 2).fill_null(0.0).to_numpy()
    return dom, post


def train_fold(cache, k):
    """Номер части 0..k-1 для каждой ленты кэша train — по хэшу user_id, так что все ленты пользователя лежат в одной части."""
    m = pl.read_parquet(TRAIN_META, columns=["feed_id", "user_id"])
    d = pl.DataFrame({"feed_id": cache.feed}).join(m, on="feed_id", how="left", maintain_order="left")
    assert d["user_id"].null_count() == 0, "лента train без пользователя"
    u = d["user_id"].to_numpy().astype(np.uint64)
    return (((u * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(40)) % np.uint64(k)).astype(np.int64)


# ---------------------------------------------------------------- признаки на GPU

def _emb(E, idx, dev):
    """Строки int8-таблицы эмбеддингов -> нормированные float на GPU; idx < 0 -> 0."""
    ok = idx >= 0
    out = torch.zeros((len(idx), DIM), device=dev)
    if ok.any():
        e = torch.from_numpy(np.asarray(E[idx[ok]])).to(dev).float()
        out[torch.from_numpy(ok).to(dev)] = e / e.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return out


def gather(c, ids, dev, hist_cap=SIM_HIST):
    """Ленты ids -> тензоры B x M (кандидаты) и B x H (история, 0 = свежее событие)."""
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)  # noqa: E731
    mlen, hlen = c.mlen[ids], np.minimum(c.hlen[ids], hist_cap)
    B, Mx, Hx = len(ids), int(mlen.max()), max(int(hlen.max()), 1)
    in_m = torch.arange(Mx, device=dev)[None] < T(mlen)[:, None]
    in_h = torch.arange(Hx, device=dev)[None] < T(hlen)[:, None]
    cr, hr = c.rows(ids), ranges(c.hoff[ids], hlen)

    def pad(v, mask, fill=0):
        out = torch.full((*mask.shape, *v.shape[1:]), fill, dtype=v.dtype, device=dev)
        out[mask] = v
        return out

    cid, hid = np.asarray(c.cidx[cr]), np.asarray(c.hidx[hr])
    b = {"in_m": in_m, "in_h": in_h, "nm": T(mlen), "nh": T(c.hlen[ids])}
    off = getattr(c, "eid_off", None)  # смещение сплита в общей таблице (eid_table); id 0 — нет эмбеддинга / пустышка
    if off is not None:
        b["cid"] = pad(T(np.where(cid >= 0, cid.astype(np.int64) + off, 0)), in_m)
        b["hid"] = pad(T(np.where(hid >= 0, hid.astype(np.int64) + off, 0)), in_h)
    b["C"], b["H"] = pad(_emb(c.E, cid, dev), in_m), pad(_emb(c.E, hid, dev), in_h)
    b["cm"], b["hm"] = pad(T(cid >= 0), in_m, False), pad(T(hid >= 0), in_h, False)
    b["f"] = pad(T(np.asarray(c.f[cr], np.float32)), in_m)
    b["cat"] = pad(T(np.asarray(c.cat[cr])).long().clamp(0, NCAT - 1), in_m)
    if getattr(c, "pack", None) is not None:
        b["pack"] = pad(T(np.asarray(c.pack[cr], np.float32)), in_m)
    if getattr(c, "h2", None) is not None:
        b["h2"] = pad(T(np.asarray(c.h2[cr])).float(), in_m)
    for g, x in getattr(c, "h3", {}).items():
        b[g] = pad(T(np.asarray(x[cr])).float(), in_m)
    if getattr(c, "ivc", None) is not None:
        b["ivc"] = pad(T(np.asarray(c.ivc[cr])).float() / 127.0, in_m)
        b["ivh"] = pad(T(np.asarray(c.ivh[hr])).float() / 127.0, in_h)
    b["y"] = pad(T(np.asarray(c.target[cr])).float(), in_m)
    for k, n in (("hcat", NCAT), ("hsrc", NSRC), ("hev", NEV)):
        b[k] = pad(T(np.asarray(getattr(c, k)[hr])).long().clamp(0, n - 1), in_h)
    u = torch.from_numpy(np.asarray(c.U[ids])).to(dev).float()
    b["u"] = u / u.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return b


def num_feats(b):
    """24 числа кандидата: f1–f5, их ранг и z в ленте, ранг в категории ленты; контекст ленты (как num в E160–E162)."""
    im = b["in_m"]
    feats, cat_cnt = [], None
    for i in range(NUM_F):
        f = b["f"][..., i]
        r = NN.rank_avg(f, im)
        rc, cat_cnt = NN.rank_in_cat(r, b["cat"], im)
        feats += [f, r, NN.z_in_feed(f, im), rc]
    nm = b["nm"][:, None].float()
    ctx = [torch.log1p(b["nh"][:, None].float()).expand_as(cat_cnt) / 6, torch.log(nm).expand_as(cat_cnt) / 6, cat_cnt / nm,
           torch.log1p(cat_cnt) / 6]
    return torch.stack(feats + ctx, dim=-1)


def sim_feats(b):
    """13 чисел готовой близости кандидата к истории по всей истории (копия E161/E162 sim_feats)."""
    C, H, hm, im = b["C"], b["H"], b["hm"], b["in_m"]
    cos = C @ H.transpose(1, 2)
    valid = hm[:, None, :].expand_as(cos)
    has = hm.any(1)[:, None].expand(im.shape).float()
    neg = cos.masked_fill(~valid, -1e4)
    smax = torch.where(has > 0, neg.max(-1).values, torch.zeros_like(has))
    feats = [smax]
    for T in (0.02, 0.05, 0.1, 0.3):
        v = T * torch.logsumexp(neg / T, dim=-1)
        feats.append(torch.where(has > 0, v, torch.zeros_like(v)))
    m8 = neg[..., :min(8, cos.shape[-1])].max(-1).values
    feats.append(torch.where(m8 > -1e3, m8, torch.zeros_like(m8)))
    l1 = neg[..., 0]
    feats.append(torch.where(l1 > -1e3, l1, torch.zeros_like(l1)))
    s1 = cos.masked_fill(~(valid & (b["hsrc"][:, None, :] == 1)), -1e4).max(-1).values
    feats.append(torch.where(s1 > -1e3, s1, torch.zeros_like(s1)))
    feats.append((C * b["u"][:, None, :]).sum(-1))
    feats.append(NN.rank_avg(smax, im))
    feats.append(NN.z_in_feed(smax, im))
    feats.append(NN.rank_avg(feats[2], im))
    feats.append(has)
    return torch.stack(feats, -1)


def heur_feats(b):
    """26 эвристик кандидата из самой ленты (стенд heur/: группы hist, cat, new)."""
    C, H, hm, im, cm, ih = b["C"], b["H"], b["hm"], b["in_m"], b["cm"], b["in_h"]
    Hn, dev, NEG = H.shape[1], C.device, -1e4
    fix = lambda v: torch.where(v > -1e3, v, torch.zeros_like(v))  # noqa: E731
    cos = C @ H.transpose(1, 2)
    valid = hm[:, None, :] & cm[:, :, None]
    ar = torch.arange(Hn, device=dev).float()
    neg = cos.masked_fill(~valid, NEG)
    negd = (cos * 0.99 ** ar).masked_fill(~valid, NEG)
    src, ev = b["hsrc"][:, None, :], b["hev"][:, None, :]
    mx = lambda m: fix(negd.masked_fill(~m, NEG).max(-1).values)  # noqa: E731
    smax_dec = fix(negd.max(-1).values)
    feats = [smax_dec, fix(neg.topk(2, -1).values[..., 1]) if Hn > 1 else torch.zeros_like(smax_dec),
             torch.log1p((neg > 0.9).sum(-1).float()), torch.log1p((neg > 0.8).sum(-1).float()), fix(neg[..., :3].max(-1).values),
             mx(src == 0), mx(src == 2), mx(src > 2), mx(ev == 1), mx(ev != 1)]
    w = (im & cm)[:, :, None].float()  # контраст события по кандидатам ленты
    n = w.sum(1, keepdim=True).clamp_min(1)
    mu = (cos * w).sum(1, keepdim=True) / n
    sd = (((cos - mu) ** 2 * w).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-3)
    zmax = fix(((cos - mu) / sd).masked_fill(~valid, NEG).max(-1).values)
    wr = torch.exp(-ar / 10)
    feats += [zmax, (cos.clamp_min(0) ** 4 * valid * wr).sum(-1) / (hm * wr).sum(-1, keepdim=True).clamp_min(1e-6)]
    del neg, mu, sd
    same = (b["cat"][:, :, None] == b["hcat"][:, None, :]) & ih[:, None, :]
    wd = (0.9 ** ar) * ih
    s1 = ih & (b["hsrc"] == 1)
    feats += [mx(same), same.float().sum(-1) / ih.sum(1, keepdim=True).clamp_min(1),
              (same & s1[:, None, :]).float().sum(-1) / s1.sum(1, keepdim=True).clamp_min(1),
              (same * wd[:, None, :]).sum(-1) / wd.sum(1, keepdim=True).clamp_min(1e-6), same[..., 0].float()]
    del same, negd, cos
    ok = im & cm  # центральность кандидата среди кандидатов ленты
    S = C @ C.transpose(1, 2)
    pm = ok[:, :, None] & ok[:, None, :] & ~torch.eye(C.shape[1], dtype=torch.bool, device=dev)[None]
    cen_mean = (S * pm).sum(-1) / pm.sum(-1).clamp_min(1)
    feats += [cen_mean, torch.log1p(((S > 0.7) & pm).sum(-1).float()), fix(S.masked_fill(~pm, NEG).max(-1).values)]
    del S, pm
    f2 = b["f"][..., 1]
    feats += [torch.log(((f2[:, :, None] == f2[:, None, :]) & im[:, None, :]).sum(-1).clamp_min(1).float()), (f2 == 0).float(),
              NN.rank_avg(smax_dec, im), NN.z_in_feed(zmax, im), NN.rank_avg(cen_mean, im), (~cm).float()]
    return torch.stack(feats, -1)


def pack_feats(b):
    """Табличные эвристики: значение и z внутри ленты."""
    P, im = b["pack"], b["in_m"]
    return torch.cat([P, torch.stack([NN.z_in_feed(P[..., j], im) for j in range(P.shape[-1])], -1)], -1)


def log_bin(x):
    return (torch.log2(x.float() + 1).floor().long() + 1).clamp(1, NBIN - 1)


def build_rows(b, names, hist_len, pad_right=False):
    """Признаки на ленту -> признаки на строку (все кандидаты ленты подряд). names — нужные модели имена."""
    fb, fj = b["in_m"].nonzero(as_tuple=True)
    x = {}
    if "num" in names:
        x["num"] = num_feats(b)[fb, fj]
    if "sim" in names:
        x["sim"] = sim_feats(b)[fb, fj]
    if "heur" in names:
        x["heur"] = heur_feats(b)[fb, fj]
    if "pack" in names:
        x["pack"] = pack_feats(b)[fb, fj]
    if "heur2" in names or "heur2top" in names:
        h2 = H2.heur2_feats(b)[fb, fj]
        if "heur2" in names:
            x["heur2"] = h2
        if "heur2top" in names:
            x["heur2top"] = h2[:, [H2.NAMES.index(n) for n in H2.TOP40]]
        del h2
    groups = [n for n in names if n in H2_GROUPS]
    if groups:
        if "h2" in b:
            h2 = b["h2"][fb, fj]
        else:
            h2 = H2.heur2_feats(b)[fb, fj]
            assert H2.NAMES == H2_NAMES, "порядок heur2.NAMES не совпадает с H2F/names.json"
        for g in groups:
            x[g] = h2[:, H2_GROUPS[g]]
        del h2
    for g in names:
        if g in H3_GROUPS:
            x[g] = b[g][fb, fj]
    if "u" in names:
        x["u"] = b["u"][fb]
    if "cand_emb" in names:
        x["cand_emb"] = b["C"][fb, fj]
    if "hist_mean" in names:
        hm = b["hm"].float()
        x["hist_mean"] = ((b["H"] * hm[..., None]).sum(1) / hm.sum(1, keepdim=True).clamp_min(1))[fb]
    if "cat" in names:
        x["cat"] = b["cat"][fb, fj] + 1
    if "hlen_bin" in names:
        x["hlen_bin"] = log_bin(b["nh"])[fb]
    if "mlen_bin" in names:
        x["mlen_bin"] = log_bin(b["nm"])[fb]
    if "cand_eid" in names:
        x["cand_eid"] = b["cid"][fb, fj]
    seqs = [n for n in ("hist_cat", "hist_src", "hist_ev", "hist_eid") if n in names]
    if seqs:
        k = min(hist_len, b["in_h"].shape[1])
        hin = b["in_h"][:, :k]
        for n in seqs:
            v = b[SEQ_SRC[n]][:, :k]
            s = (v if n == "hist_eid" else v + 1).masked_fill(~hin, 0)  # hist_eid уже со сдвигом (0 — нет эмбеддинга)
            if pad_right:  # действительные события слева от свежего к старому -> по времени, пустышки справа (DIEN)
                order = ((~hin).long() * (k + 1) + torch.arange(k - 1, -1, -1, device=s.device)[None]).argsort(1)
                s = s.gather(1, order)
            else:  # по времени, свежее в конце, пустышки слева (соглашение NextRec: max_len берёт хвост)
                s = s.flip(1)
            if k < hist_len:
                s = torch.nn.functional.pad(s, (0, hist_len - k) if pad_right else (hist_len - k, 0))
            x[n] = s[fb]
    return x, b["y"][fb, fj], fb


# ---------------------------------------------------------------- StandardScaler

def fit_scaler(cache, ids, names, dev, max_feeds=20000, seed=0, rows_per_batch=65536, hist_len=32):
    """StandardScaler по строкам train: {имя dense-признака: (mean [d], std [d])} на dev.
    Статистика по всем кандидатам max_feeds случайных лент ids (без сэмплинга негативов); std = 0 -> 1, как в sklearn."""
    ids = np.asarray(ids)
    if max_feeds and len(ids) > max_feeds:
        ids = np.sort(np.random.default_rng(seed).choice(ids, max_feeds, replace=False))
    acc = {}
    for b in FeedBatches(cache, ids, names, rows_per_batch, dev, hist_len=hist_len):
        for k, v in b["features"].items():
            v = v.double()
            n, s, q = acc.get(k, (0, 0.0, 0.0))
            acc[k] = (n + len(v), s + v.sum(0), q + (v * v).sum(0))
    out = {}
    for k, (n, s, q) in acc.items():
        mean = s / n
        std = (q / n - mean * mean).clamp_min(0).sqrt()
        std = torch.where(std < 1e-8, torch.ones_like(std), std)
        out[k] = (mean.float(), std.float())
    return out, len(ids)


def apply_scaler(x, scaler):
    for k, (mean, std) in scaler.items():
        if k in x:
            x[k] = (x[k] - mean) / std
    return x


# ---------------------------------------------------------------- загрузчики

# признаки строки, общие для всей ленты: в listwise-батче они идут один раз на список ([n, ...]), NextRec размножает их сам
SHARED = {"u", "hist_mean", "hlen_bin", "mlen_bin", "hist_cat", "hist_src", "hist_ev", "hist_eid"}
LIST_MODES = ("per_positive", "per_feed")


def sample_in_groups(start, count, k, gen):
    """[n, k] номеров: start + k случайных позиций из count (без повторов, если count >= k, иначе с повторами)."""
    n, dev = len(start), start.device
    mx = max(int(count.max()), 1)
    keys = torch.rand((n, mx), device=dev, generator=gen).masked_fill(torch.arange(mx, device=dev)[None] >= count[:, None], -1.0)
    top = keys.topk(min(k, mx), dim=1).indices
    if top.shape[1] < k:
        top = torch.nn.functional.pad(top, (0, k - top.shape[1]))
    rep = (torch.rand((n, k), device=dev, generator=gen) * count[:, None]).long().clamp_max((count - 1).clamp_min(0)[:, None])
    pos = torch.where(torch.arange(k, device=dev)[None] < count[:, None], top, rep)
    return start[:, None] + pos


def build_lists(y, fb, n_feeds, L, mode, gen):
    """Списки фиксированной длины L из строк батча (строки идут лентами подряд). Возвращает [n_lists, L] номеров строк.
    per_positive: на каждый позитив — он + L-1 негативов той же ленты;
    per_feed: на ленту — до L-1 её позитивов + негативы до длины L.
    Негативы без повторов, если их хватает; иначе с повторами (в ленте от 5 кандидатов)."""
    pos_rows, neg_rows = (y > 0).nonzero(as_tuple=True)[0], (y <= 0).nonzero(as_tuple=True)[0]
    npos = torch.bincount(fb[pos_rows], minlength=n_feeds)
    nneg = torch.bincount(fb[neg_rows], minlength=n_feeds)
    pst, nst = npos.cumsum(0) - npos, nneg.cumsum(0) - nneg
    if mode == "per_positive":
        f = fb[pos_rows]
        neg = neg_rows[sample_in_groups(nst[f], nneg[f], L - 1, gen)]
        return torch.cat([pos_rows[:, None], neg], 1)
    f = ((npos > 0) & (nneg > 0)).nonzero(as_tuple=True)[0]
    P = npos[f].clamp_max(L - 1)
    ps = pos_rows[sample_in_groups(pst[f], npos[f], L - 1, gen)]
    ns = neg_rows[sample_in_groups(nst[f], nneg[f], L - 1, gen)]
    col = torch.arange(L - 1, device=y.device)[None]
    bad = torch.cat([col >= P[:, None], col >= (L - P)[:, None]], 1)  # первые P позитивов и первые L-P негативов
    order = (bad.long() * (2 * L) + torch.arange(2 * L - 2, device=y.device)[None]).argsort(1)[:, :L]
    return torch.cat([ps, ns], 1).gather(1, order)


class FeedBatches(IterableDataset):
    """Батчи для NextRec.
    train, list_size = 0 (pointwise): строки перемешанных лент, в каждой все позитивы и доля neg_rate негативов (пересэмплинг каждую эпоху);
    train, list_size = L (listwise): списки [n, L] по list_mode (build_lists), ~rows_per_batch / L списков в батче;
    eval: все строки, ленты по порядку (порядок совпадает с cache.flat_meta(ids))."""

    def __init__(self, cache, ids, names, rows_per_batch, dev, hist_len=32, train=False, neg_rate=1.0, seed=0, pad_right=False,
                 list_size=0, list_mode="per_positive", scaler=None):
        super().__init__()
        self.scaler = scaler or {}  # {имя: (mean, std)} из fit_scaler — нормировка dense-признаков
        assert list_mode in LIST_MODES, list_mode
        self.c, self.ids, self.names, self.dev = cache, np.asarray(ids), set(names), dev
        self.rows, self.hist_len, self.train, self.neg_rate, self.seed, self.pad_right = rows_per_batch, hist_len, train, neg_rate, seed, pad_right
        self.L, self.list_mode = (list_size if train else 0), list_mode
        self.epoch = 0
        # ожидаемое число строк (в listwise — элементов списков) ленты: по нему ленты делятся на батчи примерно по rows_per_batch
        npos, nneg = cache.npos[self.ids], cache.nneg[self.ids]
        if not train:
            exp = cache.mlen[self.ids]
        elif self.L:
            exp = (npos if list_mode == "per_positive" else (npos > 0) & (nneg > 0)) * self.L
        else:
            exp = npos + neg_rate * nneg
        self.exp_rows = np.asarray(exp, float)
        self.n_batches = max(int(np.ceil(self.exp_rows.sum() / rows_per_batch)), 1)

    def __len__(self):
        return self.n_batches

    def plan(self):
        if self.train:
            perm = np.random.default_rng(self.seed * 1000 + self.epoch).permutation(len(self.ids))
        else:
            perm = np.arange(len(self.ids))
        cs = np.cumsum(self.exp_rows[perm])
        cuts = np.searchsorted(cs, np.arange(1, self.n_batches) * cs[-1] / self.n_batches)
        parts = np.split(perm, cuts)
        # train: ленты батча по возрастанию номера — подряд в mmap; eval: порядок не трогаем (выравнивание с flat_meta)
        return [self.ids[np.sort(p)] if self.train else self.ids[p] for p in parts if len(p)]

    def __iter__(self):
        g = torch.Generator(device=self.dev).manual_seed(self.seed * 1000 + self.epoch)
        plan = self.plan()
        self.epoch += 1
        for ids in plan:
            with torch.no_grad():
                b = gather(self.c, ids, self.dev)
                x, y, fb = build_rows(b, self.names, self.hist_len, self.pad_right)
                if self.scaler:
                    x = apply_scaler(x, self.scaler)
                if self.L:
                    li = build_lists(y, fb, len(ids), self.L, self.list_mode, g)
                    if not len(li):
                        continue
                    x = {k: (v[li[:, 0]] if k in SHARED else v[li]) for k, v in x.items()}
                    y, fb = y[li], fb[li[:, 0]]  # ключ — лента списка, [n]
                    schema = {"feature_scopes": {k: ("shared" if k in SHARED else "candidate") for k in x},
                              "feature_layout": "candidate_list", "label_format": "candidate_list", "list_size": self.L}
                else:
                    if self.train and self.neg_rate < 1.0:
                        keep = (y > 0) | (torch.rand(y.shape, device=self.dev, generator=g) < self.neg_rate)
                        x, y, fb = {k: v[keep] for k, v in x.items()}, y[keep], fb[keep]
                    schema = dict(SCHEMA)
            feed = self.c.feed[ids][fb.cpu().numpy()].astype(np.int64)
            yield {"features": x, "labels": {"label": y}, "keys": {"feed_id": feed}, "schema": schema}


class MixBatches(IterableDataset):
    """Батчи нескольких FeedBatches вперемешку (train + ленты с псевдометками): порядок источников — случайная перестановка
    по числу их батчей, новая каждую эпоху."""

    def __init__(self, parts, seed=0):
        super().__init__()
        self.parts, self.seed, self.epoch = parts, seed, 0

    def __len__(self):
        return sum(len(p) for p in self.parts)

    def __iter__(self):
        its = [iter(p) for p in self.parts]
        order = np.random.default_rng(self.seed * 1000 + 77 + self.epoch).permutation(np.repeat(np.arange(len(its)), [len(p) for p in self.parts]))
        self.epoch += 1
        for i in order:
            b = next(its[i], None)
            if b is not None:
                yield b
        for it in its:
            yield from it


def make_loader(cache, ids, names, rows_per_batch, dev, **kw):
    ds = FeedBatches(cache, ids, names, rows_per_batch, dev, **kw)
    return DataLoader(ds, batch_size=None, collate_fn=_identity, num_workers=0)


def _identity(x):
    return x


# ---------------------------------------------------------------- метрика

def fast_gauc(y_true, y_pred, group_ids=None, group_indices=None):
    """GAUC как nextrec.basic.metrics.compute_gauc (AUC внутри группы со средними рангами ничьих, вес = размер группы,
    группы с одним классом пропускаются), но векторно: у NextRec цикл sklearn по группам — минуты на 700 тыс. лент."""
    y_true, y_pred = np.asarray(y_true, np.float64).reshape(-1), np.asarray(y_pred, np.float64).reshape(-1)
    if group_indices is not None:
        g = np.empty(len(y_true), np.int64)
        for i, idx in enumerate(group_indices):
            g[idx] = i
    elif group_ids is not None:
        g = np.unique(np.asarray(group_ids).reshape(-1), return_inverse=True)[1]
    else:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_pred))
    order = np.lexsort((y_pred, g))
    gs, ps, pos_ = g[order], y_pred[order], y_true[order] > 0
    n = len(gs)
    i = np.arange(n)
    g_new = np.r_[True, gs[1:] != gs[:-1]]
    run_new = g_new | np.r_[True, ps[1:] != ps[:-1]]
    gid, rid = np.cumsum(g_new) - 1, np.cumsum(run_new) - 1
    run_start = i[run_new]
    run_len = np.diff(np.r_[run_start, n])
    rank = run_start[rid] - i[g_new][gid] + (run_len[rid] + 1) / 2  # средний ранг внутри группы, с 1
    cnt = np.bincount(gid).astype(np.float64)
    npos = np.bincount(gid, pos_.astype(np.float64))
    nneg = cnt - npos
    ok = (npos > 0) & (nneg > 0)
    if not ok.any():
        return 0.0
    auc = (np.bincount(gid, rank * pos_)[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    return float((auc * cnt[ok]).sum() / cnt[ok].sum())
