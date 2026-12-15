"""Финальная смесь: от предсказаний 7 полных моделей до сабмитов 026, 027 и 028.

Повторяет без исследовательских сравнений код E124 (WA), E132_lin (H32), E213_eval --joint a (пакет), E218 (эхо f5 поверх
пакета) и E140_test (эхо f5 поверх H32). Всё, что подгоняется на val, подгоняется кросс-фитом по дням (22.09 <-> 24.09);
вес для test — среднее двух весов дней (или выбор по обоим дням, как в оригинале шага).

Входы (их строят шаги pipeline/run_all.sh):
  runs/046_full/full_mean, runs/047_full_pair/fullpair8_mean, runs/048_profile/fullk1pair_mean      базы E046, E047, E049
  runs/064_random_train/{FTRlr0.1,F47R,F49R}_{A,B}_s{0,1} и {FTR,F47R,F49R}_mean                   дообучения E068, E069, E070
  runs/118_full_mix/FMR_{A,B}_s{0,1}, FMR_mean                                                       дообучение FMR (E118)
  runs/064_random_train/val_day.parquet                                                              день ленты val
  data/cache/portal/flat_val.parquet                                                                 target, category_id
  data/raw/sample_submission.parquet                                                                 строки test
  data/cache/E132/pack_{valx,testx}.parquet                                                          счётчики H32
  runs/213_cooc2/a_{val,test}_{all,ev1}.parquet                                                      таблица совместных появлений
  data/cache/E179/feat_{val,test}.parquet                                                            ко-ретривал (cr_n)
  data/cache/E140/f5_{val,test}.parquet                                                              эхо f5 (dn, gn)

Выход: runs/final/{wa,h32,pack,grey_pack,grey_h32}_{val,test}.parquet, runs/final/weights.json,
       с --submit ещё submissions/final_{027_pack,028_grey_pack,026_grey_h32}.parquet.
  python -I pipeline/blend.py [--check] [--submit]
--check сверяет результат с исходными артефактами исследования (runs/124_wide_blend, runs/132_others, runs/213_cooc2,
runs/218_grey_pack, runs/140_f5_drift и submissions/submission_02{6,7,8}.parquet).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]
from lab import ndcg_per_feed  # noqa: E402
from common import check_submission  # noqa: E402

R = ROOT / "runs"
R64, R118 = R / "064_random_train", R / "118_full_mix"
OUT = R / "final"
K = ["feed_id", "item_id"]

# члены WA: базы (val целиком, в обучении не участвует) и дообучения (честная склейка половин)
BASE = {"E046": "046_full/full_mean", "E047": "047_full_pair/fullpair8_mean", "E049": "048_profile/fullk1pair_mean"}
FT = {"E068": (R64, "FTRlr0.1", "FTR_mean"), "E069": (R64, "F47R", "F47R_mean"),
      "E070": (R64, "F49R", "F49R_mean"), "FMR": (R118, "FMR", "FMR_mean")}
ARMS = list(BASE) + list(FT)

H32_CNT = ["o_users", "o_src1", "o_typ1", "o_nev"]            # счётчики «сколько других держат объявление в истории»
WG_H32 = np.array([0, 0.03, 0.06, 0.09, 0.12, 0.18, 0.25])
VARS6 = [("all", "cmax"), ("all", "csum"), ("all", "pmax"), ("ev1", "cmax"), ("ev1", "csum"), ("ev1", "pmax")]
WG_COOC = np.array([0.0, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15])
WG_CORET = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
WG_ECHO = np.array([0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.18])


# ---------- общие функции ----------
def starts(feed):
    return np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)]


def zf(s, feed):
    """z внутри ленты (ddof 0); пропуск -> среднее ленты по известным; постоянная лента -> 0."""
    st = starts(feed)
    fi = np.repeat(np.arange(len(st) - 1), np.diff(st))
    n = np.diff(st).astype(float)
    s = np.asarray(s, np.float64).copy()
    nan = ~np.isfinite(s)
    k = np.bincount(fi, ~nan, len(n))
    m = np.bincount(fi, np.where(nan, 0, s), len(n)) / np.maximum(k, 1)
    s[nan] = m[fi[nan]]
    mu = np.bincount(fi, s, len(n)) / n
    r = s - mu[fi]
    sd = np.sqrt(np.bincount(fi, r * r, len(n)) / n)
    return np.where(sd[fi] > 1e-12, r / np.maximum(sd[fi], 1e-12), 0.0)


def sd_in(s, feed):
    """Разброс скора внутри лент (одно число на весь сплит): масштаб руки."""
    st = starts(feed)
    return float(np.std(s - np.repeat(np.add.reduceat(s, st[:-1]) / np.diff(st), np.diff(st))))


def rd(p):
    return pl.read_parquet(p).select(*K, pl.col("score").cast(pl.Float64))


def attach(base, col, df, fill=None):
    """Колонка col из df в порядке строк base (left join с сохранением порядка, дубли пар — первая строка)."""
    j = base.select(K).join(df.select(*K, col).unique(K, keep="first"), on=K, how="left", maintain_order="left")
    assert j.height == base.height
    x = j[col]
    return (x.fill_null(fill) if fill is not None else x.fill_null(np.nan)).cast(pl.Float64).to_numpy()


def write(df_keys, score, name):
    df = df_keys.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).with_columns(pl.Series("score", score))
    df.write_parquet(OUT / name)
    return df


class Val:
    """Строки val (дни 22 и 24), отсортированные по ленте; метки и день."""
    def __init__(self, keys):
        flat = pl.read_parquet(ROOT / "data/cache/portal/flat_val.parquet", columns=[*K, "target"])
        day = pl.read_parquet(R64 / "val_day.parquet")
        self.keys = keys
        self.feed = keys["feed_id"].to_numpy()
        self.y = attach(keys, "target", flat)
        self.day = keys.join(day, on="feed_id", how="left", maintain_order="left")["day"].to_numpy()
        self.fday = self.day[starts(self.feed)[:-1]]

    def nd(self, s, mask=None):
        if mask is None:
            return ndcg_per_feed(self.feed, s, self.y)
        return ndcg_per_feed(self.feed[mask], s[mask], self.y[mask])


# ---------- шаг 4: WA ----------
def wa():
    """Равная z-смесь 7 полных моделей. Val дообучений — честная склейка: половина A (отбор лент по 22.09) оценивается
    на 24.09, половина B — на 22.09; среднее двух seed половины."""
    day = pl.read_parquet(R64 / "val_day.parquet")

    def honest(d, arm):
        parts = []
        for h, dd in (("A", 24), ("B", 22)):
            x = [rd(d / f"{arm}_{h}_s{s}" / "val_pred.parquet") for s in (0, 1)]
            m = x[0].join(x[1].rename({"score": "b"}), on=K).select(*K, ((pl.col("score") + pl.col("b")) / 2).alias("score"))
            parts.append(m.join(day, on="feed_id").filter(pl.col("day") == dd).drop("day"))
        return pl.concat(parts)

    base = pl.read_parquet(ROOT / "data/cache/portal/flat_val.parquet", columns=K)
    base = base.join(day, on="feed_id", how="left", maintain_order="left").filter(pl.col("day").is_in([22, 24])) \
        .sort("feed_id", maintain_order=True).select(K)
    vp = {k: rd(R / v / "val_pred.parquet") for k, v in BASE.items()} | {k: honest(d, a) for k, (d, a, _) in FT.items()}
    tp = {k: rd(R / v / "test_pred.parquet") for k, v in BASE.items()} | {k: rd(d / tm / "test_pred.parquet") for k, (d, _, tm) in FT.items()}
    test = pl.read_parquet(ROOT / "data/raw/sample_submission.parquet").select(K).sort("feed_id", maintain_order=True)

    def mix(keys, preds):
        df = keys
        for k, p in preds.items():
            df = df.join(p.rename({"score": k}), on=K, how="left", maintain_order="left")
        assert df.select(pl.any_horizontal(pl.col(ARMS).is_null())).to_series().sum() == 0, "пропуски скоров"
        z = df.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / pl.col(c).std(ddof=0).over("feed_id"))
                             .fill_nan(0.0).fill_null(0.0).alias(c) for c in ARMS])
        return z.select(ARMS).to_numpy() @ np.full(len(ARMS), 1.0 / len(ARMS))

    sv, stt = mix(base, vp), mix(test, tp)
    write(base, sv, "wa_val.parquet")
    write(test, stt.astype(np.float32), "wa_test.parquet")
    return base, sv, test, stt.astype(np.float32).astype(np.float64)


# ---------- шаг 5: H32 ----------
def h32(vkeys, sv, tkeys, st, V, W):
    """WA + w·sd·zmean, zmean — среднее z от log1p четырёх счётчиков по пулу историй val ∪ test (пакет *x)."""
    pv = pl.read_parquet(ROOT / "data/cache/E132/pack_valx.parquet", columns=[*K, *H32_CNT])
    pt = pl.read_parquet(ROOT / "data/cache/E132/pack_testx.parquet", columns=[*K, *H32_CNT])
    stv, stt = starts(V.feed), starts(tkeys["feed_id"].to_numpy())

    def zmean(keys, pk, st_):
        from_ = [np.log1p(np.maximum(attach(keys, n, pk, 0.0), 0)) for n in H32_CNT]
        return np.mean([zfeed(g, st_) for g in from_], axis=0)

    zv, zt = zmean(vkeys, pv, stv), zmean(tkeys, pt, stt)
    sd = sd_in(sv, V.feed)
    cur = {d: {w: float(V.nd(sv + w * sd * zv, V.day == d).mean()) for w in WG_H32} for d in (22, 24)}
    s2 = sv.copy()
    for d, o in ((22, 24), (24, 22)):                     # вес для дня d выбран на другом дне o
        w = max(WG_H32, key=lambda k: cur[o][k])
        s2[V.day == d] = sv[V.day == d] + w * sd * zv[V.day == d]
    wo = float(max(WG_H32, key=lambda k: cur[22][k] + cur[24][k]))   # test: выбор по обоим дням
    sct = (st + wo * sd_in(st, tkeys["feed_id"].to_numpy()) * zt).astype(np.float32)
    W["h32"] = {"w_test": wo, "curve22": cur[22], "curve24": cur[24]}
    write(vkeys, s2, "h32_val.parquet")
    write(tkeys, sct, "h32_test.parquet")
    return s2, sct.astype(np.float64)


def zfeed(g, st):
    """z внутри ленты без обработки пропусков (как EV.zfeed в E102_eval)."""
    fid = np.repeat(np.arange(len(st) - 1), np.diff(st))
    n = np.diff(st)[fid]
    m = np.bincount(fid, g)[fid] / n
    v = np.bincount(fid, (g - m) ** 2)[fid] / n
    return np.where(v > 1e-12, (g - m) / np.sqrt(np.maximum(v, 1e-12)), 0.0)


# ---------- шаг 7: пакет E213 (027) и эхо f5 (028, 026) ----------
def cooc_arm(keys, split):
    """Среднее z шести скоров таблицы совместных появлений (вариант а: все истории train)."""
    feed = keys["feed_id"].to_numpy()
    zs = []
    for tbl, col in VARS6:
        t = pl.read_parquet(R / "213_cooc2" / f"a_{split}_{tbl}.parquet", columns=[*K, col])
        zs.append(zf(attach(keys, col, t), feed))
    return np.mean(zs, axis=0)


def coret_arm(keys, split):
    """z(log1p(cr_n)) — число пользователей train, у которых h в свежей истории, а кандидат среди кандидатов (E179)."""
    t = pl.read_parquet(ROOT / f"data/cache/E179/feat_{split}.parquet", columns=[*K, "cr_n"])
    cr = np.log1p(np.clip(attach(keys, "cr_n", t, 0.0), 0, None))
    return zf(cr, keys["feed_id"].to_numpy())


def echo_x(keys, split, gap):
    """1, если f5 объявления при следующем показе другому пользователю (пул val ∪ test) выше своего; gap — предел интервала, ч."""
    f = pl.read_parquet(ROOT / f"data/cache/E140/f5_{split}.parquet", columns=[*K, "dn", "gn"])
    assert f.select(pl.struct(*K).is_unique().all()).item()
    dn = np.nan_to_num(attach(keys, "dn", f), nan=0.0)
    gn = np.nan_to_num(attach(keys, "gn", f), nan=1e9)
    return ((dn > 0) & (gn < gap)).astype(np.float64)


def pack(h32v, h32t, vkeys, tkeys, W):
    # строки val базы пакета: H32 val, отсортированный по (лента, объявление)
    bv = vkeys.with_columns(pl.Series("s", h32v)).sort(K)
    V = Val(bv.select(K))
    zb = zf(bv["s"].to_numpy(), V.feed)
    Za, Zc = cooc_arm(V.keys, "val"), coret_arm(V.keys, "val")
    grid = [(w1, w2) for w1 in WG_COOC for w2 in WG_CORET]
    tab = np.array([V.nd(zb + w1 * Za + w2 * Zc) for w1, w2 in grid])
    i22, i24 = int(np.argmax(tab[:, V.fday == 22].mean(1))), int(np.argmax(tab[:, V.fday == 24].mean(1)))
    pk = {d: zb + grid[i][0] * Za + grid[i][1] * Zc for d, i in ((22, i22), (24, i24))}
    val_pack = np.where(V.day == 24, pk[22], pk[24])        # подгонка на одном дне, применение к другому
    jw = ((grid[i22][0] + grid[i24][0]) / 2, (grid[i22][1] + grid[i24][1]) / 2)
    W["pack"] = {"w_fit22": grid[i22], "w_fit24": grid[i24], "w_test": jw}

    bt = tkeys.with_columns(pl.Series("s", h32t)).sort(K)
    ft = bt["feed_id"].to_numpy()
    test_pack = (zf(bt["s"].to_numpy(), ft) + jw[0] * cooc_arm(bt.select(K), "test") + jw[1] * coret_arm(bt.select(K), "test")).astype(np.float32)
    write(V.keys, val_pack, "pack_val.parquet")
    write(bt, test_pack, "pack_test.parquet")

    # 028: эхо поверх пакета; на val — прокси < 72 ч (как 97% покрытия test), вес подгоняется на дне пакета
    ze = zf(echo_x(V.keys, "val", 72.0), V.feed)
    wsel, val_grey = {}, np.empty(len(V.feed))
    for d, o in ((22, 24), (24, 22)):
        sd = sd_in(pk[d], V.feed)
        t = np.array([V.nd(pk[d] + w * sd * ze, V.day == d).mean() for w in WG_ECHO])
        wsel[d] = float(WG_ECHO[int(np.argmax(t))])
        val_grey[V.day == o] = (pk[d] + wsel[d] * sd * ze)[V.day == o]
    we = (wsel[22] + wsel[24]) / 2
    stp = test_pack.astype(np.float64)
    test_grey = (stp + we * sd_in(stp, ft) * zf(echo_x(bt.select(K), "test", 1e18), ft)).astype(np.float32)
    W["grey_pack"] = {"w_fit22": wsel[22], "w_fit24": wsel[24], "w_test": we}
    write(V.keys, val_grey, "grey_pack_val.parquet")
    write(bt, test_grey, "grey_pack_test.parquet")
    return V, zb, val_pack, val_grey


def grey_h32(h32v, h32t, vkeys, tkeys, V0, W):
    """026: эхо поверх H32, вес выбирается по обоим дням на прокси < 72 ч (в исследовании получилось 0.09)."""
    stv = starts(V0.feed)
    x72 = echo_x(vkeys, "val", 72.0)
    sd = sd_in(h32v, V0.feed)
    z = zfeed(x72, stv)
    cur = {d: {w: float(V0.nd(h32v + w * sd * z, V0.day == d).mean()) for w in WG_ECHO} for d in (22, 24)}
    s2 = h32v.copy()
    for d, o in ((22, 24), (24, 22)):
        w = max(WG_ECHO, key=lambda k: cur[o][k])
        s2[V0.day == d] = h32v[V0.day == d] + w * sd * z[V0.day == d]
    wo = float(max(WG_ECHO, key=lambda k: cur[22][k] + cur[24][k]))
    ft = tkeys["feed_id"].to_numpy()
    xt = echo_x(tkeys, "test", 1e9)
    sc = (h32t + wo * sd_in(h32t, ft) * zfeed(xt, starts(ft))).astype(np.float32)
    W["grey_h32"] = {"w_test": wo}
    write(vkeys, s2, "grey_h32_val.parquet")
    write(tkeys, sc, "grey_h32_test.parquet")
    return s2


def report(V, name, s):
    nd = V.nd(s)
    return {"val_ndcg": round(float(nd.mean()), 5), "day22": round(float(nd[V.fday == 22].mean()), 5),
            "day24": round(float(nd[V.fday == 24].mean()), 5)}


def check():
    """Сравнение с артефактами исследования: максимум |разности| скоров по совпадающим строкам."""
    pairs = [("wa_val", "124_wide_blend/WA_all/val_pred"), ("wa_test", "124_wide_blend/WA_all/test_pred"),
             ("h32_val", "132_others/val_pred"), ("h32_test", "132_others/test_pred"),
             ("pack_val", "213_cooc2/val_pred"), ("pack_test", "213_cooc2/test_pred"),
             ("grey_pack_val", "218_grey_pack/val_pred"), ("grey_pack_test", "218_grey_pack/test_pred"),
             ("grey_h32_test", "140_f5_drift/test_pred"),
             ("pack_test", "../submissions/submission_027"), ("grey_pack_test", "../submissions/submission_028"),
             ("grey_h32_test", "../submissions/submission_026")]
    out = {}
    for a, b in pairs:
        pb = R / f"{b}.parquet"
        if not pb.exists():
            out[f"{a}~{b}"] = "нет файла"
            continue
        x = rd(OUT / f"{a}.parquet").join(rd(pb).rename({"score": "ref"}), on=K, how="inner")
        out[f"{a}~{b}"] = {"rows": x.height, "max_abs": float((x["score"] - x["ref"]).abs().max())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    W = {}
    vkeys, sv, tkeys, st = wa()
    V0 = Val(vkeys)
    h32v, h32t = h32(vkeys, sv, tkeys, st, V0, W)
    V, zb, val_pack, val_grey = pack(h32v, h32t, vkeys, tkeys, W)
    val_g26 = grey_h32(h32v, h32t, vkeys, tkeys, V0, W)
    W["val"] = {"WA": report(V0, "wa", sv), "WA+H32": report(V0, "h32", h32v), "pack (027)": report(V, "pack", val_pack),
                "grey pack (028)": report(V, "grey", val_grey), "grey H32 (026)": report(V0, "g26", val_g26)}
    if args.check:
        W["check"] = check()
    if args.submit:
        sub_dir = ROOT / "submissions"
        sub_dir.mkdir(exist_ok=True)
        for src, dst in (("pack_test", "final_027_pack"), ("grey_pack_test", "final_028_grey_pack"), ("grey_h32_test", "final_026_grey_h32")):
            df = pl.read_parquet(OUT / f"{src}.parquet")
            check_submission(df)
            df.write_parquet(sub_dir / f"{dst}.parquet")
    (OUT / "weights.json").write_text(json.dumps(W, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: W[k] for k in W if k != "h32"} | {"h32_w_test": W["h32"]["w_test"]}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
