"""Стенд T: общая часть. Замороженная база — пакет E213 (submission_027, val 0.39077) и его компоненты по строкам.

Код берётся из этого репозитория (pipeline/blend.py, src/lab.py), данные и артефакты — из DATA_ROOT
(корень пакета): data/, runs/, submissions/ не лежат в git.

Кэш базы: DATA_ROOT/runs/bench/base/{val_wa,test_wa,val_pack,test_pack}.parquet + meta.json (строит build_base, ~1 мин).
  val_wa / test_wa   — строки в порядке WA (как blend.wa): сырые скоры 7 членов, zv/zt (среднее z счётчиков H32), target, day
  val_pack / test_pack — строки в порядке пакета (сортировка по feed_id, item_id): Za (cooc), Zc (coret), zb, pk22, pk24, pack,
                         keep_uid0, а для val ещё target, day
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

CODE = Path(__file__).resolve().parents[1]
DROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE / "src")]
from lab import ndcg_per_feed  # noqa: E402

BENCH = DROOT / "runs" / "bench"
BASE = BENCH / "base"
SAMPLE = DROOT / "data" / "raw" / "sample_submission.parquet"
K = ["feed_id", "item_id"]
BASE_VAL = 0.39077  # submission_027, E213
WIN_DELTA = 0.0010  # порог WIN стенда (bench/README.md, «Порог»)
LEDGER = CODE / "bench" / "ledger.tsv"
LEDGER_COLS = ["id", "date", "hypothesis", "bench_val", "delta", "ci_lo", "ci_hi", "per_day", "verdict", "path"]


def blend_module():
    """pipeline/blend.py с путями данных, перенаправленными в DROOT (функции читают глобалы модуля при вызове)."""
    spec = importlib.util.spec_from_file_location("blend_bench", CODE / "pipeline" / "blend.py")
    B = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(B)
    B.ROOT, B.R = DROOT, DROOT / "runs"
    B.R64, B.R118 = B.R / "064_random_train", B.R / "118_full_mix"
    B.FT = {"E068": (B.R64, "FTRlr0.1", "FTR_mean"), "E069": (B.R64, "F47R", "F47R_mean"),
            "E070": (B.R64, "F49R", "F49R_mean"), "FMR": (B.R118, "FMR", "FMR_mean")}
    B.OUT = BASE / "blend_out"
    return B


B = blend_module()
zf, sd_in, starts, zfeed, attach, rd = B.zf, B.sd_in, B.starts, B.zfeed, B.attach, B.rd
ARMS = B.ARMS


class Rows:
    """Строки val с метками: лента (отсортирована), target, день; nd -> NDCG по лентам."""

    def __init__(self, feed, y, day, keep=None):
        self.feed, self.y, self.day = feed, y, day
        st = starts(feed)
        self.st = st
        self.fday = day[st[:-1]]
        self.fkeep = None if keep is None else keep[st[:-1]]

    def nd(self, s, mask=None):
        if mask is None:
            return ndcg_per_feed(self.feed, s, self.y)
        return ndcg_per_feed(self.feed[mask], s[mask], self.y[mask])


# ---------- члены WA ----------
def load_members():
    """Как blend.wa: ключи val (дни 22, 24, порядок WA), сырые скоры 7 членов (val — честная склейка половин), то же для test."""
    day = pl.read_parquet(B.R64 / "val_day.parquet")

    def honest(d, arm):
        parts = []
        for h, dd in (("A", 24), ("B", 22)):
            x = [rd(d / f"{arm}_{h}_s{s}" / "val_pred.parquet") for s in (0, 1)]
            m = x[0].join(x[1].rename({"score": "b"}), on=K).select(*K, ((pl.col("score") + pl.col("b")) / 2).alias("score"))
            parts.append(m.join(day, on="feed_id").filter(pl.col("day") == dd).drop("day"))
        return pl.concat(parts)

    base = pl.read_parquet(DROOT / "data/cache/portal/flat_val.parquet", columns=K)
    base = base.join(day, on="feed_id", how="left", maintain_order="left").filter(pl.col("day").is_in([22, 24])) \
        .sort("feed_id", maintain_order=True).select(K)
    vp = {k: rd(B.R / v / "val_pred.parquet") for k, v in B.BASE.items()} | {k: honest(d, a) for k, (d, a, _) in B.FT.items()}
    tp = {k: rd(B.R / v / "test_pred.parquet") for k, v in B.BASE.items()} | {k: rd(d / tm / "test_pred.parquet") for k, (d, _, tm) in B.FT.items()}
    test = pl.read_parquet(SAMPLE).select(K).sort("feed_id", maintain_order=True)
    jv, jt = base, test
    for k in ARMS:
        jv = jv.join(vp[k].rename({"score": k}), on=K, how="left", maintain_order="left")
        jt = jt.join(tp[k].rename({"score": k}), on=K, how="left", maintain_order="left")
    return jv, jt


def mix(df, arms):
    """Равная z-смесь (код blend.wa.mix): df — ключи + колонки arms."""
    assert df.select(pl.any_horizontal(pl.col(arms).is_null())).to_series().sum() == 0, "пропуски скоров членов"
    z = df.with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / pl.col(c).std(ddof=0).over("feed_id"))
                         .fill_nan(0.0).fill_null(0.0).alias(c) for c in arms])
    return z.select(arms).to_numpy() @ np.full(len(arms), 1.0 / len(arms))


# ---------- построение кэша базы ----------
def build_base():
    t0 = time.time()
    BASE.mkdir(parents=True, exist_ok=True)
    jv, jt = load_members()
    flat = pl.read_parquet(DROOT / "data/cache/portal/flat_val.parquet", columns=[*K, "target"])
    day = pl.read_parquet(B.R64 / "val_day.parquet")
    y = attach(jv, "target", flat)
    dv = jv.join(day, on="feed_id", how="left", maintain_order="left")["day"].to_numpy()
    # H32: среднее z log1p четырёх счётчиков (blend.h32.zmean)
    pv = pl.read_parquet(DROOT / "data/cache/E132/pack_valx.parquet", columns=[*K, *B.H32_CNT])
    pt = pl.read_parquet(DROOT / "data/cache/E132/pack_testx.parquet", columns=[*K, *B.H32_CNT])

    def zmean(keys, pk):
        st_ = starts(keys["feed_id"].to_numpy())
        return np.mean([zfeed(np.log1p(np.maximum(attach(keys, n, pk, 0.0), 0)), st_) for n in B.H32_CNT], axis=0)

    jv = jv.with_columns(pl.Series("zv", zmean(jv.select(K), pv)), pl.Series("target", y), pl.Series("day", dv))
    jt = jt.with_columns(pl.Series("zt", zmean(jt.select(K), pt)))
    jv.write_parquet(BASE / "val_wa.parquet")
    jt.write_parquet(BASE / "test_wa.parquet")
    # порядок пакета и руки cooc / coret
    pv_keys = jv.select(K).with_row_index("wa_i").sort(K)
    pt_keys = jt.select(K).with_row_index("wa_i").sort(K)
    mask_v = pl.read_parquet(DROOT / "data/cache/val_last_mask.parquet", columns=["feed_id", "keep_uid0"])
    mask_t = pl.read_parquet(DROOT / "data/cache/test_last_mask.parquet", columns=["feed_id", "keep_uid0"])
    for keys, split, mk, out in ((pv_keys, "val", mask_v, "val_pack"), (pt_keys, "test", mask_t, "test_pack")):
        kk = keys.select(K)
        df = keys.with_columns(pl.Series("Za", B.cooc_arm(kk, split)), pl.Series("Zc", B.coret_arm(kk, split)))
        df = df.join(mk, on="feed_id", how="left", maintain_order="left").with_columns(pl.col("keep_uid0").fill_null(False))
        df.write_parquet(BASE / f"{out}.parquet")
    base = load_base(check=False)
    r = chain(base)
    ref_v = pl.read_parquet(DROOT / "runs/final/pack_val.parquet")
    ref_t = pl.read_parquet(DROOT / "runs/final/pack_test.parquet")
    sub27 = pl.read_parquet(DROOT / "submissions/final_027_pack.parquet")  # файл, который пишет pipeline/blend.py
    vk = base["vp"].select(K).with_columns(pl.Series("s", r["pack_val"]))
    tk = base["tp"].select(K).with_columns(pl.Series("s", r["pack_test"]))
    chk = {"val_vs_runs_final": float(vk.join(ref_v, on=K).select((pl.col("s") - pl.col("score")).abs().max()).item()),
           "test_vs_runs_final": float(tk.join(ref_t, on=K).select((pl.col("s") - pl.col("score").cast(pl.Float64)).abs().max()).item()),
           "test_vs_submission_027": float(tk.join(sub27, on=K).select((pl.col("s") - pl.col("score").cast(pl.Float64)).abs().max()).item())}
    # pk22 / pk24 / zb кэшируются, чтобы eval не пересчитывал цепочку
    for name, cols in (("val_pack", {"zb": r["zb"], "pk22": r["pk"][22], "pk24": r["pk"][24], "pkJ": r["pkJ"], "pack": r["pack_val"]}),
                       ("test_pack", {"pack": r["pack_test"]})):
        df = pl.read_parquet(BASE / f"{name}.parquet")
        if name == "val_pack":
            wi = df["wa_i"].to_numpy()
            df = df.with_columns(pl.Series("target", jv["target"].to_numpy()[wi]), pl.Series("day", jv["day"].to_numpy()[wi]))
        df.with_columns([pl.Series(k, v) for k, v in cols.items()]).write_parquet(BASE / f"{name}.parquet")
    meta = {"built": time.strftime("%Y-%m-%d %H:%M"), "sec": round(time.time() - t0), "weights": r["W"], "val": r["val"], "check": chk}
    (BASE / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return meta


def load_base(check=True):
    """Кэш базы как numpy/polars (строится при первом вызове)."""
    if not (BASE / "meta.json").exists() and check:
        build_base()
    vw, tw = pl.read_parquet(BASE / "val_wa.parquet"), pl.read_parquet(BASE / "test_wa.parquet")
    vp, tp = pl.read_parquet(BASE / "val_pack.parquet"), pl.read_parquet(BASE / "test_pack.parquet")
    return {"vw": vw, "tw": tw, "vp": vp, "tp": tp}


# ---------- цепочка WA -> H32 -> пакет (blend.h32 + blend.pack на кэшированных компонентах) ----------
def chain(base, members_val=None, members_test=None, arms=None):
    """members_*: polars-таблицы ключей порядка WA с колонками arms (по умолчанию — исходные 7 членов)."""
    arms = arms or ARMS
    vw, tw, vp, tp = base["vw"], base["tw"], base["vp"], base["tp"]
    mv = members_val if members_val is not None else vw
    mt = members_test if members_test is not None else tw
    sv = mix(mv.select(*K, *arms), arms)
    st = mix(mt.select(*K, *arms), arms).astype(np.float32).astype(np.float64)
    # H32: вес для дня d выбран на другом дне, для test — по обоим дням
    V0 = Rows(vw["feed_id"].to_numpy(), vw["target"].to_numpy(), vw["day"].to_numpy())
    zv, zt = vw["zv"].to_numpy(), tw["zt"].to_numpy()
    sd = sd_in(sv, V0.feed)
    cur = {d: {w: float(V0.nd(sv + w * sd * zv, V0.day == d).mean()) for w in B.WG_H32} for d in (22, 24)}
    h32v = sv.copy()
    for d, o in ((22, 24), (24, 22)):
        w = max(B.WG_H32, key=lambda k: cur[o][k])
        h32v[V0.day == d] = sv[V0.day == d] + w * sd * zv[V0.day == d]
    wo = float(max(B.WG_H32, key=lambda k: cur[22][k] + cur[24][k]))
    ft_wa = tw["feed_id"].to_numpy()
    h32t = (st + wo * sd_in(st, ft_wa) * zt).astype(np.float32).astype(np.float64)
    # пакет: z(H32) + w1·cooc + w2·coret, кросс-фит по дням, test — среднее весов
    wi_v, wi_t = vp["wa_i"].to_numpy(), tp["wa_i"].to_numpy()
    V = Rows(vp["feed_id"].to_numpy(), vp["target"].to_numpy() if "target" in vp.columns else vw["target"].to_numpy()[wi_v],
             vp["day"].to_numpy() if "day" in vp.columns else vw["day"].to_numpy()[wi_v])
    zb = zf(h32v[wi_v], V.feed)
    Za, Zc = vp["Za"].to_numpy(), vp["Zc"].to_numpy()
    grid = [(w1, w2) for w1 in B.WG_COOC for w2 in B.WG_CORET]
    tab = np.array([V.nd(zb + w1 * Za + w2 * Zc) for w1, w2 in grid])
    i22, i24 = int(np.argmax(tab[:, V.fday == 22].mean(1))), int(np.argmax(tab[:, V.fday == 24].mean(1)))
    pk = {d: zb + grid[i][0] * Za + grid[i][1] * Zc for d, i in ((22, i22), (24, i24))}
    val_pack = np.where(V.day == 24, pk[22], pk[24])
    jw = ((grid[i22][0] + grid[i24][0]) / 2, (grid[i22][1] + grid[i24][1]) / 2)
    ftp = tp["feed_id"].to_numpy()
    test_pack = (zf(h32t[wi_t], ftp) + jw[0] * tp["Za"].to_numpy() + jw[1] * tp["Zc"].to_numpy()).astype(np.float32).astype(np.float64)
    nd = V.nd(val_pack)
    W = {"h32_w_test": wo, "pack_fit22": grid[i22], "pack_fit24": grid[i24], "pack_w_test": jw}
    return {"wa_val": sv, "wa_test": st, "h32_val": h32v, "h32_test": h32t, "zb": zb, "pk": pk, "pkJ": zb + jw[0] * Za + jw[1] * Zc,
            "pack_val": val_pack, "pack_test": test_pack, "W": W,
            "val": {"val_ndcg": float(nd.mean()), "day22": float(nd[V.fday == 22].mean()), "day24": float(nd[V.fday == 24].mean())}}


def chain_fixed(base, members_val=None, members_test=None, arms=None):
    """Как chain, но веса H32 и пакета не подбираются заново, а берутся из базы (meta.json: веса пакета E213).
    Val: H32 w = h32_w_test на обоих днях, строки дня 24 — веса pack_fit22, дня 22 — pack_fit24 (как у базы);
    test: h32_w_test и pack_w_test. На исходных членах воспроизводит базу 0.39077 бит в бит.
    Вторая (низкошумная) оценка замены члена: адаптивная цепочка заново выбирает веса на каждом дне и добавляет
    шум ~0.0005 и смещение ~−0.0008 даже при равноценной замене (W5_pairswap)."""
    arms = arms or ARMS
    W = json.loads((BASE / "meta.json").read_text(encoding="utf-8"))["weights"]
    wh, f22, f24, jw = W["h32_w_test"], W["pack_fit22"], W["pack_fit24"], W["pack_w_test"]
    vw, tw, vp, tp = base["vw"], base["tw"], base["vp"], base["tp"]
    mv = members_val if members_val is not None else vw
    mt = members_test if members_test is not None else tw
    sv = mix(mv.select(*K, *arms), arms)
    st = mix(mt.select(*K, *arms), arms).astype(np.float32).astype(np.float64)
    fv, ft_wa = vw["feed_id"].to_numpy(), tw["feed_id"].to_numpy()
    h32v = sv + wh * sd_in(sv, fv) * vw["zv"].to_numpy()
    h32t = (st + wh * sd_in(st, ft_wa) * tw["zt"].to_numpy()).astype(np.float32).astype(np.float64)
    wi_v, wi_t = vp["wa_i"].to_numpy(), tp["wa_i"].to_numpy()
    V = Rows(vp["feed_id"].to_numpy(), vp["target"].to_numpy(), vp["day"].to_numpy())
    zb = zf(h32v[wi_v], V.feed)
    Za, Zc = vp["Za"].to_numpy(), vp["Zc"].to_numpy()
    pk = {22: zb + f22[0] * Za + f22[1] * Zc, 24: zb + f24[0] * Za + f24[1] * Zc}
    val_pack = np.where(V.day == 24, pk[22], pk[24])
    ftp = tp["feed_id"].to_numpy()
    test_pack = (zf(h32t[wi_t], ftp) + jw[0] * tp["Za"].to_numpy() + jw[1] * tp["Zc"].to_numpy()).astype(np.float32).astype(np.float64)
    nd = V.nd(val_pack)
    return {"pk": pk, "pkJ": zb + jw[0] * Za + jw[1] * Zc, "pack_val": val_pack, "pack_test": test_pack,
            "W": {"fixed": True, "h32_w": wh, "pack_fit22": f22, "pack_fit24": f24, "pack_w_test": jw},
            "val": {"val_ndcg": float(nd.mean()), "day22": float(nd[V.fday == 22].mean()), "day24": float(nd[V.fday == 24].mean())}}


# ---------- статистика ----------
def boot_ci(d, n=2000, seed=0):
    """Парный бутстреп по лентам: d — разность NDCG лент. Возвращает (sd, lo, hi)."""
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(0, n, 250):
        idx = rng.integers(0, len(d), (min(250, n - i), len(d)))
        means[i:i + len(idx)] = d[idx].mean(1)
    return float(means.std()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def ledger_append(row):
    new = not LEDGER.exists()
    with LEDGER.open("a", encoding="utf-8") as fh:
        if new:
            fh.write("\t".join(LEDGER_COLS) + "\n")
        fh.write("\t".join(str(row.get(c, "")).replace("\t", " ").replace("\n", " ") for c in LEDGER_COLS) + "\n")
