"""GF2_e047 LB probes: honest (027 chain) / grey (040 formula) test scores of a pre-registered package variant.
Extension of experiments/W18_gfam/code/build_probe.py (never writes into submissions/). Member sets = readout.SETS:
  --set nnls : G set (041 set with E047 <- G47B, E069 <- G47FT), NNLS member weights cross-fitted by day, TEST = mean of the
               two day fits (variant (i));   --set eq : same columns, equal weights (variant (ii))
honest: h32 = f32(wa + 0.06 sd_in(wa) zt) -> pack = f32(z(h32) + 0.05 cooc + 0.015 coret)
grey  : h32 wh 0.10 -> pack -> f32(pack + 0.07 sd_in(pack) z(echo f5))   (= 040 formula)
Asserted controls (test, max|Δ| = 0): (a) 7 original members equal == submission_027 / 040; (b) the same with the two G-E047
members present at weight 0 == submission_027 / 040; (c) rebuild identity: the 041 set through the same NNLS code ==
submission_041 (honest) / submission_042 (grey); val path == cached base pack; honest val == runs/GF2_e047/report.json.
  python -I experiments/GF2_e047/code/build_probe.py --set nnls --variant honest --out runs/GF2_e047/probe_honest
"""
import argparse
import hashlib
import json
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
sys.path.insert(0, str(CODE / "bench"))
sys.path.insert(0, str(HERE))
import core  # noqa: E402
from core import K, Rows, zf, sd_in, boot_ci  # noqa: E402
from common import check_submission  # noqa: E402
import readout as RO  # noqa: E402

B, D = core.B, core.DROOT
PKG = RO.PKG
PACK_W = {"h32_w_test": 0.06, "pack_fit22": [0.05, 0.02], "pack_fit24": [0.05, 0.01], "pack_w_test": [0.05, 0.015]}
VARIANTS = {"honest": {"wh": 0.06, "we": None, "ref": "027", "ref041": "041"}, "grey": {"wh": 0.10, "we": 0.07, "ref": "040", "ref041": "042"}}


# repro_096: REPRO_NO_CONTROLS=1 — пересчёт с нуля: сверки с прежними сабмитами (027 / 040 / 041 / 042) и с отчётом readout
# не обязательны (переобученные сети не совпадают бит в бит); отсутствующий файл сверки даёт nan. По умолчанию — как было.
STRICT = os.environ.get("REPRO_NO_CONTROLS") != "1"


def maxdiff(keys, s, ref_path):
    if not STRICT and not Path(ref_path).exists():
        return float("nan")
    ref = pl.read_parquet(ref_path).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").cast(pl.Float64))
    j = keys.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).join(ref, on=K, how="left", maintain_order="left")
    assert j["score"].null_count() == 0 and j.height == ref.height
    return float(np.abs(s.astype(np.float64) - j["score"].to_numpy()).max())


def summ(V, s, ref_nd):
    nd = V.nd(s)
    d = nd - ref_nd
    sd, lo, hi = boot_ci(d)
    return {"val": float(nd.mean()), "day22": float(nd[V.fday == 22].mean()), "day24": float(nd[V.fday == 24].mean()),
            "delta": float(d.mean()), "boot_sd": sd, "ci": [lo, hi],
            "delta_day22": float(d[V.fday == 22].mean()), "delta_day24": float(d[V.fday == 24].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["eq", "nnls"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cfg = VARIANTS[a.variant]
    wh, we = cfg["wh"], cfg["we"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = core.load_base()  # при первом вызове строит кэш базы runs/bench/base
    # repro_096: веса совместных появлений и ко-ретривала — постоянные формулы пакета 046 (те, с которыми собран отправленный
    # файл), как и веса H32 и эха в VARIANTS. PACK_W=refit берёт их из meta.json базы, подобранные заново на пересчитанных сетях.
    if os.environ.get("PACK_W") == "refit":
        W = json.loads((core.BASE / "meta.json").read_text(encoding="utf-8"))["weights"]
        assert W["h32_w_test"] == 0.06
    else:
        W = PACK_W
    f22, f24, jw = W["pack_fit22"], W["pack_fit24"], W["pack_w_test"]
    vw, tw, vp, tp = base["vw"], base["tw"], base["vp"], base["tp"]
    mv, mt = RO.load_members(vw, tw, RO.GMEM)
    fv, ftw = vw["feed_id"].to_numpy(), tw["feed_id"].to_numpy()
    zv, zt = vw["zv"].to_numpy(), tw["zt"].to_numpy()
    wi_v, wi_t = vp["wa_i"].to_numpy(), tp["wa_i"].to_numpy()
    V = Rows(vp["feed_id"].to_numpy(), vp["target"].to_numpy(), vp["day"].to_numpy(), vp["keep_uid0"].to_numpy())
    Za, Zc, Zat, Zct = vp["Za"].to_numpy(), vp["Zc"].to_numpy(), tp["Za"].to_numpy(), tp["Zc"].to_numpy()
    fpt = tp["feed_id"].to_numpy()
    dayw = vw["day"].to_numpy()
    y_all = vw["target"].to_numpy()
    tk = tp.select(K)
    keys_t = tk.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    if we is not None:
        ze_t = zf(B.echo_x(tk, "test", 1e18), fpt)
        ze_v = zf(B.echo_x(vp.select(K), "val", 72.0), V.feed)

    def zs(cols):
        return RO.zcols(mv, cols), RO.zcols(mt, cols)

    def weights(kind, Zv, n):
        if kind == "eq":
            w = np.full(n, 1 / n)
            return {22: w, 24: w}
        return RO.nnls_w(Zv, y_all, fv, dayw)

    def val_score(Zv, w22, w24, wh_):
        sv = np.where(dayw == 22, Zv @ w24, Zv @ w22)
        zb = zf((sv + wh_ * sd_in(sv, fv) * zv)[wi_v], V.feed)
        pk = {22: zb + f22[0] * Za + f22[1] * Zc, 24: zb + f24[0] * Za + f24[1] * Zc}
        pko = np.where(V.day == 24, pk[22], pk[24])
        if we is None:
            return pko, None
        sdo = np.where(V.day == 24, sd_in(pk[22], V.feed), sd_in(pk[24], V.feed))
        return pko, pko + we * sdo * ze_v

    def test_score(Zt, w):
        st = (Zt @ w).astype(np.float32).astype(np.float64)
        h = (st + wh * sd_in(st, ftw) * zt).astype(np.float32).astype(np.float64)
        pt = (zf(h[wi_t], fpt) + jw[0] * Zat + jw[1] * Zct).astype(np.float32).astype(np.float64)
        if we is None:
            return pt.astype(np.float32)
        return (pt + we * sd_in(pt, fpt) * ze_t).astype(np.float32)

    chk = {}
    base_nd = V.nd(vp["pack"].to_numpy())
    # (a) 7 original members, equal
    Zv7, Zt7 = zs(PKG)
    w7 = np.full(7, 1 / 7)
    pk7, _ = val_score(Zv7, w7, w7, 0.06)
    chk["val_7equal_wh006_vs_cached_base_pack"] = float(np.abs(pk7 - vp["pack"].to_numpy()).max())
    chk[f"test_7equal_vs_submission_{cfg['ref']}"] = maxdiff(tk, test_score(Zt7, w7), D / f"submissions/submission_{cfg['ref']}.parquet")
    # (b) G-E047 members present with weight 0
    Zv9, Zt9 = zs(PKG + ["G47B", "G47FT"])
    w9 = np.r_[w7, 0.0, 0.0]
    chk[f"test_G47weight0_vs_submission_{cfg['ref']}"] = maxdiff(tk, test_score(Zt9, w9), D / f"submissions/submission_{cfg['ref']}.parquet")
    # (c) rebuild identity: the 041 set, NNLS cross-fit, test = mean of day fits
    Zv41, Zt41 = zs(RO.SETS["041"])
    w41 = weights("nnls", Zv41, len(RO.SETS["041"]))
    chk[f"test_041set_nnls_vs_submission_{cfg['ref041']}"] = maxdiff(tk, test_score(Zt41, (w41[22] + w41[24]) / 2),
                                                                      D / f"submissions/submission_{cfg['ref041']}.parquet")
    print("controls", chk, flush=True)
    assert not STRICT or chk["val_7equal_wh006_vs_cached_base_pack"] < 1e-9, chk
    assert not STRICT or all(v == 0.0 for k, v in chk.items() if k.startswith("test_")), chk

    cols = RO.SETS["G"]
    Zv, Zt = zs(cols)
    wd = weights(a.set, Zv, len(cols))
    wt = (wd[22] + wd[24]) / 2
    pk_h, _ = val_score(Zv, wd[22], wd[24], 0.06)
    honest = summ(V, pk_h, base_nd)
    pk41, _ = val_score(Zv41, w41[22], w41[24], 0.06)
    honest_vs_041 = summ(V, pk_h, V.nd(pk41))
    if STRICT or (RO.OUT / "report.json").exists():
        rep_ro = json.loads((RO.OUT / "report.json").read_text(encoding="utf-8"))[f"{a.set}_G"]
        chk["honest_val_vs_readout"] = abs(honest["val"] - rep_ro["val"])
        assert not STRICT or chk["honest_val_vs_readout"] < 1e-12, (honest["val"], rep_ro["val"])
    else:
        rep_ro = {"pass": None}
    res = {"set": a.set, "variant": a.variant, "cols": cols, "members": {k: str(v) for k, v in RO.GMEM.items()},
           "wh_test": wh, "we_test": we, "cooc_coret_test": jw,
           "w_fit22": {c: float(x) for c, x in zip(cols, wd[22]) if x > 0}, "w_fit24": {c: float(x) for c, x in zip(cols, wd[24]) if x > 0},
           "w_test": {c: float(x) for c, x in zip(cols, wt) if x > 0}, "honest_pack_vs_0.39077": honest, "honest_pack_vs_041": honest_vs_041,
           "rule_pass": rep_ro["pass"], "label": "rule passed" if rep_ro["pass"] else "LB probe, rule not passed"}
    if we is not None:
        _, g0 = val_score(Zv7, w7, w7, wh)
        _, g41 = val_score(Zv41, w41[22], w41[24], wh)
        _, gN = val_score(Zv, wd[22], wd[24], wh)
        res["grey72_vs_040"] = summ(V, gN, V.nd(g0))
        res["grey72_vs_042"] = summ(V, gN, V.nd(g41))
        res["grey72_040"] = summ(V, g0, base_nd)
        vs = gN
    else:
        vs = pk_h
    t_sc = test_score(Zt, wt)
    sub = keys_t.with_columns(pl.Series("score", t_sc))
    for s in (D / "data/competition/sample_submission.parquet", D / "data/raw/sample_submission.parquet"):
        if s.exists():
            check_submission(sub, sample=s)
    sub.write_parquet(out / "test.parquet")
    vp.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).with_columns(pl.Series("score", vs)).write_parquet(out / "val.parquet")
    for r_ in (cfg["ref"], cfg["ref041"]):
        chk[f"test_vs_submission_{r_}"] = maxdiff(tk, t_sc, D / f"submissions/submission_{r_}.parquet")
    ref41 = D / f"submissions/submission_{cfg['ref041']}.parquet"
    ref41 = pl.read_parquet(ref41) if STRICT or ref41.exists() else keys_t.with_columns(pl.Series("score", t_sc))
    j = keys_t.with_columns(pl.Series("s", t_sc)).join(ref41.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"), on=K)
    res[f"test_infeed_corr_with_{cfg['ref041']}"] = float(np.corrcoef(zf(j["s"].to_numpy().astype(np.float64), j["feed_id"].to_numpy()),
                                                                       zf(j["score"].to_numpy().astype(np.float64), j["feed_id"].to_numpy()))[0, 1])
    res["test_sha256_scores"] = hashlib.sha256(t_sc.tobytes()).hexdigest()
    cmd = "cd " + str(CODE) + " && python -I " \
          + " ".join(shlex.quote(x) for x in sys.argv)
    rep = {"cmd": cmd, "checks": chk, "results": res, "sec": round(time.time() - t0, 1)}
    (out / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (out / "cmd.txt").write_text(cmd + "\n# label: " + res["label"] + f"; sha256(test scores) {res['test_sha256_scores']}\n", encoding="utf-8")
    print(json.dumps({"checks": chk, "honest": honest, "honest_vs_041": honest_vs_041,
                      **({"grey72_vs_040": res["grey72_vs_040"], "grey72_vs_042": res["grey72_vs_042"]} if we is not None else {}),
                      "w_test": {c: round(x, 4) for c, x in res["w_test"].items()}, "sha": res["test_sha256_scores"], "sec": rep["sec"]},
                     ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
