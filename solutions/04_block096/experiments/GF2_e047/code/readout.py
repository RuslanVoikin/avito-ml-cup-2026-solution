"""GF2_e047 readout (pre-registration: experiments/GF2_e047/protocol.md). CPU, deterministic, frozen E213 chain
(subset.py / W18 readout math: per-feed z members -> WA -> H32 0.06 -> pack, cooc/coret of the fitting day, day cross-fit).
  python -I experiments/GF2_e047/code/readout.py      -> runs/GF2_e047/report.json
Variants (each member set has its own z matrix, exactly the columns of the set, in slot order):
  (i)  nnls_G: 041 set with E047 <- G47B, E069 <- G47FT, NNLS cross-fit;  control nnls_C: 041 set with E069 <- C69 (bench replica)
  (ii) eq_G  : same columns, equal weights;                                 control eq_C  : same as nnls_C, equal weights
Info: Δ vs the 041 package (NNLS on the 041 set), 12-column add, single swaps, raw members, z-corr.
"""
import json
import os
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import nnls

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "bench"))
import core  # noqa: E402
from core import K, Rows, zf, sd_in  # noqa: E402

D = core.DROOT
OUT = D / "runs" / "GF2_e047"
PKG = list(core.ARMS)  # E046, E047, E049, E068, E069, E070, FMR
GMEM = {"GFT": D / "runs/GF_full_g/ft_mean2", "GB0": D / "runs/GF_full_g/base/gfull_s0", "GB1": D / "runs/GF_full_g/base/gfull_s1",
        "G47B": OUT / "base/g47_mean", "G47FT": core.BENCH / "ft/GF2_ft47_o0", "C69": core.BENCH / "ft/GF2_ctrl47_o0"}
INFO = {"G47S0": OUT / "base/g47_s0", "G47S1": OUT / "base/g47_s1",
        "E047S0": D / "runs/047_full_pair/fullpair8_s0", "E047S1": D / "runs/047_full_pair/fullpair8_s1"}
if os.environ.get("GF2_DRY"):  # code test before the G-E047 members exist: G47B <- E047 mean, G47FT <- C69 (=> G set == C set)
    OUT = OUT / "dry"
    GMEM |= {"G47B": D / "runs/047_full_pair/fullpair8_mean", "G47FT": GMEM["C69"]}
    INFO |= {"G47S0": INFO["E047S0"], "G47S1": INFO["E047S1"]}
# GFT enters as float32 (no cast), exactly as build_sub.py built submission_041/042 (in-memory FT mean, float32): the per-feed
# z of that column is then computed by polars in float32; needed for the bit-for-bit rebuild of 041/042.
RAW_F32 = {"GFT"}
SET041 = PKG + ["GFT", "GB0", "GB1"]
SWAP_G = {"E047": "G47B", "E069": "G47FT"}
SETS = {"G": [SWAP_G.get(c, c) for c in SET041],
        "C": [{"E069": "C69"}.get(c, c) for c in SET041],
        "041": SET041,
        "add": SET041 + ["G47B", "G47FT"],
        "swap47": [{"E047": "G47B"}.get(c, c) for c in SET041],
        "swap69": [{"E069": "G47FT"}.get(c, c) for c in SET041]}


def zcols(df, cols):
    z = df.select(*K, *cols).with_columns([((pl.col(c) - pl.col(c).mean().over("feed_id")) / pl.col(c).std(ddof=0).over("feed_id"))
                                          .fill_nan(0.0).fill_null(0.0).alias(c) for c in cols])
    return z.select(cols).to_numpy()


def load_members(vw, tw, mem):
    mv, mt = vw, tw
    for k, d in mem.items():
        for split, src in (("val", vw), ("test", tw)):
            pred = (pl.read_parquet(Path(d) / f"{split}_pred.parquet").select(*K, "score") if k in RAW_F32
                    else core.rd(Path(d) / f"{split}_pred.parquet"))
            j = src.select(K).join(pred, on=K, how="left", maintain_order="left")["score"]
            assert j.null_count() == 0 and j.is_nan().sum() == 0, (d, split)
            if split == "val":
                mv = mv.with_columns(pl.Series(k, j.to_numpy()))
            else:
                mt = mt.with_columns(pl.Series(k, j.to_numpy()))
    return mv, mt


def nnls_w(Z, y_all, fv, dayw):
    """NNLS of the per-feed demeaned target on per-feed z-scores, one fit per val day (subset.py / build_sub.py math)."""
    out = {}
    for d in (22, 24):
        m = dayw == d
        y = y_all[m].astype(np.float64)
        st_ = core.starts(fv[m])
        y = y - np.repeat(np.add.reduceat(y, st_[:-1]) / np.diff(st_), np.diff(st_))
        x, _ = nnls(Z[m], y)
        out[d] = x / x.sum()
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    base = core.load_base()
    vw, tw, vp, tp = base["vw"], base["tw"], base["vp"], base["tp"]
    W = json.loads((core.BASE / "meta.json").read_text())["weights"]
    wh, f22, f24, jw = W["h32_w_test"], W["pack_fit22"], W["pack_fit24"], W["pack_w_test"]
    mv, mt = load_members(vw, tw, GMEM | INFO)
    fv, ftw = vw["feed_id"].to_numpy(), tw["feed_id"].to_numpy()
    zv, zt = vw["zv"].to_numpy(), tw["zt"].to_numpy()
    wi_v, wi_t = vp["wa_i"].to_numpy(), tp["wa_i"].to_numpy()
    V = Rows(vp["feed_id"].to_numpy(), vp["target"].to_numpy(), vp["day"].to_numpy(), vp["keep_uid0"].to_numpy())
    Za, Zc, fpt, Zat, Zct = vp["Za"].to_numpy(), vp["Zc"].to_numpy(), tp["feed_id"].to_numpy(), tp["Za"].to_numpy(), tp["Zc"].to_numpy()
    dayw = vw["day"].to_numpy()
    y_all = vw["target"].to_numpy()
    base_nd = V.nd(vp["pack"].to_numpy())
    Zs = {}

    def Z(name):
        if name not in Zs:
            Zs[name] = (zcols(mv, SETS[name]), zcols(mt, SETS[name]))
        return Zs[name]

    def pack_val(Zv, w22, w24):
        sv = np.where(dayw == 22, Zv @ w24, Zv @ w22)
        h = sv + wh * sd_in(sv, fv) * zv
        zb = zf(h[wi_v], V.feed)
        return np.where(V.day == 24, zb + f22[0] * Za + f22[1] * Zc, zb + f24[0] * Za + f24[1] * Zc)

    def pack_test(Zt, wt):
        st = (Zt @ wt).astype(np.float32).astype(np.float64)
        h = (st + wh * sd_in(st, ftw) * zt).astype(np.float32).astype(np.float64)
        return (zf(h[wi_t], fpt) + jw[0] * Zat + jw[1] * Zct).astype(np.float32).astype(np.float64)

    # check: 7 equal original members reproduce the cached base and submission_027
    Zv7, Zt7 = zcols(mv, PKG), zcols(mt, PKG)
    w7 = np.full(7, 1 / 7)
    chk = float(np.abs(pack_val(Zv7, w7, w7) - vp["pack"].to_numpy()).max())
    sub27 = pl.read_parquet(D / "submissions/submission_027.parquet")
    t27 = tp.select(K).with_columns(pl.Series("s", pack_test(Zt7, w7).astype(np.float32))).join(sub27, on=K, how="inner")
    assert t27.height == tp.height == sub27.height
    chk27 = float(t27.select((pl.col("s").cast(pl.Float64) - pl.col("score").cast(pl.Float64)).abs().max()).item())
    print(f"base check val {chk:.2e} test vs 027 {chk27:.2e}", flush=True)
    assert chk < 1e-9 and chk27 == 0.0
    # check: the bench replica of the F47R FT on the original bases vs E069 (val honest splice / test)
    c69 = {s: float(np.abs((mv if s == "val" else mt)["C69"].to_numpy() - (mv if s == "val" else mt)["E069"].to_numpy()).max()) for s in ("val", "test")}
    print("C69 (bench F47R replica) vs E069 max|d|", c69, flush=True)

    res = {"base_check": {"val": chk, "test_vs_submission_027": chk27}, "c69_vs_E069_maxabs": c69,
           "members": {k: str(v) for k, v in (GMEM | INFO).items()}, "sets": SETS}
    scores, feeds = {}, {}

    def record(name, setn, w22, w24):
        Zv, Zt = Z(setn)
        pv = pack_val(Zv, w22, w24)
        pt = pack_test(Zt, (w22 + w24) / 2)
        nd = V.nd(pv)
        d = nd - base_nd
        _, lo, hi = core.boot_ci(d)
        cols = SETS[setn]
        r = {"set": setn, "val": float(nd.mean()), "delta": float(d.mean()), "ci": [lo, hi], "d22": float(d[V.fday == 22].mean()),
             "d24": float(d[V.fday == 24].mean()), "d_keep_uid0": float(d[V.fkeep].mean()),
             "w_fit22": {c: round(float(x), 4) for c, x in zip(cols, w22) if x > 0},
             "w_fit24": {c: round(float(x), 4) for c, x in zip(cols, w24) if x > 0}}
        res[name], scores[name], feeds[name] = r, (pv, pt, w22, w24), nd
        print(f"{name:14s} val {r['val']:.5f} Δ {r['delta']:+.5f} [{lo:+.5f},{hi:+.5f}] d22 {r['d22']:+.5f} d24 {r['d24']:+.5f}", flush=True)

    def nn(setn):
        w = nnls_w(Z(setn)[0], y_all, fv, dayw)
        record(f"nnls_{setn}", setn, w[22], w[24])

    def eq(setn):
        w = np.full(len(SETS[setn]), 1 / len(SETS[setn]))
        record(f"eq_{setn}", setn, w, w)

    for s in ("G", "C", "041", "add", "swap47", "swap69"):
        nn(s)
    for s in ("G", "C", "041"):
        eq(s)

    def paired(a_, b_):
        dd = feeds[a_] - feeds[b_]
        _, lo, hi = core.boot_ci(dd)
        return {"vs": b_, "d": float(dd.mean()), "ci": [lo, hi], "d22": float(dd[V.fday == 22].mean()), "d24": float(dd[V.fday == 24].mean())}

    for g, c in (("eq_G", "eq_C"), ("nnls_G", "nnls_C")):
        r = res[g]
        r["vs_ctrl"] = paired(g, c)
        r["pass"] = bool(r["delta"] >= core.WIN_DELTA and r["ci"][0] > 0 and r["d22"] > 0 and r["d24"] > 0 and r["vs_ctrl"]["d"] > 0)
    for g in ("eq_G", "nnls_G", "nnls_add", "nnls_swap47", "nnls_swap69"):
        res[g]["vs_041"] = paired(g, "nnls_041")
    best = max(("nnls_G", "eq_G"), key=lambda k: res[k]["val"])
    res["best_preregistered"] = best

    # raw members (honest val splice for FTs), paired per feed
    raw = {}
    for a_, b_ in (("G47S0", "E047S0"), ("G47S1", "E047S1"), ("G47B", "E047"), ("G47FT", "E069"), ("G47FT", "C69"), ("C69", "E069"),
                   ("G47FT", "GFT"), ("G47B", "GB0")):
        na, nb = V.nd(mv[a_].to_numpy()[wi_v]), V.nd(mv[b_].to_numpy()[wi_v])
        dd = na - nb
        _, lo, hi = core.boot_ci(dd)
        raw[f"{a_}-{b_}"] = {"a": float(na.mean()), "b": float(nb.mean()), "d": float(dd.mean()), "ci": [lo, hi],
                             "d22": float(dd[V.fday == 22].mean()), "d24": float(dd[V.fday == 24].mean())}
        print(f"raw {a_:6s} {na.mean():.5f} vs {b_:6s} {nb.mean():.5f}  Δ {dd.mean():+.5f} [{lo:+.5f},{hi:+.5f}] "
              f"d22 {raw[f'{a_}-{b_}']['d22']:+.5f} d24 {raw[f'{a_}-{b_}']['d24']:+.5f}", flush=True)
    res["raw"] = raw
    zc = ["E047", "G47B", "E069", "C69", "G47FT", "GFT", "GB0", "E070", "FMR"]
    C = np.corrcoef(zcols(mv, zc).T)
    res["zcorr"] = {a_: {b_: round(float(C[i, j]), 5) for j, b_ in enumerate(zc)} for i, a_ in enumerate(zc)}
    print("zcorr G47FT:", res["zcorr"]["G47FT"], flush=True)
    res["sec"] = round(time.time() - t0, 1)
    res["cmd"] = " ".join(shlex.quote(x) for x in sys.argv)
    (OUT / "report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    summ = {g: (round(res[g]["delta"], 5), [round(x, 5) for x in res[g]["ci"]], round(res[g]["vs_ctrl"]["d"], 5), "PASS" if res[g]["pass"] else "no pass")
            for g in ("nnls_G", "eq_G")}
    print(f"SUMMARY {summ} best {best} ({res['sec']}s)", flush=True)


if __name__ == "__main__":
    main()
