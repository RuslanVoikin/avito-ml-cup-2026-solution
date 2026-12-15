"""Rebuild the submission chain from the runs' submission.parquet files (29.11).

    python make_submissions.py --check      (rebuild everything in memory and compare with the files in submissions/)
    python make_submissions.py --write      (write the rebuilt files under submissions/rebuilt/)
    python make_submissions.py --variant z8 --write   (Z8c: the SBS1 + KDV chain from runs/<run>/submission-z8.parquet,
                                                       z8_test.py predict; outputs named <name>-z8)

z(x) = (x - mean in the feed) / (std in the feed + 1e-6), as in blend_two.py and blend_versions.py.
Chain (EXPERIMENTS.md rows CB13, FT3, SBS1, SBS2):
  es6-ft8                        z-sum of the 8 ES6 seeds fine-tuned on val (blend_two.py)
  CB13 B                         blend_versions.py: cb9 = 1 x mean z of 3 CB9 models and their val fine-tunes,
                                 cb12 = 0.5 x mean z of CB12 and its fine-tune (the file itself was never kept)
  cb13b-plus-es6-ft8-w05         z(CB13 B) + 0.5 z(es6-ft8)
  cb13b-ft8-plus025-students     z(base) + 0.25 (mean z of 4 KD students + 0.5 z KDP s31)      (SBS1)
  cb13b-ft8-plus035-students8    z(base) + 0.35 (mean z of 6 students + 0.5 mean z KDP s31, s33) (SBS2)
  cb13b-honest-w10               z(CB13 B) + 1.0 z(H), H = es6-ft8 mean z + 0.35 students + 0.175 KDP (WB1, Public probe)
  cb13b-honest-ft-w05            z(CB13 B) + 0.5 z(H ft), H ft = es6-ft8 mean z + 1.5 students-ft + 0.75 KDP-ft (FT4)
  kdv1-s32                       KDV1 student with all val labels in training (nn-L-kdv-s32-b8) alone - Public diagnostic vs CB9c
  sbs1-plus05-kdv1               z(SBS1) + 0.5 mean z(KDV1 students and their val fine-tunes)
  sbs1-plus05-kdv3               z(SBS1) + 0.5 (mean z of kdv s32, s34 and fine-tunes + 0.5 mean z of kdvp s31 and its fine-tune)
  sbs1-plus05-kdv5               the same with four KDV seeds (s32, s34, s36, s38 and their fine-tunes)
  kdtv1-s32                      TV1 student (KDV1 + teacher on the val feeds, weight 0.25) alone - Public pair with kdv1-s32
  sbs1-plus05-kdv6               kdv5 + the TV1 student and its fine-tune as a fifth KDV member
  kdvw50-s32                     VW1 student (KDV1 with val weight 50) alone - Public pair with kdv1-s32 (weight 20)
  sbs1-plus05-kdv7               kdv6 + KDV seed 40 and its fine-tune as a sixth KDV member
  sbs1-plus05-kdv8               kdv7 with two popularity-free KDV students (kdvp s31, s33 and their fine-tunes) at 0.5
  sbs1-plus05-kdv6-z8            the same from test predictions with the Z8 vector substitution (--variant z8)
"""

import os
from pathlib import Path

import click
import numpy as np
import polars as pl

RUNS, OUT = Path("runs"), Path("submissions")
ES6_FT = "nn-L-es-b8-ft nn-L-es-s2-b8-ft srv-L-s4-b8-ft nn-L-s3-b8-ft srv-L-s6-b8-ft nn-L-s5-b8-ft srv-L-s8-b8-ft nn-L-s7-b8-ft".split()
CB9 = "nn-L-e8-cb9-val nn-L-e8-cb9-val-s2 nn-L-e8-cb9c-val ft-nn-L-e8-cb9-val ft-nn-L-e8-cb9-val-s2 ft-nn-L-e8-cb9c-val".split()
CB12 = "nn-L-e8-cb12 ft-nn-L-e8-cb12".split()
STUDENTS4 = "srv-L-kdw-s32-b8 srv-L-kdw-s34-b8 srv-L-kdx256-s36-b8 srv-L-kdx4l-s38-b8".split()
STUDENTS6 = STUDENTS4 + "nn-L-bvnw05-s40-b8 srv-L-bvos-s43-b8".split()
STUDENTS6_FT = ["srv-L-kdw-s32-b8-ft"] + [r + "-ft-e4" for r in STUDENTS6[1:]]
KDP_FT = ["nn-L-kdp-s31-b8-ft-e4", "nn-L-kdp-s33-b8-ft-e4"]
ES6_PLAIN = [r[:-3] for r in ES6_FT]  # the same 8 seeds before the val fine-tune
AUX_PLAIN = [r[:-6] for r in ["srv-L-kdaux-s32-b8-ft-e4", "srv-L-kdaux-s34-b8-ft-e4"]]
FOLDS = ["nn-L-kdaxdvf0-s32-b8", "nn-L-kdaxdvf1-s32-b8", "srv-L-kdaxdvf2-s32-b8", "srv-L-kdaxdvf3-s32-b8", "srv-L-kdaxdvf4-s32-b8"]  # FOLD1 (2.12): val-label models with one val fold held out, as many as exist
AUX_FT = ["srv-L-kdaux-s32-b8-ft-e4", "srv-L-kdaux-s34-b8-ft-e4"]  # AUX1L / AUX2 (1.12): production-order head students, val fine-tunes
DNX_FT = ["nn-L-kddnx-s32-b8-ft-e4"]  # DNX1 (1.12): causal history encoder student, val fine-tune
KDV1 = ["nn-L-kdv-s32-b8", "nn-L-kdv-s32-b8-ft-e4"]  # KDV1 (30.11, user's choice): val labels in training, + the full-val fine-tune
KDV2 = KDV1 + ["srv-L-kdv-s34-b8", "srv-L-kdv-s34-b8-ft-e4"]
KDV4 = KDV2 + ["nn-L-kdv-s36-b8", "nn-L-kdv-s36-b8-ft-e4", "srv-L-kdv-s38-b8", "srv-L-kdv-s38-b8-ft-e4"]
KDV5 = KDV4 + ["srv-L-kdtv-s32-b8", "srv-L-kdtv-s32-b8-ft-e4"]  # + TV1 (teacher on the val feeds)
KDV6 = KDV5 + ["nn-L-kdv-s40-b8", "nn-L-kdv-s40-b8-ft-e4"]  # KDV7 (30.11)
KDVP2 = ["nn-L-kdvp-s31-b8", "nn-L-kdvp-s31-b8-ft-e4", "nn-L-kdvp-s33-b8", "nn-L-kdvp-s33-b8-ft-e4"]  # KDVP2 (30.11)
KDVP = ["nn-L-kdvp-s31-b8", "nn-L-kdvp-s31-b8-ft-e4"]  # popularity-free KDV1 student


def z(frame: pl.DataFrame, column="score") -> pl.DataFrame:
    """Within-feed z of a (feed_id, item_id, score) frame, float64, sorted by (feed_id, item_id)."""
    frame = frame.select("feed_id", "item_id", pl.col(column).cast(pl.Float64).alias("s"))
    return frame.with_columns(((pl.col("s") - pl.col("s").mean().over("feed_id")) / (pl.col("s").std().over("feed_id") + 1e-6)).alias("z")).select("feed_id", "item_id", "z").sort("feed_id", "item_id")


VARIANT = ""  # --variant z8: read submission-z8.parquet


def run(name: str) -> pl.DataFrame:
    return z(pl.read_parquet(RUNS / name / f"submission{'-' + VARIANT if VARIANT else ''}.parquet"))


def mean_z(names: list[str]) -> np.ndarray:
    frames = [run(n) for n in names]
    keys = frames[0].select("feed_id", "item_id")
    for f in frames[1:]:
        assert f.select("feed_id", "item_id").equals(keys)
    return np.mean([f["z"].to_numpy() for f in frames], axis=0), keys


def zs(keys: pl.DataFrame, values: np.ndarray) -> np.ndarray:
    return z(keys.with_columns(pl.Series("score", values.astype(np.float32)))).get_column("z").to_numpy()


def build() -> dict[str, pl.DataFrame]:
    out = {}
    ft, keys = mean_z(ES6_FT)
    es6 = (ft * len(ES6_FT)).astype(np.float32)  # blend_two.py: z-sum, float32
    out["es6-ft8"] = es6
    cb9, k2 = mean_z(CB9)
    cb12, k3 = mean_z(CB12)
    assert k2.equals(keys) and k3.equals(keys)
    cb13b = (cb9 * 1.0 + cb12 * 0.5).astype(np.float32)  # blend_versions.py, float32
    out["cb13b"] = cb13b
    base = (zs(keys, cb13b) + 0.5 * zs(keys, es6)).astype(np.float32)
    out["cb13b-plus-es6-ft8-w05"] = base
    s4, _ = mean_z(STUDENTS4)
    kdp31 = run("nn-L-kdp-s31-b8")["z"].to_numpy()
    out["cb13b-ft8-plus025-students"] = (zs(keys, base) + 0.25 * (s4 + 0.5 * kdp31)).astype(np.float32)
    if VARIANT:  # only the SBS1 + KDV chain has variant predictions
        kdvp, _ = mean_z(KDVP)
        kdv5, _ = mean_z(KDV5)
        out["sbs1-plus05-kdv6"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv5 + 0.5 * kdvp)).astype(np.float32)
        return {f"{name}-{VARIANT}": keys.with_columns(pl.Series("score", values)) for name, values in out.items()}
    s6, _ = mean_z(STUDENTS6)
    kdp2, _ = mean_z(["nn-L-kdp-s31-b8", "nn-L-kdp-s33-b8"])
    out["cb13b-ft8-plus035-students8"] = (zs(keys, base) + 0.35 * (s6 + 0.5 * kdp2)).astype(np.float32)
    # WB1 (29.11): honest part H = E + 0.35 P + 0.175 K (val plateau for P in 0.3..0.7, K = P / 2; CV cannot pick finer),
    # CB13 B (val labels inside, weight only from Public) at 1 : 1 instead of 1 : 0.5 - a Public probe of the CB13 B weight
    honest = ft + 0.35 * s6 + 0.175 * kdp2
    out["cb13b-honest-w10"] = (zs(keys, cb13b) + 1.0 * zs(keys, honest)).astype(np.float32)
    # FT4 (29.11): the 8 students fine-tuned on val (4 epochs, lr 1e-4); honest part E + 1.5 Pft + 0.75 Kft (CV over val user
    # folds picks b 1.5-2.0, K at b / 2), CB13 B : honest = 1 : 0.5 (chosen on Public against 1 : 1, WB1)
    s6f, _ = mean_z(STUDENTS6_FT)
    kdp2f, _ = mean_z(KDP_FT)
    honest_ft = ft + 1.5 * s6f + 0.75 * kdp2f
    out["cb13b-honest-ft-w05"] = (zs(keys, cb13b) + 0.5 * zs(keys, honest_ft)).astype(np.float32)
    # HB1 / HB2 (1.12): the best honest file - no val labels in any member's training, every member fine-tuned on all of val
    # (test files of the fine-tunes); H3 + 1.5 x production-order-head students (2 seeds) + 1.0 x DNX1 student; val 0.40319 out of fold
    aux_f, k5 = mean_z(AUX_FT)
    dnx_f, k6 = mean_z(DNX_FT)
    assert k5.equals(keys) and k6.equals(keys)
    out["honest-ft-h4"] = (honest_ft + 1.5 * aux_f + 1.0 * dnx_f).astype(np.float32)
    # HS2 (1.12): the same members and weights, every member as trained
    # (nothing from val anywhere): H4 with ES6, 6 students, 2 KDP, 2 head students and the DNX student before the fine-tune
    ep, k7 = mean_z(ES6_PLAIN)
    s6p, _ = mean_z(STUDENTS6)
    kdpp, _ = mean_z(["nn-L-kdp-s31-b8", "nn-L-kdp-s33-b8"])
    auxp, _ = mean_z(AUX_PLAIN)
    dnxp, k8 = mean_z(["nn-L-kddnx-s32-b8"])
    assert k7.equals(keys) and k8.equals(keys)
    out["honest-plain-h4"] = (ep + 1.5 * s6p + 0.75 * kdpp + 1.5 * auxp + 1.0 * dnxp).astype(np.float32)
    # KDV1 (30.11): weight only from Public (val labels inside); 0.5 as the honest part in SBS3
    out["kdv1-s32"] = run(KDV1[0])["z"].to_numpy().astype(np.float32)
    kdv, k4 = mean_z(KDV1)
    assert k4.equals(keys)
    out["sbs1-plus05-kdv1"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * kdv).astype(np.float32)
    kdv2, _ = mean_z(KDV2)
    kdvp, _ = mean_z(KDVP)
    out["sbs1-plus05-kdv3"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv2 + 0.5 * kdvp)).astype(np.float32)
    kdv4, _ = mean_z(KDV4)
    out["sbs1-plus05-kdv5"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv4 + 0.5 * kdvp)).astype(np.float32)
    out["kdtv1-s32"] = run("srv-L-kdtv-s32-b8")["z"].to_numpy().astype(np.float32)
    out["kdvw50-s32"] = run("srv-L-kdvw50-s32-b8")["z"].to_numpy().astype(np.float32)
    kdv6, _ = mean_z(KDV6)
    out["sbs1-plus05-kdv7"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv6 + 0.5 * kdvp)).astype(np.float32)
    kdvp2, _ = mean_z(KDVP2)
    out["sbs1-plus05-kdv8"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv6 + 0.5 * kdvp2)).astype(np.float32)
    # HF2 (1.12): the structure of sbs1-plus05-kdv8 (CB13 B with val labels +
    # 0.5 x honest part, then + 0.5 x (KDV6 + 0.5 x KDVP2)), the honest part (ES6 and students, 0.5 x z) replaced by honest-ft-fit.parquet
    # (tools/scratch/honest_fit.py: honest families, fine-tuned on val, weights fitted out of fold on val); CB13 B : honest = 1 : 0.5 as in SBS3
    fit = z(pl.read_parquet(OUT / "honest-ft-fit.parquet"))
    assert fit.select("feed_id", "item_id").equals(keys)
    chain = (zs(keys, cb13b) + 0.5 * fit["z"].to_numpy()).astype(np.float32)
    out["kdv8-honestfit"] = (zs(keys, chain) + 0.5 * (kdv6 + 0.5 * kdvp2)).astype(np.float32)
    # HF3 (2.12): the same file, but the val-label part WITHOUT the val fine-tune (on the two folds measured so far
    # the fine-tune of a model trained with val labels cost -0.0068 +- 0.0016, tools/scratch/fold_eval.py) and with the fold models trained so far
    # (AXD1 recipe, val labels of the other 4 folds; plain test files): KDV plain 6 + folds, KDVP plain 2 (0.5)
    plain_kdv = [r for r in KDV6 if "-ft-e4" not in r] + [r for r in FOLDS if "kdaxdvf2" not in r]  # as sent on 2.12: folds 0, 1, 3, 4
    plain_kdvp = [r for r in KDVP2 if "-ft-e4" not in r]
    kdv_plain, _ = mean_z(plain_kdv)
    kdvp_plain, _ = mean_z(plain_kdvp)
    part = kdv_plain + 0.5 * kdvp_plain
    out["kdv8-honestfit-plain"] = (zs(keys, chain) + 0.5 * part).astype(np.float32)
    out["kdv8-honestfit-plain-w10"] = (zs(keys, chain) + 1.0 * part).astype(np.float32)
    # HF4 (2.12): honest-ft-fit (KDP, head, DNX, AXD1, fine-tuned,
    # weights fitted out of fold) + 0.5 x the mean z of the available fold models (AXD1 recipe, val labels of the other folds, NO fine-tune); no CB13 B, no old KDV / KDVP.
    # 0.5 x z(fold mean) against z(H) is w ~ 3.4 in the units of tools/scratch/fold_eval.py (the optimum 2-4 on the four folds)
    # the files sent on 2.12 had folds 0, 1, 3, 4 (fold 2 was still training): kept as they were; HF6 (3.12) "-folds5": all five folds
    fold_run = [r for r in FOLDS if "kdaxdvf2" not in r]
    fold_mean, _ = mean_z(fold_run)
    out["honestfit-plus-folds"] = (fit["z"].to_numpy() + 0.5 * zs(keys, fold_mean)).astype(np.float32)
    fold_mean5, _ = mean_z(FOLDS)
    out["honestfit-plus-folds5"] = (fit["z"].to_numpy() + 0.5 * zs(keys, fold_mean5)).astype(np.float32)
    # HF5 (2.12): the same file as honestfit-plus-folds with the honest part refitted with the
    # AXD1 student with the future-views input (srv-L-kdaxdfv-s32) as the 4th AXD1 member: submissions/honest-ft-fit2.parquet (HF_TAG=2 python tools/scratch/honest_fit.py)
    if (OUT / "honest-ft-fit2.parquet").exists():
        fit2 = z(pl.read_parquet(OUT / "honest-ft-fit2.parquet"))
        assert fit2.select("feed_id", "item_id").equals(keys)
        out["honestfit2-plus-folds"] = (fit2["z"].to_numpy() + 0.5 * zs(keys, fold_mean)).astype(np.float32)
        out["honestfit2-plus-folds5"] = (fit2["z"].to_numpy() + 0.5 * zs(keys, fold_mean5)).astype(np.float32)
    # SIM1 (5.12): honestfit-plus-folds without KDP and AUX and without fitted weights:
    # z(mean z of the 3 AXD1 students + 0.5 x mean z of the 2 DNX students, fine-tuned) + 0.5 z(fold mean). On val (tools/scratch/simplify_eval.py,
    # folds out of fold) -0.00001 +- 0.00028 against the current solution; 5 students instead of 9, no weight fit
    axd_f, _ = mean_z(["srv-L-kdaxd-s32-b8-ft-e4", "nn-L-kdaxd-s34-b8-ft-e4", "srv-L-kdaxd-s36-b8-ft-e4"])
    dnx2_f, _ = mean_z(["nn-L-kddnx-s32-b8-ft-e4", "srv-L-kddnx-s34-b8-ft-e4"])
    simple = zs(keys, axd_f + 0.5 * dnx2_f)
    out["simple-axd-dnx-folds"] = (simple + 0.5 * zs(keys, fold_mean)).astype(np.float32)
    out["simple-axd-dnx-folds5"] = (simple + 0.5 * zs(keys, fold_mean5)).astype(np.float32)
    kdv5, _ = mean_z(KDV5)
    out["sbs1-plus05-kdv6"] = (zs(keys, out["cb13b-ft8-plus025-students"]) + 0.5 * (kdv5 + 0.5 * kdvp)).astype(np.float32)
    return {name: keys.with_columns(pl.Series("score", values)) for name, values in out.items()}


@click.command()
@click.option("--check", is_flag=True)
@click.option("--write", is_flag=True)
@click.option("--variant", default="", help="z8: build the SBS1 + KDV chain from runs/<run>/submission-z8.parquet")
def main(check, write, variant):
    global VARIANT
    VARIANT = variant
    built = build()
    for name, frame in built.items():
        path = OUT / f"{name}.parquet"
        if write:
            (OUT / "rebuilt").mkdir(exist_ok=True)
            target = OUT / "rebuilt" / f"{name}.parquet"
            frame.write_parquet(f"{target}.partial", compression="zstd")
            os.replace(f"{target}.partial", target)
        if check:
            if not path.exists():
                click.echo(f"{name}: no saved file to compare (rebuilt only)")
                continue
            saved = pl.read_parquet(path).select("feed_id", "item_id", pl.col("score").cast(pl.Float64).alias("saved")).sort("feed_id", "item_id")
            both = frame.join(saved, on=["feed_id", "item_id"], how="inner")
            assert both.height == frame.height == saved.height, (name, both.height, frame.height, saved.height)
            diff = (both["score"].cast(pl.Float64) - both["saved"]).abs()
            ranks = both.with_columns(pl.col("score").rank("ordinal").over("feed_id").alias("r1"), pl.col("saved").rank("ordinal").over("feed_id").alias("r2"))
            same_order = (ranks["r1"] == ranks["r2"]).mean()
            click.echo(f"{name}: rows {both.height}, max |diff| {diff.max():.2e}, same order in the feed {same_order:.6f}")


if __name__ == "__main__":
    main()
