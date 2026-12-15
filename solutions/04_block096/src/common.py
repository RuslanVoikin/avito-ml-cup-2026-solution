"""Shared helpers: paths, data loading, NDCG metric, experiment log."""

import csv
import datetime as dt
import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "competition"
SAMPLE_SUBMISSION = ROOT / "data" / "raw" / "sample_submission.parquet"
SUBMISSIONS = ROOT / "submissions"
RUNS = ROOT / "runs"
EXP_LOG = ROOT / "logs" / "experiments.tsv"
EXP_COLUMNS = [
    "exp_id", "datetime", "kind", "val_ndcg", "val_ndcg30", "lb_public",
    "submission", "run_dir", "description", "notes",
]


# ---------- data ----------

def impressions(split: str, columns: list[str] | None = None, data: Path = DATA) -> pl.LazyFrame:
    lf = pl.scan_parquet(sorted((data / split / "impressions").glob("*.parquet")))
    return lf.select(columns) if columns else lf


def item_embeddings(split: str, data: Path = DATA) -> np.memmap:
    d = data / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", mode="r", dtype=meta["dtype"],
                     shape=tuple(meta["shape"]), order=meta["order"])


def val_labels(data: Path = DATA) -> pl.DataFrame:
    """Flat (feed_id, item_id, target) for val."""
    return (impressions("val", ["feed_id", "item_id", "target"], data)
            .explode(["item_id", "target"], empty_as_null=True).collect())


# ---------- metric ----------

def ndcg(frame: pl.DataFrame, k: int | None = None) -> float:
    """Mean per-feed NDCG. frame: feed_id, score, target.

    Ties are pessimistic (negatives first), feed without positives -> 1,
    as in baselines/calculate_metrics.py.
    """
    f = frame.select("feed_id", pl.col("score").cast(pl.Float64), pl.col("target").cast(pl.Float64))
    f = f.sort(["feed_id", "score", "target"], descending=[False, True, False])
    f = f.with_columns(
        (pl.int_range(pl.len()).over("feed_id") + 1).alias("rank"),
        pl.col("target").sort(descending=True).over("feed_id").alias("ideal"),
    )
    disc = 1.0 / (pl.col("rank") + 1).cast(pl.Float64).log(2)
    if k is not None:
        disc = pl.when(pl.col("rank") <= k).then(disc).otherwise(0.0)
    g = f.group_by("feed_id").agg(
        (pl.col("target") * disc).sum().alias("dcg"),
        (pl.col("ideal") * disc).sum().alias("idcg"),
    )
    vals = g.select(pl.when(pl.col("idcg") > 0).then(pl.col("dcg") / pl.col("idcg")).otherwise(1.0))
    return float(vals.to_series().mean())


def val_metrics(pred: pl.DataFrame, data: Path = DATA) -> dict:
    """pred: feed_id, item_id, score for val. Returns ndcg, ndcg@30, ndcg@10."""
    labels = val_labels(data)
    j = labels.join(pred.select("feed_id", "item_id", "score"), on=["feed_id", "item_id"], how="left")
    if len(j) != len(labels) or j["score"].null_count():
        raise ValueError(f"val predictions do not cover labels: {j['score'].null_count()} missing")
    return {"val_ndcg": ndcg(j), "val_ndcg30": ndcg(j, 30), "val_ndcg10": ndcg(j, 10), "val_feeds": j["feed_id"].n_unique()}


# ---------- submissions ----------

def check_submission(sub: pl.DataFrame, sample: Path = SAMPLE_SUBMISSION) -> None:
    keys = ["feed_id", "item_id"]
    ref = pl.read_parquet(sample, columns=keys)
    if sub.select(keys).is_duplicated().any():
        raise ValueError("duplicate (feed_id, item_id)")
    if sub["score"].null_count() or not sub["score"].is_finite().all():
        raise ValueError("null / non-finite scores")
    if len(sub) != len(ref) or len(ref.join(sub, on=keys, how="anti")):
        raise ValueError(f"keys mismatch: sub={len(sub)} sample={len(ref)}")


def next_submission_path() -> Path:
    SUBMISSIONS.mkdir(exist_ok=True)
    nums = [int(p.stem.split("_")[1]) for p in SUBMISSIONS.glob("submission_*.parquet")]
    return SUBMISSIONS / f"submission_{max(nums, default=0) + 1:03d}.parquet"


# ---------- experiment log ----------

def read_log() -> list[dict]:
    if not EXP_LOG.exists():
        return []
    with EXP_LOG.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_log(rows: list[dict]) -> None:
    with EXP_LOG.open("w", newline="") as fh:
        w = csv.DictWriter(fh, EXP_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: str(r.get(c, "") or "").replace("\t", " ").replace("\n", " ") for c in EXP_COLUMNS})


@contextmanager
def _log_lock():
    """Сессии работают параллельно: чтение и перезапись журнала должны идти под одной блокировкой."""
    with EXP_LOG.with_suffix(".lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def log_exp(**fields) -> str:
    """Append a row to logs/experiments.tsv, return exp_id (E001, E002, ...)."""
    for key in ("val_ndcg", "val_ndcg30"):
        if isinstance(fields.get(key), float):
            fields[key] = f"{fields[key]:.5f}"
    with _log_lock():
        rows = read_log()
        exp_id = f"E{len(rows) + 1:03d}"
        rows.append({"exp_id": exp_id, "datetime": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), **fields})
        write_log(rows)
    return exp_id


def update_exp(exp_id: str, **fields) -> None:
    with _log_lock():
        rows = read_log()
        for r in rows:
            if r["exp_id"] == exp_id:
                r.update({k: v for k, v in fields.items() if v is not None})
                break
        else:
            raise KeyError(exp_id)
        write_log(rows)
