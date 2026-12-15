"""hz_stale_common (research_1123, 01.12): the test-like mask of the popularity inputs of the GitHub pipeline
(hivaze/avito-personal-ranking-2026, MIT), shared by hz_stale_polish_member.py and hz_masked_val_predict.py.

Why.  The 8 popularity inputs of the full view (3 co-visitation scores, 5 leave-user-out history counts) are built from the whole
train period.  A young train listing therefore carries counts from its own future; on test (9-11 days after train) a young listing has
none.  "No counts" means "unpopular" in train and "new" on test.  Our own students had the same break in their behaviour vectors;
masking train rows down to the test's coverage per listing-age bin (our --i2v-age-mask, "T masks") removed it: realised / expected
contacts for listings of 1-7 days went 1.053 -> 1.001 on val.  The full-view GitHub students show
the same footprint (1.07-1.09), the popularity-light ones do not (1.02).

The mask.  A row "has counts" when it_hist_all_luo > 0.  For every listing-age bin
    keep(bin) = min(1, share of rows with counts in TARGET / share of rows with counts in SOURCE)
and a source row keeps its 8 popularity inputs with probability 1 - dose * (1 - keep(bin)); otherwise all 8 read 0, the value they
have when the item was never seen (all 8 are log-count inputs).  The draw is fixed per row (seeded), as in our T masks.
SOURCE / TARGET = train / test for the polish, val / test for the "aged val" read-out.
The listing age comes from f4 through the same anchors as our T masks; only its order matters (bins are applied to both splits alike).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

POPULARITY_FILES = ("seq_cv_invd20", "seq_cv_pop", "seq_cv_norm",
                    "it_hist_all_luo", "it_hist_et1_luo", "it_hist_et2_luo", "it_hist_et3_luo", "it_hist_et4_luo")
REFERENCE_FILE = "it_hist_all_luo"
F4_ANCHOR = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])            # f4 -> listing age, as src/avito/nn.py (T masks)
LOG_DAYS = np.log(np.array([0.01, 0.11, 0.52, 2.25, 6.2, 30.0, 124.0, 588.0, 3000.0]))
EDGES_DAYS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 21.0, 30.0, 60.0, 120.0)   # 14 bins
CHUNK = 20_000_000
MIN_TARGET_ROWS = int(os.environ.get("HZ_STALE_MIN_ROWS", "200"))   # a bin the target barely has is left as it is (tests lower it)


def bin_names() -> list[str]:
    edges = (0.0,) + EDGES_DAYS + (float("inf"),)
    return [f"{edges[k]:g}-{edges[k + 1]:g} d" for k in range(len(edges) - 1)]


def age_bin(f4: np.ndarray) -> np.ndarray:
    """Listing-age bin of every row, int8 (0 = youngest)."""
    age = np.exp(np.interp(np.nan_to_num(np.asarray(f4, np.float64), nan=0.5), F4_ANCHOR, LOG_DAYS))
    return np.searchsorted(np.asarray(EDGES_DAYS), age, side="right").astype(np.int8)


def split_arrays(split: str):
    """(f4, reference count) of a split as memory maps, read through the package (paths.toml decides the folders)."""
    from avito_ranker.data.flatten import read_flat
    from avito_ranker.features.store import load_input
    return read_flat(split, "cand_f4"), load_input(split, REFERENCE_FILE)


def coverage(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Per age bin: number of rows and number of rows with counts (reference > 0), in chunks (train has 246.7M rows)."""
    f4, ref = split_arrays(split)
    n_bins = len(EDGES_DAYS) + 1
    rows = np.zeros(n_bins, np.int64); with_counts = np.zeros(n_bins, np.int64)
    for start in range(0, len(f4), CHUNK):
        b = age_bin(f4[start:start + CHUNK])
        has = np.nan_to_num(np.asarray(ref[start:start + CHUNK], np.float32), nan=0.0) > 0
        rows += np.bincount(b, minlength=n_bins); with_counts += np.bincount(b[has], minlength=n_bins)
    return rows, with_counts


def keep_table(source: str, target: str = "test", dose: float = 1.0) -> dict:
    """The keep probability per age bin that moves the source's coverage to the target's, and what it was built from."""
    rows_s, has_s = coverage(source); rows_t, has_t = coverage(target)
    share_s = has_s / np.maximum(rows_s, 1); share_t = has_t / np.maximum(rows_t, 1)
    full = np.where(share_s > 0, np.minimum(1.0, share_t / np.maximum(share_s, 1e-12)), 1.0)
    full = np.where(rows_t < MIN_TARGET_ROWS, 1.0, full)
    keep = 1.0 - dose * (1.0 - full)
    return dict(source=source, target=target, dose=float(dose), bins=bin_names(), rows_source=rows_s.tolist(), rows_target=rows_t.tolist(),
                coverage_source=share_s.round(5).tolist(), coverage_target=share_t.round(5).tolist(), keep=keep.round(6).tolist(),
                coverage_source_all=float(has_s.sum() / max(rows_s.sum(), 1)), coverage_target_all=float(has_t.sum() / max(rows_t.sum(), 1)))


def drop_rows(split: str, table: dict, seed: int) -> np.ndarray:
    """bool per candidate row of the split: True = this row loses its popularity inputs.  Fixed by (split, seed)."""
    f4, _ = split_arrays(split)
    keep = np.asarray(table["keep"], np.float32)
    rng = np.random.default_rng([int(seed), sum(map(ord, split))])
    out = np.zeros(len(f4), np.bool_)
    for start in range(0, len(f4), CHUNK):
        b = age_bin(f4[start:start + CHUNK])
        out[start:start + CHUNK] = rng.random(len(b), dtype=np.float32) >= keep[b]
    return out


def describe(table: dict) -> str:
    lines = [f"stale mask {table['source']} -> {table['target']}, dose {table['dose']}: coverage (rows with counts) "
             f"{table['coverage_source_all']:.4f} -> target {table['coverage_target_all']:.4f}",
             f"   {'age bin':<12} {'rows source':>12} {'rows target':>12} {'cov source':>10} {'cov target':>10} {'keep':>7}"]
    for k, name in enumerate(table["bins"]):
        lines.append(f"   {name:<12} {table['rows_source'][k]:12d} {table['rows_target'][k]:12d} {table['coverage_source'][k]:10.4f} "
                     f"{table['coverage_target'][k]:10.4f} {table['keep'][k]:7.4f}")
    return "\n".join(lines)


def install(split, drop: np.ndarray, log=print) -> dict:
    """Make ``split.gather`` return batches whose dropped rows read 0 in the popularity inputs.  Returns what was installed.

    ``split`` is a SplitTensors of the package; nothing stored is changed (the batch tensor is a fresh copy).
    """
    import torch

    columns = [i for i, column in enumerate(split.view.columns) if column.file in POPULARITY_FILES]
    if len(columns) != len(POPULARITY_FILES):
        raise SystemExit(f"stale mask: the view of this member holds {len(columns)} of the {len(POPULARITY_FILES)} popularity inputs "
                         f"(a popularity-light member reads none: it needs no stale polish)")
    if drop.shape != (split.n_candidates,):
        raise SystemExit(f"stale mask: {drop.shape[0]} mask rows for {split.n_candidates} candidate rows of {split.name}")
    drop_device = torch.from_numpy(drop).to(split.device)
    index = torch.tensor(columns, device=split.device)
    plain_gather = split.gather

    @torch.no_grad()
    def gather(feed_ids, with_positions: bool = False):
        batch = plain_gather(feed_ids, with_positions)
        dropped = drop_device[batch.candidate_row] & batch.candidate_mask
        inputs = batch.inputs
        inputs[..., index] = inputs[..., index].masked_fill(dropped[..., None], 0.0)
        return batch

    split.gather = gather
    split.stale_drop = drop_device
    info = dict(split=split.name, columns=columns, files=[split.view.columns[i].file for i in columns], rows_dropped=float(drop.mean()))
    log(f"stale mask installed on {split.name}: columns {columns} ({', '.join(info['files'])}), rows dropped {info['rows_dropped']:.4f}")
    return info


def save_table(file: Path, table: dict, extra: dict | None = None) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({**table, **(extra or {})}, indent=1))


# ------------------------------------------------------------------------------------------------ small cards (16 GB) and read-outs
class HostTable:
    """Stand-in for ``SplitTensors.item_table`` that keeps the int8 content-embedding table in host RAM.

    With AVITO_HOST_INPUTS=1 the train split still puts about 16.6 GiB on the card, 9.7 GiB of it this table.  The package's gather
    reads the table in two places, ``self.item_table[rows]`` with a LongTensor of rows on the split's device, and its summary reads
    ``.shape``.  This object answers both: the rows are looked up on the host and only they are shipped (about 21 MB per training
    batch), so the package's own gather runs unchanged and returns the same batches bit for bit.
    """

    def __init__(self, table, device):
        self.table, self.device, self.shape, self.dtype = table, device, table.shape, table.dtype

    def __getitem__(self, index):
        rows = self.table[index.to("cpu")]
        if self.device.type == "cuda":
            rows = rows.pin_memory()
        return rows.to(self.device, non_blocking=True)


def load_with_host_table(plain_load_split, split, view, device, *more, log=print, **named):
    """``load_split`` of the package with the split's item table kept on the host (the table never reaches the card)."""
    import torch
    from avito_ranker.data import loader

    reader = loader.read_item_embeddings
    table = np.array(reader(split))
    loader.read_item_embeddings = lambda name: np.zeros((1, table.shape[1]), table.dtype)
    try:
        tensors = plain_load_split(split, view, device, *more, **named)
    finally:
        loader.read_item_embeddings = reader
    tensors.item_table = HostTable(torch.from_numpy(table), tensors.device)
    log(f"host table: the item table of {split} {tuple(table.shape)} ({table.nbytes / 2 ** 30:.2f} GiB) stays in host RAM, rows are shipped per batch")
    return tensors


def install_timer(split, state: dict) -> None:
    """Count the batches gathered from ``split`` and remember when the first and the last were asked for (steps per second)."""
    import time

    inner = split.gather

    def gather(feed_ids, with_positions: bool = False):
        now = time.perf_counter()
        state.setdefault("first", now); state["last"] = now; state["batches"] = state.get("batches", 0) + 1
        return inner(feed_ids, with_positions)

    split.gather = gather


def speed_line(state: dict) -> str:
    n, span = state.get("batches", 0), state.get("last", 0.0) - state.get("first", 0.0)
    if n < 2 or span <= 0:
        return "speed: fewer than two training batches"
    return f"speed: {n} training batches, {(n - 1) / span:.2f} steps/s ({1000 * span / (n - 1):.0f} ms per step, evaluation pauses included)"


def memory_line() -> str:
    import torch
    if not torch.cuda.is_available():
        return "GPU memory: no CUDA device (CPU run)"
    total = torch.cuda.get_device_properties(0).total_memory
    return (f"GPU memory: peak allocated {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB, peak reserved "
            f"{torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB, card {total / 2 ** 30:.2f} GiB")


def install_micro(parts: int, log=print) -> None:
    """Make the trainer's loss of one batch run as ``parts`` micro-batches with gradient accumulation (less activation memory).

    The package's loop does  loss = training_loss(...); zero_grad; loss.backward(); clip; step; loss.item().  The replacement returns
    an object whose backward() runs the micro-batches one after the other (each forward, each backward; gradients add up) and whose
    item() is the summed loss.  The click loss is a sum over feeds divided by a constant, so it adds up exactly; the production-order
    loss is a weighted mean over the feeds of the WHOLE batch, so every micro-batch's term is scaled by its share of the batch's weight.
    Micro-batches keep the padded widths of the batch (only the feed axis is cut), so every feed is computed as in the full batch.
    """
    import dataclasses

    import torch
    from avito_ranker.training import train as trainer
    from avito_ranker.training.loss import distillation_target, listwise_loss, production_order_loss

    def piece(batch, lo, hi):
        return dataclasses.replace(batch, **{f.name: getattr(batch, f.name)[lo:hi] for f in dataclasses.fields(batch)
                                             if isinstance(getattr(batch, f.name), torch.Tensor)})

    class AccumulatedLoss:
        def __init__(self, model, batch, recipe, teacher, exploration, position_loss_weight):
            self.model, self.batch, self.recipe, self.teacher = model, batch, recipe, teacher
            self.exploration, self.weight, self.value = exploration, position_loss_weight, None

        def backward(self):
            batch, recipe = self.batch, self.recipe
            n_feeds = batch.feed_index.shape[0]
            whole_weight = (1 - self.exploration[batch.feed_index]).sum().clamp_min(1e-6)
            edges = [round(k * n_feeds / parts) for k in range(parts + 1)]
            value = 0.0
            for lo, hi in zip(edges[:-1], edges[1:]):
                if hi <= lo:
                    continue
                part = piece(batch, lo, hi)
                dense = self.model.dense_features(part)
                with torch.autocast(part.device.type, dtype=torch.bfloat16):
                    scores, position_scores = self.model(part, dense, with_position_scores=True)
                mask, target = part.candidate_mask, part.target
                if self.teacher is not None:
                    target = distillation_target(target, self.teacher[part.candidate_row], mask, recipe.teacher_weight)
                feed_weight = 1 - self.exploration[part.feed_index]
                loss = listwise_loss(scores, target, mask, recipe.max_feeds) + (feed_weight.sum() / whole_weight) * production_order_loss(
                    position_scores, part.position, mask, feed_weight, recipe.position_temperature, self.weight)
                loss.backward()
                value += float(loss.detach())
            self.value = value

        def item(self):
            if self.value is None:
                raise RuntimeError("item() before backward(): the accumulated loss exists only after its micro-batches ran")
            return self.value

    def training_loss(model, batch, recipe, teacher, exploration, position_loss_weight):
        return AccumulatedLoss(model, batch, recipe, teacher, exploration, position_loss_weight)

    trainer.training_loss = training_loss
    log(f"micro-batches: every training batch runs as {parts} parts with gradient accumulation")
