"""Train the listwise neural ranker (avito.nn) on train chunks, select by val NDCG, score test.

    python -I scripts/train_nn.py --train data/compact/train_000_063 --out runs/nn-01
    python -I scripts/train_nn.py --train ... --init runs/nn-23 --since 2026-09-17 --epochs 1 --lr 1e-4 --out ...

Train chunks are loaded to the GPU one at a time, in random order every epoch.
The checkpoint with the best full-val NDCG is kept (val is also the selection set,
so its score is slightly optimistic; val_b = odd feeds is reported as well).
"""

import copy
import datetime
import collections
import hashlib
import json
import math
import threading
import time
from pathlib import Path

import click
import numpy as np
import torch

import avito.nn as avito_nn
from avito.io import Split
from avito.metric import ndcg_per_feed
from avito.nn import (COLLAB_INPUTS, MAX_POS, N_DUP, N_KNRM, N_NUMERIC, POP3_INPUTS, POP_C1_INPUTS, V2_INPUTS, GpuSplit,
                      approx_ndcg_loss, distill_loss, listwise_excl_loss, listwise_loss, pointwise_loss, predict, ranker_from_config,
                      stop_item_loss, within_category_loss)
from avito.submit import rank_scores, write_submission


def warm(path: str) -> None:
    """Read a chunk's files once in a background thread: loading it next finds them in the page cache."""
    def read():
        buffer = bytearray(1 << 22)
        for file in sorted(Path(path).glob("*.npy")):
            with open(file, "rb", buffering=0) as handle:
                while handle.readinto(buffer):
                    pass
    threading.Thread(target=read, daemon=True).start()


def position_prior(train_paths, gamma: float) -> np.ndarray:
    """gamma * log(click rate at position p / at position 0) on the train chunks: smoothed with a window that widens
    with the position, forward-filled where no feed reaches, made non-increasing. gamma 1 puts the whole decline of
    the click rate on examination, 0 on relevance (flat)."""
    clicks, shown = np.zeros(MAX_POS), np.zeros(MAX_POS)
    for path in train_paths:
        split = Split(path)
        pos = np.asarray(split.cand_pos).astype(np.int64).clip(0, MAX_POS - 1)
        clicks += np.bincount(pos, np.asarray(split.cand_target).astype(np.float64), minlength=MAX_POS)
        shown += np.bincount(pos, minlength=MAX_POS)
    rate = np.full(MAX_POS, np.nan)
    for p in range(MAX_POS):
        lo, hi = max(0, p - p // 10), min(MAX_POS, p + p // 10 + 1)
        if shown[lo:hi].sum() > 0 and clicks[lo:hi].sum() > 0:
            rate[p] = clicks[lo:hi].sum() / shown[lo:hi].sum()
    for p in range(1, MAX_POS):
        if np.isnan(rate[p]):
            rate[p] = rate[p - 1]
    rate = np.minimum.accumulate(rate)
    return gamma * np.log(rate / rate[0])


def make_optimizers(model: torch.nn.Module, name: str, lr: float, fused: bool = False) -> list[torch.optim.Optimizer]:
    """AdamW for everything, or Muon (orthogonalized momentum, RMS matched to AdamW so the same lr applies) for
    the weight matrices with AdamW for embeddings, vectors and the scalar output layer. fused=True: the fused AdamW
    kernel, which also takes GradScaler's inf check on the device instead of a host sync per step."""
    extra = {"fused": True} if fused else {}
    if name == "adamw":
        return [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, **extra)]
    embeddings = {id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()}
    matrices = [p for p in model.parameters() if p.ndim == 2 and min(p.shape) > 1 and id(p) not in embeddings]
    chosen = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in chosen]
    return [torch.optim.Muon(matrices, lr=lr, weight_decay=0.01, adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW(rest, lr=lr, weight_decay=0.01, **extra)]


class FastEMA:
    """Parameter EMA like AveragedModel(get_ema_multi_avg_fn(decay)) — copy on the first update, then
    foreach lerp, buffers left as copied — but without AveragedModel's per-step host check of n_averaged."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.module = copy.deepcopy(model)
        self.decay, self.started = decay, False

    @torch.no_grad()
    def update_parameters(self, model: torch.nn.Module):
        ema, current = [p.detach() for p in self.module.parameters()], [p.detach() for p in model.parameters()]
        if not self.started:
            for e, c in zip(ema, current):
                e.copy_(c)
            self.started = True
        else:
            torch._foreach_lerp_(ema, current, 1 - self.decay)


M_BINS, H_BINS = [20, 50, 100, 200], [20, 100, 256]  # cells for --reweight-to: M <= 20, 21-50, ...; H < 20, ..., 256
N_CELLS = (len(M_BINS) + 1) * (len(H_BINS) + 1)


def feed_cells(split: Split) -> np.ndarray:
    """(candidate count bin, history length bin) cell of every feed of a split."""
    m = np.digitize(np.diff(np.asarray(split.cand_off)), M_BINS, right=True)
    h = np.digitize(np.diff(np.asarray(split.hist_off)), H_BINS)
    return m * (len(H_BINS) + 1) + h


class StopTraining(Exception):
    """Raised when val has stopped improving (--patience) or the time is up (--max-minutes)."""


def heldout_feeds(split: Split, randp_dir: str, thr: float) -> np.ndarray:
    """Held-out ruler feeds of a train chunk (bool per feed): P(randomized) from <randp_dir>/<chunk>_randp.npy above thr AND an
    even feed_id - exactly runs/proposals/r25_heldout_eval.heldout_feeds (the same function is in rescore_nn.py)."""
    file = Path(randp_dir) / f"{Path(split.path).name}_randp.npy"
    if not file.exists():
        raise click.ClickException(f"held-out ruler: {file} is missing")
    prob = np.load(file)
    feed_id = np.asarray(split.feed_id).astype(np.int64)
    if len(prob) != len(feed_id):
        raise click.ClickException(f"{randp_dir}/{Path(split.path).name}_randp.npy: {len(prob)} values for {len(feed_id)} feeds")
    return (prob > thr) & (feed_id % 2 == 0)


def feed_zscore(feed: np.ndarray, off: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Within-feed z-scores (population std), as the blends use them."""
    counts = np.diff(off).astype(np.float64)
    x = x.astype(np.float64)
    centered = x - (np.bincount(feed, x) / counts)[feed]
    return centered / (np.sqrt(np.bincount(feed, centered ** 2) / counts)[feed] + 1e-9)


def sam_perturb(model: torch.nn.Module, rho: float, scaler) -> list | None:
    """SAM ascent step from the (loss-scaled) gradients of the first pass: e = rho * g / ||g||, added in place.
    Returns [(param, e)] to undo it, or None when the gradients are not finite (fp16 overflow: plain step)."""
    scale = scaler.get_scale() if scaler.is_enabled() else 1.0
    params = [p for p in model.parameters() if p.grad is not None]
    norm = torch.norm(torch.stack([p.grad.detach().float().norm() for p in params])) / scale
    if not bool(torch.isfinite(norm)):
        return None
    factor = rho / (float(norm) + 1e-12) / scale
    perturbation = []
    with torch.no_grad():
        for p in params:
            e = (p.grad.detach().float() * factor).to(p.dtype)
            p.add_(e)
            perturbation.append((p, e))
    return perturbation


@click.command()
@click.option("--train", "train_paths", multiple=True, required=True)
@click.option("--val", "val_path", default="data/compact/val", show_default=True)
@click.option("--test", "test_path", default="data/compact/test", show_default=True)
@click.option("--sample", default="sample_submission.parquet", show_default=True)
@click.option("--out", type=click.Path(path_type=Path), required=True)
@click.option("--epochs", default=2, show_default=True)
@click.option("--batch-size", default=128, show_default=True)
@click.option("--lr", default=1e-3, show_default=True)
@click.option("--d", default=128, show_default=True)
@click.option("--heads", default=4, show_default=True)
@click.option("--cross-layers", default=2, show_default=True)
@click.option("--self-layers", default=2, show_default=True)
@click.option("--hist-layers", default=0, show_default=True, help="self-attention layers over the history")
@click.option("--dropout", default=0.1, show_default=True)
@click.option("--eval-every", default=2000, show_default=True)
@click.option("--pos/--no-pos", "use_pos", default=True, show_default=True, help="train-only position/leak biases")
@click.option("--collab/--no-collab", default=False, show_default=True, help="collaborative inputs from *_c1.parquet")
@click.option("--leak-nuisance/--no-leak-nuisance", default=False, show_default=True, help="train-only leak_later bias")
@click.option("--v2/--no-v2", default=False, show_default=True, help="per-feed avito.features inputs from *_v2.parquet")
@click.option("--pop-c1", is_flag=True,
              help="inputs: log1p popularity in the other users' histories of the same split (*_c1.parquet pop_users / pop_hist)")
@click.option("--pop3", type=click.Choice(["", "all", "past"]), default="", show_default=True,
              help="density-matched window popularity inputs from *_c3.parquet")
@click.option("--seed", default=0, show_default=True)
@click.option("--loss", "loss_name", type=click.Choice(["listwise", "excl", "bce", "mix"]), default="listwise",
              show_default=True, help="softmax CE over the feed, the same per positive against negatives only (excl), "
              "pointwise BCE, or listwise + 0.5 BCE")
@click.option("--nuisance-f", default="", show_default=True,
              help="comma-separated f indices (1-5) hidden from the model and fed to a train-only tower, e.g. 1,2,3")
@click.option("--ema", default=0.0, show_default=True, help="decay of an exponential moving average of the weights "
              "used for evaluation and the saved model (0 = off)")
@click.option("--pos-context/--no-pos-context", default=False, show_default=True,
              help="train-only tower on position x feed context (size, cut-out share, history length)")
@click.option("--obs-dropout", default=0.0, show_default=True, help="dropout rate on the train-only position terms")
@click.option("--sim-bias/--no-sim-bias", default=False, show_default=True,
              help="add learned per-head scale x cosine(candidate, event) to the cross-attention logits")
@click.option("--time-context/--no-time-context", default=False, show_default=True, help="hour and weekend embeddings")
@click.option("--cat-loss", default=0.0, show_default=True,
              help="weight of a listwise loss restricted to the positives' categories (within-category ranking)")
@click.option("--ndcg-weight", default=0.0, show_default=True, help="weight of an ApproxNDCG term added to the loss")
@click.option("--ndcg-alpha", default=1.0, show_default=True, help="ApproxNDCG sigmoid sharpness")
@click.option("--hist-mask", default=0.0, show_default=True,
              help="share of history events replaced by a learned mask token in training")
@click.option("--mask-aux", default=0.0, show_default=True,
              help="weight of the masked-history-item InfoNCE loss (needs --hist-mask and --hist-layers >= 1)")
@click.option("--mask-cat", default=0.0, show_default=True,
              help="weight of the masked-history-event category cross-entropy (needs --hist-mask)")
@click.option("--hist-cl", default=0.0, show_default=True,
              help="weight of the sequence-level contrastive SSL loss over two masked views of the history")
@click.option("--save-snap-states", is_flag=True,
              help="save the snapshot weights (snap_states.pt, the last max(K, K2) evals) for honest MC-dropout / TTA later")
@click.option("--snap-evals-long", default=0, show_default=True,
              help="also save a longer snapshot average over the last K evaluations (*_snaplong.npy, snaplong_val in run.json)")
@click.option("--kd-extra", "kd_extra", multiple=True, type=click.Path(path_type=Path, exists=True),
              help="unlabeled split(s) (e.g. data/compact/test) trained by distillation only (Noisy Student); the teacher dir needs <split>_scores.npy")
@click.option("--kd-extra-times", default=1, show_default=True, help="how many times the --kd-extra splits enter every epoch")
@click.option("--drop-path", default=0.0, show_default=True, help="stochastic depth: per-feed residual-branch drop rate in every block (train only)")
@click.option("--pep-gates", is_flag=True, help="PEPNet-style category x user gates on candidate tokens and the head input")
@click.option("--type-aux", default=0.0, show_default=True,
              help="weight of the feedback-prediction loss (hidden event types of 15 % of history events, ARGUS)")
@click.option("--pointwise-cross", is_flag=True,
              help="cross (history) blocks add an unnormalized SiLU attention path (DIN / HSTU intensity), zero-init")
@click.option("--gated-attn/--no-gated-attn", default=False, show_default=True,
              help="sigmoid gates on attention values and outputs (ReST)")
@click.option("--seq-aux", default=0.0, show_default=True,
              help="weight of a listwise loss on a head over the history branch alone (ReST deep supervision)")
@click.option("--no-head-numeric", is_flag=True, help="the scoring head gets only the transformer output")
@click.option("--ctx-norm", is_flag=True, help="numeric inputs also as within-feed z-scores")
@click.option("--item-mlp", is_flag=True, help="2-layer MLP item tower instead of one linear map")
@click.option("--interleave", is_flag=True, help="cross (history) and self (candidates) blocks in turns: C S C S C")
@click.option("--co-attn", is_flag=True, help="history attends once to the feed's candidates before the cross blocks")
@click.option("--user-mlp", is_flag=True, help="2-layer MLP for the user embedding instead of one linear map")
@click.option("--item-mlp-cat", is_flag=True, help="MLP item tower over [vector, small category embedding]")
@click.option("--num-emb", default=0, show_default=True, help="periodic embeddings of the numeric inputs, K frequencies each (0: off)")
@click.option("--uv-prod", is_flag=True, help="element-wise product of the user and candidate vectors as a candidate input")
@click.option("--user-film", is_flag=True, help="FiLM of the candidate token by the user embedding: cand * (1 + gamma(u)) + beta(u), "
              "zero-initialised (user-conditioned candidate, 2026-11-14)")
@click.option("--ua-prod", default="", show_default=True, help="a:b (b - a = 128): element-wise product of the unit user embedding and "
              "the candidate's vector-view columns a:b (e.g. 64:192 = the multi audience) -> linear -> added to the candidate token "
              "(zero-initialised); needs --i2v-dir")
@click.option("--item-hidden", default=2, show_default=True, help="MLP item tower: hidden width as a multiple of d")
@click.option("--item-layers", default=2, show_default=True, help="MLP item tower: number of linear layers")
@click.option("--cross-head", default=0, show_default=True, help="DCN-v2 cross layers on the scoring-head input (0: off)")
@click.option("--user-tokens", default=1, show_default=True, help="split the user embedding into this many key tokens")
@click.option("--distill", "distill_dir", type=click.Path(path_type=Path, exists=True),
              help="teacher scores per train chunk: <dir>/<chunk name>_scores.npy (rescore_nn.py --score-split)")
@click.option("--distill-weight", default=1.0, show_default=True, help="weight of the KL to the teacher's in-feed softmax")
@click.option("--distill-temp", default=1.0, show_default=True, help="softmax temperature of the distillation KL")
@click.option("--distill-form", type=click.Choice(["softmax", "affine", "pl", "neg"]), default="softmax", show_default=True,
              help="teacher transform: softmax(t / T) KL, SDR's graded labels max(z(t) + shift, 0), Plackett-Luce, or "
                   "neg = softmax KL over the negatives only")
@click.option("--distill-shift", default=0.0, show_default=True, help="affine form: shift of the teacher's z-scores")
@click.option("--future-dir", type=click.Path(path_type=Path, exists=True),
              help="privileged teacher: scripts/build_future.py output (the user's events after each train feed)")
@click.option("--distill-gate", default=1.0, show_default=True,
              help="distill only this share of each batch's feeds with the lowest teacher-student KL (PSD gating; 1 = all)")
@click.option("--distill-skip-future", is_flag=True,
              help="privileged teacher: no distillation on feeds with future events (it would pull them to a teacher without them)")
@click.option("--online-teacher", "online_teachers", multiple=True, type=click.Path(path_type=Path, exists=True),
              help="run dirs scored on every training batch (frozen, eval mode) as the distillation target instead of "
                   "precomputed --distill logits: the teacher sees exactly the student's (augmented) batch")
@click.option("--aug-cand-drop", default=0.0, show_default=True,
              help="consistent augmentation (with --online-teacher): drop this share of each feed's candidates")
@click.option("--aug-hist-drop", default=0.0, show_default=True,
              help="consistent augmentation (with --online-teacher): drop this share of the history events")
@click.option("--recency-halflife", default=0.0, show_default=True,
              help="weight train feeds by 0.5 ** (age in days before the newest train feed / this), mean 1 (0 = off)")
@click.option("--reweight-to", type=click.Path(path_type=Path, exists=True),
              help="split dir (e.g. val): weight train feeds by p(cell) there / p(cell) in train, cell = (M bin, H bin)")
@click.option("--sid", "sid_path", type=click.Path(path_type=Path, exists=True),
              help="semantic-id codebooks (scripts/build_sid.py .npz): learned code embeddings added to item tokens")
@click.option("--mix-val-even", default=0, show_default=True,
              help="add the EVEN val feeds (val_a: randomized impressions, labels only, no nuisance / no KD) to every epoch this many times; judge such runs by val_b / snap_val_b only (CausE / DUB-style uniform data)")
@click.option("--mix-val-all", default=0, show_default=True,
              help="FINAL models only: add ALL val feeds (labels only, no nuisance / no KD) to every epoch this many times; "
                   "the val metrics of such a run are contaminated (judge it on the public LB)")
@click.option("--distill-anneal-to", default=1.0, show_default=True,
              help="teacher annealing (BAM, Clark et al. 2019): the KD weight falls linearly from --distill-weight to this fraction of it over training (1 = constant)")
@click.option("--post-contact-weight", default=1.0, show_default=True,
              help="weight of negatives shown after the feed's last contact in the listwise label loss (DBN: a satisfied user stops; 1 = off)")
@click.option("--snap-evals", default=0, show_default=True,
              help="also save val / test scores averaged (within-feed z) over the last K evaluations: *_snap.npy, snap_val in run.json")
@click.option("--end-bias/--no-end-bias", default=False, show_default=True,
              help="train-only bias by rank from the end of the production feed (0 = last item; logs end soon after a contact)")
@click.option("--match-aux", default=0.0, show_default=True,
              help="weight of an in-batch user <-> positive-item InfoNCE (AT4CTR-style match task; 0 = off)")
@click.option("--mask-separate", is_flag=True,
              help="decoupled SSL: mask the history only in an extra history-encoder pass for the SSL heads")
@click.option("--mask-recency", default=0.0, show_default=True,
              help="weight the masked-item InfoNCE by exp(-event index / this), favouring recent events (0: uniform)")
@click.option("--dup-types", is_flag=True, help="near-duplicate history counts by event type and source as inputs")
@click.option("--knrm", is_flag=True, help="kernel pooling of candidate-history similarities as numeric inputs")
@click.option("--pos-prior", default=-1.0, show_default=True,
              help="fix the train-only position bias at gamma * log(click rate by position / at 0) instead of "
              "learning it (the learned curve stays flat after position 4); < 0: learned")
@click.option("--fp32-head/--no-fp32-head", default=False, show_default=True, help="scoring head in fp32 in training too")
@click.option("--patience", default=0, show_default=True,
              help="stop after this many evaluations in a row without a new best val (0 = never)")
@click.option("--device", default="cuda", show_default=True)
@click.option("--max-minutes", default=0.0, show_default=True,
              help="stop training after this many minutes and score the best checkpoint (0: no limit)")
@click.option("--prefetch/--no-prefetch", default=False, show_default=True,
              help="read the next train chunk into the page cache while training on the current one (slow disks)")
@click.option("--optimizer", "optimizer_name", type=click.Choice(["adamw", "muon"]), default="adamw",
              show_default=True)
@click.option("--amp", type=click.Choice(["bf16", "fp16"]), default="bf16", show_default=True,
              help="autocast dtype in training; fp16 adds loss scaling (GPUs without bf16, e.g. Kaggle T4)")
@click.option("--i2v-dir", default="", show_default=True,
              help="dir with <split>_i2v.npz (frozen behavioural item vectors + row indices) added to item tokens; a comma "
                   "list of such dirs reads several vector views side by side (concatenated per batch, 'has' = any view)")
@click.option("--hist-age-dir", default="", show_default=True,
              help="dir with hist_bound_<split>.npy (history dating via f4): adds an event-age bucket embedding")
@click.option("--ssl-extra", default="", show_default=True,
              help="transductive SSL: comma list of val / test whose HISTORIES (no labels) add the masked-item loss")
@click.option("--ssl-extra-weight", default=1.0, show_default=True, help="weight of the extra SSL loss (times --mask-aux)")
@click.option("--ssl-extra-batch", default=0, show_default=True, help="feeds per extra SSL batch (0 = batch size // 4)")
@click.option("--init", "init_run", type=click.Path(path_type=Path, exists=True),
              help="start from this run's model.pt; its run.json architecture overrides the options above")
@click.option("--since", default="", help="train only on feeds from this day on (YYYY-MM-DD, Moscow time)")
@click.option("--until", default="", help="... and before this day (YYYY-MM-DD, Moscow time, exclusive)")
@click.option("--fge-epochs", default=0, show_default=True,
              help="fast geometric ensembling (Garipov et al., NeurIPS 2018): extra epochs after the schedule with a cyclic "
                   "cosine lr (--fge-cycles cycles from --fge-lr-max down to --fge-lr-min times the base lr); the raw weights "
                   "at each cycle end are scored on val / test and z-averaged into *_scores_fge.npy (0 = off; the regular "
                   "evaluations, snapshots and model.pt come from the main schedule only)")
@click.option("--fge-cycles", default=4, show_default=True)
@click.option("--fge-lr-max", default=0.3, show_default=True, help="FGE cycle start lr, share of the base lr")
@click.option("--fge-lr-min", default=0.02, show_default=True, help="FGE cycle end lr, share of the base lr")
@click.option("--end-by-page", is_flag=True,
              help="(needs --end-bias) one train-only end-of-feed bias table per regime of the feed's last shown "
                   "position (<= 29 / 30 / >= 31; research rounds 16-17, runs/proposals/r16_end_by_page.patch)")
@click.option("--feed-p-dir", default="", show_default=True,
              help="train only on feeds whose P(randomized) from <dir>/<split>_randp.npy (runs/proposals/r15_randomized_feeds.py) "
                   "lies in (--feed-p-min, --feed-p-max]: e.g. the randomized (val-like) train feeds for a domain fine-tune")
@click.option("--feed-p-min", default=-1.0, show_default=True)
@click.option("--feed-p-max", default=2.0, show_default=True)
@click.option("--feed-frac", default=1.0, show_default=True, help="keep this random share of the selected train feeds (seeded)")
@click.option("--holdout-randp", "holdout_randp", default="", show_default=True,
              help="held-out ruler (2026-11-16): never train on the feeds of the --train chunks whose P(randomized) from "
                   "<dir>/<chunk>_randp.npy is above --holdout-thr AND whose feed_id is even (r25_heldout_eval.heldout_feeds), on top of "
                   "the other feed selections; val / test / mixed-in val / --kd-extra splits untouched; recorded in run.json "
                   "(holdout_*). Score them with rescore_nn.py --heldout-randp and read pairs with runs/agents/ho_ruler_1116/ho_readout.py")
@click.option("--holdout-thr", "holdout_thr", default=0.5, show_default=True, help="(with --holdout-randp) the P(randomized) threshold")
@click.option("--stop-aux", default=0.0, show_default=True,
              help="weight of the stop-item auxiliary: on train feeds with >= 20 candidates the LAST displayed item, when it is "
                   "not a contact, is ranked first by a softmax CE on the nuisance-free relevance logits (research round 15; "
                   "needs positions, i.e. --end-bias)")
@click.option("--i2v-cos", "i2v_cos", default="", show_default=True,
              help="(with --i2v-dir) explicit cos(user embedding, candidate view vector) inputs, one per column range \"a:b\" of the concatenated view vector that lives in the user-embedding space, e.g. 64:192 = the audience part of a multi table")
@click.option("--i2v-age-mask", "i2v_age_mask", default="", show_default=True,
              help="TRAIN chunks only: keep probabilities of the behavioural vectors per listing-age bin 0-1 / 1-7 / 7-30 / >= 30 days "
                   "(e.g. 0.009,0.025,0.50,0.88 = test coverage / train coverage); masked rows read the 'no vector' row; val / test untouched")
@click.option("--i2v-hist-mask", "i2v_hist_mask", default="", show_default=True,
              help="TRAIN chunks only: keep probabilities of the history events' behavioural vectors per position bin 0 / 1-4 / 5-19 / 20-49 / "
                   "50-99 / 100+ (0 = newest; e.g. 0.657,0.688,0.757,0.842,0.918,1.0 = test / train coverage); val / test untouched")
@click.option("--xfeat-host", is_flag=True, help="keep the --xfeat-dir columns in pinned host RAM and ship only the batch rows to the GPU "
                                                  "(same values; frees 2 B x columns x chunk rows of GPU memory)")
@click.option("--i2v-hcos", "i2v_hcos", default="", show_default=True,
              help="(with --i2v-dir) explicit similarity of the candidate to the user's history inside a view: per column range \"a:b\" of the concatenated view vector, cos(candidate part, history-event part) over the events with a vector there -> max / mean / max over the first 10 / decayed max (4 inputs per range), e.g. 64:192 = the audience part of a multi table, 0:64 = its item2vec part")
@click.option("--i2v-fill", "i2v_fill", default="", show_default=True,
              help="(with --i2v-dir) A:B:lo — where view A (0-based) has no vector but view B has one, write B's vector into A's columns lo.. (ColdLLM-style pseudo-audience, e.g. 0:1:64 = exposure audience into a multi table's audience part); use with --i2v-flags >= 2 so the model sees which rows were filled")
@click.option("--i2v-loo", "i2v_loo", default="", show_default=True,
              help="(with --i2v-dir) comma list of view indices holding UNNORMALIZED exposure sums (build_pseudo_audience.py --numerator): the row's own user embedding is subtracted from candidate vectors (leave-own-feed-out) and the view is renormalized")
@click.option("--i2v-flags", default=1, show_default=True,
              help="(with --i2v-dir) has-vector flags: 1 = one shared flag (any view has a vector); k > 1 = a flag per "
                   "view for the first k views of the comma list (2 ** k embedding rows; research round 24)")
@click.option("--cold-adapter", "cold_adapter", default=0, show_default=True,
              help="K > 0: after every cross block, candidates without a behavioural vector add a gated mixture of K zero-init "
                   "expert MLPs (gate over the candidate's numeric inputs; MoE-IGR / GNP-style cold capacity; needs --i2v-dir)")
@click.option("--f5-head", "f5_head", default=0, show_default=True,
              help="H > 0: the f5 columns of --xfeat-dir enter ONLY through a residual head outside the distillation (2026-11-16): "
                   "they leave the main numeric input, and logits = base + MLP(H -> H/2 -> 1)(f5 columns, the other plain numeric inputs, "
                   "cold flag, log feed size), zero-init, fp32; KD and --stop-aux read the base logits only, the label losses and "
                   "inference the full ones (the f5-blind teacher cannot pull the f5 term; needs --xfeat-dir)")
@click.option("--f5-head-cols", "f5_head_cols", default="", show_default=True,
              help="(with --f5-head) a:b = the f5 columns among the --xfeat-dir columns (0-based, end exclusive); default all of them")
@click.option("--f5-head-in", "f5_head_in", type=click.Choice(["numeric", "static"]), default="numeric", show_default=True,
              help="(with --f5-head) what the head reads besides the f5 columns: all other plain numeric inputs, or only f1-f5 (T15s's)")
@click.option("--f5-head-token", "f5_head_token", is_flag=True,
              help="(with --f5-head) the head also reads the final candidate state, detached (content x f5 interactions; un-distils risk)")
@click.option("--distill-f5-mask", "distill_f5_mask", is_flag=True,
              help="per-candidate KD masking (2026-11-16, the simpler alternative to --f5-head): candidates whose --xfeat-dir column "
                   "--distill-f5-mask-col is > 0 (xfeat_f5r column 0 = the item has a later appearance) leave the KD softmax, so their "
                   "scores are trained by the labels only")
@click.option("--distill-f5-mask-col", "distill_f5_mask_col", default=0, show_default=True,
              help="(with --distill-f5-mask) the --xfeat-dir column (0-based) that marks candidates with f5 evidence")
@click.option("--key-mix", is_flag=True,
              help="ladder reading: every cross-attention block also reads the intermediate history states (zero-init mix, "
                   "OneTrans-style; research round 10)")
@click.option("--polish", is_flag=True,
              help="with --init: late-phase polishing — dropout 0 in every layer and no history masking (hence no masked-item "
                   "SSL) while continuing from the init weights (Layer 6 RecSys Challenge 2023; 'Dropout Reduces Underfitting')")
@click.option("--xfeat-dir", default="", show_default=True,
              help="dir with <split>_x.npy: extra per-candidate numeric inputs appended to the numeric features (e.g. exposure history)")
@click.option("--i2v-drop", default=0.0, show_default=True,
              help="vector dropout (with --i2v-dir): hide this share of candidate / history item vectors in training")
@click.option("--sam-rho", default=0.0, show_default=True,
              help="late-phase sharpness-aware minimization (Zhou et al., ICLR 2025, arXiv 2410.10373): radius of the "
                   "weight perturbation, 0 = off; two forward / backward passes per step once active (--sam-from)")
@click.option("--sam-from", default=0.8, show_default=True, help="share of all training steps after which SAM is on")
@click.option("--fast", is_flag=True,
              help="fewer device -> host syncs per step (fused AdamW, sync-free EMA, loss kept on the GPU, host-side "
                   "padding sizes, pinned index uploads, sync-free loss means): same math up to float rounding")
def main(train_paths, val_path, test_path, sample, out: Path, epochs, batch_size, lr, d, heads, cross_layers,
         self_layers, hist_layers, dropout, eval_every, use_pos, collab, leak_nuisance, v2, pop_c1, pop3, seed, loss_name,
         nuisance_f, ema, pos_context, obs_dropout, sim_bias, time_context, cat_loss, ndcg_weight, ndcg_alpha,
         hist_mask, mask_aux, mask_cat, hist_cl, gated_attn, seq_aux, no_head_numeric, ctx_norm, item_mlp, interleave, co_attn, user_mlp, item_mlp_cat, num_emb, uv_prod, mask_recency, mask_separate, sid_path, match_aux, end_bias, post_contact_weight, snap_evals, distill_anneal_to, mix_val_even, mix_val_all, item_hidden, item_layers, cross_head, user_tokens, distill_dir, distill_weight, distill_temp, distill_form, distill_shift, distill_gate, future_dir, distill_skip_future, online_teachers, aug_cand_drop, aug_hist_drop, recency_halflife, reweight_to, knrm,
         dup_types, pos_prior, fp32_head, patience, device, max_minutes, prefetch, optimizer_name, amp, init_run, since,
         until, fast, ssl_extra, ssl_extra_weight, ssl_extra_batch, hist_age_dir, i2v_dir, i2v_fill, i2v_loo, pointwise_cross, type_aux, pep_gates, drop_path, kd_extra, kd_extra_times, snap_evals_long, save_snap_states, fge_epochs, fge_cycles, fge_lr_max, fge_lr_min, key_mix, polish, xfeat_dir, i2v_drop, sam_rho, sam_from, end_by_page, i2v_flags, i2v_cos, i2v_hcos, xfeat_host, i2v_age_mask, i2v_hist_mask, cold_adapter, stop_aux, feed_p_dir, feed_p_min, feed_p_max, feed_frac, user_film, ua_prod,
         f5_head, f5_head_cols, distill_f5_mask, distill_f5_mask_col, f5_head_in, f5_head_token, holdout_randp, holdout_thr):
    if end_by_page and not end_bias:
        raise click.ClickException("--end-by-page needs --end-bias")
    if i2v_flags > 1 and (not i2v_dir or i2v_flags > len(i2v_dir.split(","))):
        raise click.ClickException("--i2v-flags k > 1 needs --i2v-dir with at least k views")
    if ua_prod and not i2v_dir:
        raise click.ClickException("--ua-prod needs --i2v-dir")
    if i2v_cos and not i2v_dir:
        raise click.ClickException("--i2v-cos needs --i2v-dir")
    if i2v_hcos and not i2v_dir:
        raise click.ClickException("--i2v-hcos needs --i2v-dir")
    if xfeat_host and not xfeat_dir:
        raise click.ClickException("--xfeat-host needs --xfeat-dir")
    if i2v_age_mask and not i2v_dir:
        raise click.ClickException("--i2v-age-mask needs --i2v-dir")
    if i2v_hist_mask and not i2v_dir:
        raise click.ClickException("--i2v-hist-mask needs --i2v-dir")
    avito_nn.XFEAT_ON_HOST = bool(xfeat_host)
    if i2v_fill and (not i2v_dir or len(i2v_dir.split(",")) < 2):
        raise click.ClickException("--i2v-fill needs --i2v-dir with at least two views")
    if stop_aux > 0 and not end_bias:
        raise click.ClickException("--stop-aux needs --end-bias (the batches carry the end-of-feed index only then)")
    if (f5_head > 0 or distill_f5_mask) and not xfeat_dir:
        raise click.ClickException("--f5-head / --distill-f5-mask need --xfeat-dir (the f5 columns)")
    if (f5_head_cols or f5_head_in != "numeric" or f5_head_token) and f5_head <= 0:
        raise click.ClickException("--f5-head-cols / --f5-head-in / --f5-head-token need --f5-head")
    if f5_head == 1:
        raise click.ClickException("--f5-head H needs H >= 2 (hidden widths H and H / 2)")
    if distill_f5_mask and distill_dir is None and not online_teachers:
        raise click.ClickException("--distill-f5-mask needs a distillation target (--distill or --online-teacher)")
    if distill_f5_mask and init_run is not None:  # --init swaps in the saved input flags after the xfeat column is located
        raise click.ClickException("--distill-f5-mask is not combined with --init")
    f5_cols, xfeat_lo = [], 0  # --f5-head / --distill-f5-mask: where the --xfeat-dir block sits among the numeric inputs
    if f5_head > 0 or distill_f5_mask:  # GpuSplit.batch order: f1-f5 + 6, knrm, dup, collab, v2, pop_c1, pop3, xfeat, i2v cos / hcos
        xfeat_lo = (N_NUMERIC + (N_KNRM if knrm else 0) + (N_DUP if dup_types else 0) + (len(COLLAB_INPUTS) if collab else 0)
                    + (len(V2_INPUTS) if v2 else 0) + (len(POP_C1_INPUTS) if pop_c1 else 0) + (len(POP3_INPUTS[pop3]) if pop3 else 0))
        xfeat_n = int(np.load(f"{xfeat_dir}/{Path(val_path).name}_x.npy", mmap_mode="r").shape[1])
        f5_lo, f5_hi = (int(v) for v in f5_head_cols.split(":")) if f5_head_cols else (0, xfeat_n)
        if not 0 <= f5_lo < f5_hi <= xfeat_n or not 0 <= distill_f5_mask_col < xfeat_n:
            raise click.ClickException(f"--f5-head-cols / --distill-f5-mask-col outside the {xfeat_n} --xfeat-dir columns")
        f5_cols = [xfeat_lo + f5_lo, xfeat_lo + f5_hi]
    holdout_paths, holdout_info = set(), {}
    if holdout_randp:  # held-out ruler: the feeds of the --train chunks that are never trained on (checked before anything is written)
        chunks = {}
        for path in sorted({Path(p).resolve() for p in train_paths}, key=lambda p: p.name):
            split = Split(path)
            held = heldout_feeds(split, holdout_randp, holdout_thr)
            sizes = np.diff(np.asarray(split.cand_off).astype(np.int64))
            ids = np.asarray(split.feed_id).astype("<i8")[held]
            chunks[path.name] = {"feeds": int(held.sum()), "of": int(split.n_feeds), "rows": int(sizes[held].sum()),
                                 "of_rows": int(sizes.sum()), "sha1": hashlib.sha1(ids.tobytes()).hexdigest()}
        holdout_paths = {Path(p).resolve() for p in train_paths}  # the --train chunks only (val / --kd-extra are appended later)
        holdout_info = {"holdout_randp": holdout_randp, "holdout_thr": holdout_thr,
                        "holdout_feeds": sum(c["feeds"] for c in chunks.values()), "holdout_rows": sum(c["rows"] for c in chunks.values()),
                        "holdout_chunks": chunks}
        print(json.dumps({k: v for k, v in holdout_info.items() if k != "holdout_chunks"}
                         | {"holdout_share_feeds": round(holdout_info["holdout_feeds"] / sum(c["of"] for c in chunks.values()), 5),
                            "holdout_share_rows": round(holdout_info["holdout_rows"] / sum(c["of_rows"] for c in chunks.values()), 5)}),
              flush=True)
        if init_run is not None:  # a fine-tune must not start from weights that were trained on the held-out feeds
            saved = json.loads((init_run / "run.json").read_text())
            seen = {Path(p).name for p in saved.get("train", [])}
            bad = [name for name, c in chunks.items()
                   if name in seen and saved.get("holdout_chunks", {}).get(name, {}).get("sha1") != c["sha1"]]
            if bad:
                raise click.ClickException(f"--holdout-randp with --init: {init_run} was trained on {bad} without this hold-out")
    if out.exists():
        raise click.ClickException(f"{out} exists")
    if sam_rho > 0 and ssl_extra:
        raise click.ClickException("--sam-rho does not support --ssl-extra (the extra SSL gradients would be dropped)")
    out.mkdir(parents=True)
    started = time.time()
    device = torch.device(device)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    generator = torch.Generator().manual_seed(seed)

    n_numeric = (N_NUMERIC + (len(COLLAB_INPUTS) if collab else 0) + (len(V2_INPUTS) if v2 else 0)
                 + (len(POP3_INPUTS[pop3]) if pop3 else 0) + (N_KNRM if knrm else 0) + (N_DUP if dup_types else 0)
                 + (len(POP_C1_INPUTS) if pop_c1 else 0)
                 + (int(np.load(f"{xfeat_dir}/{Path(val_path).name}_x.npy", mmap_mode="r").shape[1]) if xfeat_dir else 0)
                 + len([r for r in i2v_cos.split(",") if r.strip()])
                 + 4 * len([r for r in i2v_hcos.split(",") if r.strip()]))
    nuisance_idx = [int(k) - 1 for k in nuisance_f.split(",") if k.strip()]  # f_k is numeric column k-1
    # The architecture goes to run.json right away, so a run stopped early can still be fine-tuned or scored.
    architecture = {
        "d": d, "heads": heads, "cross_layers": cross_layers, "self_layers": self_layers, "hist_layers": hist_layers, "dropout": dropout,
        "collab": collab, "v2": v2, "pop3": pop3, "pop_c1": pop_c1, "n_numeric": n_numeric, "nuisance_idx": nuisance_idx,
        "pos_context": pos_context, "obs_dropout": obs_dropout, "sim_bias": sim_bias, "time_context": time_context,
        "fp32_head": fp32_head, "hist_mask": hist_mask, "mask_aux": mask_aux > 0, "mask_cat": mask_cat > 0,
        "hist_cl": hist_cl > 0,
        "gated_attn": gated_attn, "seq_aux": seq_aux > 0, "no_head_numeric": no_head_numeric,
        "ctx_norm": ctx_norm, "item_mlp": item_mlp, "knrm": knrm, "dup_types": dup_types, "interleave": interleave, "co_attn": co_attn, "user_mlp": user_mlp, "item_mlp_cat": item_mlp_cat, "num_emb": num_emb, "uv_prod": uv_prod, "mask_recency": mask_recency, "item_hidden": item_hidden, "item_layers": item_layers, "cross_head": cross_head, "user_tokens": user_tokens,
        "future": future_dir is not None, "mask_separate": mask_separate, "match_aux": match_aux > 0, "end_bias": end_bias, "hist_age": bool(hist_age_dir), "i2v": bool(i2v_dir), "pointwise_cross": pointwise_cross, "type_aux": type_aux > 0, "pep_gates": pep_gates, "drop_path": drop_path, **({"i2v_drop": i2v_drop} if i2v_drop > 0 else {}), **({"xfeat_dir": xfeat_dir} if xfeat_dir else {}), **({"key_mix": True} if key_mix else {}), **({"cold_adapter": cold_adapter} if cold_adapter > 0 else {}), **({"end_by_page": True} if end_by_page else {}), **({"i2v_flags": i2v_flags} if i2v_flags > 1 else {}), **({"i2v_cos": i2v_cos} if i2v_cos else {}), **({"i2v_hcos": i2v_hcos} if i2v_hcos else {}), **({"i2v_fill": i2v_fill} if i2v_fill else {}), **({"i2v_loo": i2v_loo} if i2v_loo else {}), **({"user_film": True} if user_film else {}), **({"ua_prod": ua_prod} if ua_prod else {}),
        **({"f5_head": f5_head, "f5_cols": f5_cols, **({"f5_head_in": f5_head_in} if f5_head_in != "numeric" else {}),
            **({"f5_head_token": True} if f5_head_token else {})} if f5_head > 0 else {}),
        "i2v_dim": sum(int(np.load(f"{view}/{Path(val_path).name}_i2v.npz")["table"].shape[1]) for view in i2v_dir.split(",")) if i2v_dir else 64,
        "sid_levels": [int(k) for k in np.load(sid_path)["levels"]] if sid_path else [],
    }
    if init_run is not None:
        saved = json.loads((init_run / "run.json").read_text())
        architecture.update({k: saved[k] for k in architecture if k in saved})
        collab, v2, pop3 = architecture["collab"], architecture["v2"], architecture["pop3"]
        knrm = architecture.get("knrm", False)
        dup_types = architecture.get("dup_types", False)
    (out / "run.json").write_text(json.dumps({"train": list(train_paths), **architecture, **holdout_info, "partial": True}, indent=2) + "\n")
    model = ranker_from_config(architecture).to(device)
    if sid_path is not None and init_run is None:  # codebook centroids into the model's buffers (saved with it)
        books = np.load(sid_path)
        with torch.no_grad():
            for level in range(len(architecture["sid_levels"])):
                getattr(model, f"sid_c{level}").copy_(torch.from_numpy(books[f"level{level}"]))
    if init_run is not None:
        model.load_state_dict(torch.load(init_run / "model.pt", map_location=device, weights_only=True))
    if polish:  # late-phase polishing: no dropout anywhere, no history masking (the masked-item SSL loss needs the mask)
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            if isinstance(module, torch.nn.MultiheadAttention):
                module.dropout = 0.0
        model.hist_mask = 0.0
    prior = None
    if pos_prior >= 0:
        prior = position_prior(train_paths, pos_prior)
        with torch.no_grad():
            model.pos_bias.weight[:, 0] = torch.tensor(prior, dtype=torch.float32, device=device)
        model.pos_bias.weight.requires_grad_(False)
        print("position prior at 0, 1, 4, 10, 30, 100, 200:", np.round(prior[[0, 1, 4, 10, 30, 100, 200]], 3),
              flush=True)
    avito_nn.SYNC_FREE = fast
    optimizers = make_optimizers(model, optimizer_name, lr, fused=fast and device.type == "cuda")
    teachers = []
    for run in online_teachers:  # frozen teacher models scored on the student's own batches
        teacher_model = ranker_from_config(json.loads((run / "run.json").read_text())).to(device)
        missing, unexpected = teacher_model.load_state_dict(
            torch.load(run / "model.pt", weights_only=True, map_location=device), strict=False)
        if unexpected or set(missing) - {"leak_bias"}:
            raise RuntimeError(f"{run}: checkpoint mismatch: missing {missing}, unexpected {unexpected}")
        teachers.append(teacher_model.eval().requires_grad_(False))
    if (aug_cand_drop > 0 or aug_hist_drop > 0) and not teachers:
        raise click.ClickException("--aug-* need --online-teacher (precomputed logits would not match the augmented input)")
    amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=amp == "fp16" and device.type == "cuda")
    averaged = None
    if ema > 0 and fast:
        averaged = FastEMA(model, ema)
    elif ema > 0:
        averaged = torch.optim.swa_utils.AveragedModel(
            model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema)
        )
    moscow = datetime.timezone(datetime.timedelta(hours=3))
    start_ts = int(datetime.datetime.fromisoformat(since).replace(tzinfo=moscow).timestamp()) if since else None
    end_ts = int(datetime.datetime.fromisoformat(until).replace(tzinfo=moscow).timestamp()) if until else None

    cell_weight = None
    if reweight_to is not None:  # importance weights: val / test feeds are longer, with shorter histories, than train's
        train_cells = sum(np.bincount(feed_cells(Split(path)), minlength=N_CELLS) for path in train_paths)
        target_cells = np.bincount(feed_cells(Split(reweight_to)), minlength=N_CELLS)
        ratio = (target_cells / target_cells.sum()) / np.maximum(train_cells / train_cells.sum(), 1e-12)
        cell_weight = np.clip(ratio, 0.25, 4.0)
        cell_weight /= (cell_weight * train_cells).sum() / train_cells.sum()  # mean weight over train feeds = 1
        print(json.dumps({"cell_weight": cell_weight.round(3).tolist()}), flush=True)

    t_max, recency_norm = 0, 1.0
    if recency_halflife > 0:  # recent train days are closer to val / test in time
        stamps = [np.asarray(Split(path).timestamp).astype(np.int64) for path in train_paths]
        t_max = max(int(s.max()) for s in stamps)
        raw = np.concatenate([0.5 ** ((t_max - s) / (recency_halflife * 86400)) for s in stamps])
        recency_norm = float(raw.mean())
        print(json.dumps({"recency_halflife": recency_halflife, "oldest_weight": round(float(raw.min()) / recency_norm, 3),
                          "newest_weight": round(1 / recency_norm, 3)}), flush=True)

    def chunk_feed_weight(split: Split) -> torch.Tensor | None:
        """Per-feed loss weights of a train chunk (cells and / or recency), None = all 1."""
        weight = None if cell_weight is None else cell_weight[feed_cells(split)].astype(np.float64)
        if recency_halflife > 0:
            ts = np.asarray(split.timestamp).astype(np.int64)
            recency = 0.5 ** ((t_max - ts) / (recency_halflife * 86400)) / recency_norm
            weight = recency if weight is None else weight * recency
        return None if weight is None else torch.from_numpy(weight.astype(np.float32))

    def selected(split: Split) -> torch.Tensor | None:
        """Feeds of the --since/--until window (None = all); the val split as training data = its even feeds."""
        if mix_val_all > 0 and Path(split.path).resolve() == Path(val_path).resolve():
            return None
        if mix_val_even > 0 and Path(split.path).resolve() == Path(val_path).resolve():
            return torch.arange(0, split.n_feeds, 2)
        held = heldout_feeds(split, holdout_randp, holdout_thr) if Path(split.path).resolve() in holdout_paths else None
        if start_ts is None and end_ts is None and not feed_p_dir and feed_frac >= 1.0 and held is None:
            return None
        ts = np.asarray(split.timestamp).astype(np.int64)
        keep = np.ones(len(ts), dtype=bool)
        if start_ts is not None:
            keep &= ts >= start_ts
        if end_ts is not None:
            keep &= ts < end_ts
        if feed_p_dir:  # domain selection by the randomized-feed detector (2026-11-14)
            prob = np.load(f"{feed_p_dir}/{Path(split.path).name}_randp.npy")
            keep &= (prob > feed_p_min) & (prob <= feed_p_max)
        if feed_frac < 1.0:
            keep &= np.random.default_rng(seed + 7).random(len(ts)) < feed_frac
        if held is not None:  # --holdout-randp: the held-out ruler feeds are never trained on
            keep &= ~held
        return torch.from_numpy(np.flatnonzero(keep))

    def n_selected(path) -> int:
        split = Split(path)
        feeds = selected(split)
        return split.n_feeds if feeds is None else len(feeds)

    if mix_val_even > 0 and mix_val_all > 0:
        raise click.ClickException("--mix-val-even and --mix-val-all are exclusive")
    if mix_val_even > 0 or mix_val_all > 0:
        train_paths = tuple(train_paths) + (val_path,) * (mix_val_even + mix_val_all)
    if kd_extra:
        if distill_dir is None or any(not (Path(distill_dir) / f"{Path(p).name}_scores.npy").exists() for p in kd_extra):
            raise click.ClickException("--kd-extra needs --distill with <split>_scores.npy for every extra split")
        train_paths = tuple(train_paths) + tuple(kd_extra) * kd_extra_times
    total = epochs * sum(math.ceil(n_selected(p) / batch_size) for p in train_paths)
    print(f"{total} steps", flush=True)
    warmup = max(1, min(1000, total // 10))
    schedules = [torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(s, total) / total)))
    ) for optimizer in optimizers]

    val_split = Split(val_path)
    val = GpuSplit(val_split, device, collab=collab, v2=v2, pop3=pop3, knrm=knrm, dup_types=dup_types, pop_c1=pop_c1, hist_age_dir=hist_age_dir or None, i2v_dir=i2v_dir or None, xfeat_dir=xfeat_dir or None, i2v_cos=i2v_cos, i2v_fill=i2v_fill, i2v_loo=i2v_loo, i2v_hcos=i2v_hcos)
    val.sync_free = fast
    ssl_sources, ssl_gen = [], torch.Generator().manual_seed(seed + 7919)  # own generator: the train batches stay paired
    for name in [x for x in ssl_extra.split(",") if x]:
        if model.mask_head is None:
            raise click.UsageError("--ssl-extra needs the masked-item head (--mask-aux > 0)")
        if name == "val":
            ssl_sources.append(val)
        elif name == "test":
            extra_split = GpuSplit(Split(test_path), device, collab=collab, v2=v2, pop3=pop3, knrm=knrm, dup_types=dup_types,
                                   pop_c1=pop_c1, hist_age_dir=hist_age_dir or None, i2v_dir=i2v_dir or None, xfeat_dir=xfeat_dir or None, i2v_cos=i2v_cos, i2v_fill=i2v_fill, i2v_loo=i2v_loo, i2v_hcos=i2v_hcos)
            extra_split.sync_free = fast
            ssl_sources.append(extra_split)
        else:
            raise click.UsageError(f"--ssl-extra: unknown split {name}")
    ssl_batch = ssl_extra_batch or max(1, batch_size // 4)
    val_off, val_target = np.asarray(val_split.cand_off), np.asarray(val_split.cand_target)
    odd = np.arange(val_split.n_feeds) % 2 == 1
    history, best, step, running, stale = [], -1.0, 0, [], 0
    snapshots = collections.deque(maxlen=max(snap_evals, snap_evals_long, 1))
    fge_states = []  # raw weights at the end of each FGE cycle (after the main schedule)
    fge_cycle = max(1, round(total / epochs * fge_epochs) // max(fge_cycles, 1)) if fge_epochs else 1

    def evaluate(tag: str):
        nonlocal best, stale
        scored = averaged.module if averaged is not None else model
        per_feed = ndcg_per_feed(val_off, val_target, predict(scored, val, 2 * batch_size))
        mean_loss = (float(torch.stack(running).float().mean()) if fast else float(np.mean(running))) if running else None
        record = {"step": step, "tag": tag, "loss": mean_loss,
                  "val": float(per_feed.mean()), "val_b": float(per_feed[odd].mean()),
                  "minutes": round((time.time() - started) / 60, 1)}
        history.append(record)
        if snap_evals > 0:
            snapshots.append({k: v.detach().to("cpu", copy=True) for k, v in scored.state_dict().items()})
        running.clear()
        print(json.dumps(record), flush=True)
        if record["val"] > best:
            best, stale = record["val"], 0
            torch.save(scored.state_dict(), out / "model.pt")
        else:
            stale += 1
            if patience and stale >= patience:
                raise StopTraining(f"{patience} evaluations without a new best ({tag})")

    def train_epochs():
        nonlocal step
        for epoch in range(epochs + fge_epochs):
            order = torch.randperm(len(train_paths), generator=generator).tolist()
            for position, index in enumerate(order):
                if prefetch and position + 1 < len(order):
                    warm(train_paths[order[position + 1]])
                loading = time.time()
                split = Split(train_paths[index])
                chunk = GpuSplit(split, device, collab=collab, leak=leak_nuisance, v2=v2, pop3=pop3, knrm=knrm,
                                 future_dir=future_dir, pop_c1=pop_c1,
                                 dup_types=dup_types, hist_age_dir=hist_age_dir or None, i2v_dir=i2v_dir or None, xfeat_dir=xfeat_dir or None, i2v_cos=i2v_cos, i2v_fill=i2v_fill, i2v_loo=i2v_loo, i2v_hcos=i2v_hcos,
                                 i2v_age_mask=i2v_age_mask, i2v_hist_mask=i2v_hist_mask)
                if chunk.i2v_age_mask_kept is not None or chunk.i2v_hist_mask_kept is not None:
                    print(json.dumps({"chunk": split.path.name, "age_mask_kept": chunk.i2v_age_mask_kept,
                                      "hist_mask_kept": chunk.i2v_hist_mask_kept}), flush=True)
                chunk.sync_free = fast
                teacher = None
                if distill_dir is not None and (distill_dir / f"{Path(train_paths[index]).name}_scores.npy").exists():
                    teacher = torch.from_numpy(np.load(distill_dir / f"{Path(train_paths[index]).name}_scores.npy")
                                               .astype(np.float32)).to(device)
                feed_weight = chunk_feed_weight(split)
                chunk_start, chunk_step = time.time(), step
                if epoch == 0:  # load vs step time per chunk (slow disks / GPUs, e.g. Kaggle)
                    print(json.dumps({"chunk": Path(train_paths[index]).name, "load_s": round(chunk_start - loading, 1)}),
                          flush=True)
                for feeds in chunk.batches(batch_size, shuffle=True, generator=generator, feeds=selected(split)):
                    batch = chunk.batch(feeds)
                    if aug_cand_drop > 0:  # the same batch goes to the online teacher: consistent augmentation
                        drop = (torch.rand(batch["cand_mask"].shape, device=device) < aug_cand_drop) & batch["cand_mask"]
                        drop &= batch["cand_mask"].sum(1, keepdim=True) > 2
                        batch["cand_mask"] = batch["cand_mask"] & ~drop
                        batch["target"] = batch["target"] * batch["cand_mask"]
                    if aug_hist_drop > 0:
                        batch["hist_mask"] = batch["hist_mask"] & ~(
                            torch.rand(batch["hist_mask"].shape, device=device) < aug_hist_drop)
                    online = None
                    if teachers:
                        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
                            zs = []
                            for teacher_model in teachers:
                                teacher_model(batch)
                                r = teacher_model.relevance.float()
                                real = batch["cand_mask"].float()
                                count = real.sum(1, keepdim=True).clamp(min=1)
                                mean = (r * real).sum(1, keepdim=True) / count
                                std = ((((r - mean) * real) ** 2).sum(1, keepdim=True) / count).sqrt().clamp(min=1e-6)
                                zs.append((r - mean) / std)
                            online = torch.stack(zs).mean(0)
                    weight = None if feed_weight is None else feed_weight[feeds].to(device)
                    distill_w = weight
                    if distill_skip_future and chunk.fut_off is not None:
                        no_future = ((chunk.fut_off[1:] - chunk.fut_off[:-1]) == 0)[feeds.to(device)].float()
                        distill_w = no_future if weight is None else weight * no_future
                    if ssl_sources:  # labels-free masked-item loss on val / test histories (transductive SSL): own forward and
                        for optimizer in optimizers:  # backward first, so its activations are freed before the main batch's
                            optimizer.zero_grad(set_to_none=True)
                        source = ssl_sources[step % len(ssl_sources)]
                        extra = source.batch(torch.randint(source.n_feeds, (ssl_batch,), generator=ssl_gen))
                        with torch.autocast("cuda", dtype=amp_dtype):
                            model(extra, nuisance=False)
                        if model.aux_loss is not None:
                            scaler.scale(ssl_extra_weight * mask_aux * model.aux_loss).backward()
                        del extra
                    def compute_loss():
                        with torch.autocast("cuda", dtype=amp_dtype):
                            logits = model(batch, nuisance=use_pos)
                        has_labels = "target" in batch
                        if not has_labels:  # --kd-extra chunk: distillation (and SSL) only
                            loss = logits.float().sum() * 0.0
                        elif loss_name == "bce":
                            loss = pointwise_loss(logits, batch["target"], batch["cand_mask"])
                        else:
                            label_logits = logits
                            if post_contact_weight < 1.0 and "after" in batch:  # exp(logit) * w for post-contact negatives
                                label_logits = logits + math.log(max(post_contact_weight, 1e-4)) * batch["after"].float()
                            loss = (listwise_excl_loss(label_logits, batch["target"]) if loss_name == "excl"
                                    else listwise_loss(label_logits, batch["target"], weight))
                            if loss_name == "mix":
                                loss = loss + 0.5 * pointwise_loss(logits, batch["target"], batch["cand_mask"])
                        if cat_loss > 0 and has_labels:
                            loss = loss + cat_loss * within_category_loss(logits, batch["target"], batch["cand_cat"],
                                                                          batch["cand_mask"])
                        if stop_aux > 0 and has_labels and "end" in batch:  # base logits: no --f5-head term (= relevance without it)
                            loss = loss + stop_aux * stop_item_loss(model.relevance_base, batch["end"], batch["target"], batch["cand_mask"])
                        if model.seq_logits is not None and has_labels:
                            loss = loss + seq_aux * listwise_loss(model.seq_logits, batch["target"])
                        if model.aux_loss is not None:
                            loss = loss + mask_aux * model.aux_loss
                        if model.aux_cat_loss is not None:
                            loss = loss + mask_cat * model.aux_cat_loss
                        if model.aux_type_loss is not None:
                            loss = loss + type_aux * model.aux_type_loss
                        if model.aux_cl_loss is not None:
                            loss = loss + hist_cl * model.aux_cl_loss
                        if model.aux_match_loss is not None:
                            loss = loss + match_aux * model.aux_match_loss
                        if ndcg_weight > 0 and has_labels:
                            loss = loss + ndcg_weight * approx_ndcg_loss(logits, batch["target"], batch["cand_mask"], ndcg_alpha)
                        if teacher is not None or online is not None:
                            target_logits = online if online is not None else teacher[batch["rows"]]
                            kd_weight = distill_weight * (1.0 - (1.0 - distill_anneal_to) * min(step / max(total, 1), 1.0))
                            kd_cands = batch["cand_mask"]
                            if distill_f5_mask:  # candidates with f5 evidence leave the KD softmax (labels only)
                                kd_cands = kd_cands & ~(batch["numeric"][..., xfeat_lo + distill_f5_mask_col] > 0)
                            # base logits: the --f5-head term (if any) gets no KD gradient (= relevance without it)
                            loss = loss + kd_weight * distill_loss(model.relevance_base, target_logits,
                                                                        kd_cands, distill_temp, distill_form,
                                                                        distill_shift, distill_w, batch.get("target"), distill_gate)
                        return loss

                    loss = compute_loss()
                    if not ssl_sources:  # (with --ssl-extra the gradients were zeroed before the extra backward)
                        for optimizer in optimizers:
                            optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    if sam_rho > 0 and step >= sam_from * total:
                        perturbation = sam_perturb(model, sam_rho, scaler)
                        if perturbation is not None:  # gradients at w + e (one more forward / backward), then back to w
                            for optimizer in optimizers:
                                optimizer.zero_grad(set_to_none=True)
                            loss = compute_loss()
                            scaler.scale(loss).backward()
                            with torch.no_grad():
                                for param, e in perturbation:
                                    param.sub_(e)
                    for optimizer in optimizers:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    for optimizer in optimizers:
                        scaler.step(optimizer)
                    scaler.update()
                    for schedule in schedules:
                        schedule.step()
                    if fge_epochs and step + 1 >= total:  # FGE phase: cyclic cosine lr for the next step (max -> min per cycle)
                        t = (step + 1 - total) % fge_cycle
                        frac = fge_lr_min + (fge_lr_max - fge_lr_min) * 0.5 * (1 + math.cos(math.pi * t / fge_cycle))
                        for optimizer in optimizers:
                            for group in optimizer.param_groups:
                                group["lr"] = group["initial_lr"] * frac
                    if averaged is not None:
                        averaged.update_parameters(model)
                    running.append(loss.detach() if fast else loss.item())
                    step += 1
                    if fge_epochs and step > total and (step - total) % fge_cycle == 0:
                        fge_states.append({k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()})
                    if step % eval_every == 0 and (not fge_epochs or step <= total):
                        evaluate(f"epoch{epoch}")
                    if max_minutes and time.time() - started > 60 * max_minutes:
                        evaluate(f"epoch{epoch}-timeout")
                        raise StopTraining(f"time limit of {max_minutes} min")
                if epoch == 0:
                    print(json.dumps({"chunk_steps": step - chunk_step, "train_s": round(time.time() - chunk_start, 1)}),
                          flush=True)
                del chunk
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if not fge_epochs or epoch < epochs:
                evaluate(f"epoch{epoch}-end")

    try:
        train_epochs()
    except StopTraining as stop:
        print(f"stopped at step {step}: {stop}", flush=True)

    all_states = list(snapshots) if snap_evals > 0 else []
    snap_report, snap_states = {}, all_states[-snap_evals:] if snap_evals > 0 else []
    long_states = all_states[-snap_evals_long:] if snap_evals_long > 0 else []
    if save_snap_states and all_states:
        torch.save(all_states, out / "snap_states.pt")
    if snap_states:
        val_feed = np.repeat(np.arange(len(val_off) - 1), np.diff(val_off))
        acc = np.zeros(int(val_off[-1])); acc_long = np.zeros(int(val_off[-1]))
        first_short = len(all_states) - len(snap_states)
        for i, state in enumerate(all_states):
            if i < len(all_states) - len(long_states) and i < first_short:
                continue
            model.load_state_dict(state)
            z = feed_zscore(val_feed, val_off, predict(model, val, 2 * batch_size))
            if i >= first_short:
                acc += z
            if i >= len(all_states) - len(long_states):
                acc_long += z
        if long_states:
            long_val = (acc_long / len(long_states)).astype(np.float32)
            np.save(out / "val_scores_snaplong.npy", long_val)
            per_long = ndcg_per_feed(val_off, val_target, long_val)
        snap_val_scores = (acc / len(snap_states)).astype(np.float32)
        np.save(out / "val_scores_snap.npy", snap_val_scores)
        per = ndcg_per_feed(val_off, val_target, snap_val_scores)
        snap_report = {"snap_evals": len(snap_states), "snap_val": float(per.mean()), "snap_val_a": float(per[~odd].mean()),
                       "snap_val_b": float(per[odd].mean()),
                       "last_val": history[-1]["val"] if history else None,
                       "mean_last_val": float(np.mean([h["val"] for h in history[-len(snap_states):]])) if history else None}
        if long_states:
            snap_report.update({"snaplong_evals": len(long_states), "snaplong_val": float(per_long.mean()),
                                "snaplong_val_a": float(per_long[~odd].mean()), "snaplong_val_b": float(per_long[odd].mean())})
        print(json.dumps(snap_report), flush=True)
    fge_report = {}
    if fge_states:
        if save_snap_states:
            torch.save(fge_states, out / "fge_states.pt")
        val_feed_f = np.repeat(np.arange(len(val_off) - 1), np.diff(val_off))
        acc_f = np.zeros(int(val_off[-1])); singles = []
        for state in fge_states:
            model.load_state_dict(state)
            z = feed_zscore(val_feed_f, val_off, predict(model, val, 2 * batch_size))
            singles.append(float(ndcg_per_feed(val_off, val_target, z).mean()))
            acc_f += z
        fge_val_scores = (acc_f / len(fge_states)).astype(np.float32)
        np.save(out / "val_scores_fge.npy", fge_val_scores)
        per_f = ndcg_per_feed(val_off, val_target, fge_val_scores)
        fge_report = {"fge_states": len(fge_states), "fge_cycle_steps": fge_cycle, "fge_val": float(per_f.mean()),
                      "fge_val_a": float(per_f[~odd].mean()), "fge_val_b": float(per_f[odd].mean()), "fge_single_vals": singles}
        print(json.dumps(fge_report), flush=True)
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    val_scores = predict(model, val, 2 * batch_size)
    np.save(out / "val_scores.npy", val_scores)
    np.save(out / "val_ndcg_per_feed.npy", ndcg_per_feed(val_off, val_target, val_scores))
    del val
    test_split = Split(test_path)
    test_data = GpuSplit(test_split, device, collab=collab, v2=v2, pop3=pop3, knrm=knrm, dup_types=dup_types,
                         pop_c1=pop_c1, hist_age_dir=hist_age_dir or None, i2v_dir=i2v_dir or None, xfeat_dir=xfeat_dir or None, i2v_cos=i2v_cos, i2v_fill=i2v_fill, i2v_loo=i2v_loo, i2v_hcos=i2v_hcos)
    test_data.sync_free = fast
    test_scores = predict(model, test_data, 2 * batch_size)
    np.save(out / "test_scores.npy", test_scores)
    if snap_states:
        test_off_s = np.asarray(test_split.cand_off)
        test_feed = np.repeat(np.arange(len(test_off_s) - 1), np.diff(test_off_s))
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        acc = np.zeros(int(test_off_s[-1])); acc_long = np.zeros(int(test_off_s[-1]))
        first_short = len(all_states) - len(snap_states)
        for i, state in enumerate(all_states):
            if i < len(all_states) - len(long_states) and i < first_short:
                continue
            model.load_state_dict(state)
            z = feed_zscore(test_feed, test_off_s, predict(model, test_data, 2 * batch_size))
            if i >= first_short:
                acc += z
            if i >= len(all_states) - len(long_states):
                acc_long += z
        np.save(out / "test_scores_snap.npy", (acc / len(snap_states)).astype(np.float32))
        if long_states:
            np.save(out / "test_scores_snaplong.npy", (acc_long / len(long_states)).astype(np.float32))
        model.load_state_dict(best_state)
    if fge_states:
        test_off_f = np.asarray(test_split.cand_off)
        test_feed_f = np.repeat(np.arange(len(test_off_f) - 1), np.diff(test_off_f))
        keep_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        acc_f = np.zeros(int(test_off_f[-1]))
        for state in fge_states:
            model.load_state_dict(state)
            acc_f += feed_zscore(test_feed_f, test_off_f, predict(model, test_data, 2 * batch_size))
        np.save(out / "test_scores_fge.npy", (acc_f / len(fge_states)).astype(np.float32))
        model.load_state_dict(keep_state)
    test_off = np.asarray(test_split.cand_off)
    write_submission(
        np.repeat(np.asarray(test_split.feed_id), np.diff(test_off)), np.asarray(test_split.cand_item),
        rank_scores(test_off, test_scores), out / "submission.parquet", Path(sample),
    )
    report = {"train": [str(p) for p in train_paths], **architecture, "init": str(init_run or ""), "since": since, "until": until,
              "amp": amp, "optimizer": optimizer_name, "fast": fast, **({"xfeat_host": True} if xfeat_host else {}), **({"i2v_age_mask": i2v_age_mask} if i2v_age_mask else {}), **({"i2v_hist_mask": i2v_hist_mask} if i2v_hist_mask else {}), "epochs": epochs, "batch_size": batch_size, "lr": lr,
              "use_pos": use_pos, "leak_nuisance": leak_nuisance, "ema": ema, "loss": loss_name,
              "ndcg_weight": ndcg_weight, "ndcg_alpha": ndcg_alpha, "cat_loss": cat_loss, "mask_aux_weight": mask_aux, **({"polish": True} if polish else {}), "mask_cat_weight": mask_cat, "type_aux_weight": type_aux,
              "hist_cl_weight": hist_cl, "seq_aux_weight": seq_aux, "distill": str(distill_dir) if distill_dir else None, "distill_weight": distill_weight, "distill_temp": distill_temp, "distill_form": distill_form, "distill_shift": distill_shift, "reweight_to": str(reweight_to) if reweight_to else None, "recency_halflife": recency_halflife, "match_aux_weight": match_aux, "future_dir": str(future_dir) if future_dir else None, "sid": str(sid_path) if sid_path else None, "distill_skip_future": distill_skip_future, "distill_gate": distill_gate, "ssl_extra": ssl_extra, "hist_age_dir": hist_age_dir, "i2v_dir": i2v_dir, "ssl_extra_weight": ssl_extra_weight, "ssl_extra_batch": ssl_batch if ssl_extra else 0,
              "online_teachers": [str(r) for r in online_teachers], "aug_cand_drop": aug_cand_drop, "aug_hist_drop": aug_hist_drop,
              "pos_prior": pos_prior, "pos_prior_curve": None if prior is None else np.round(prior[:60], 4).tolist(), "patience": patience, "max_minutes": max_minutes, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()), "best_val": best, "post_contact_weight": post_contact_weight, "distill_anneal_to": distill_anneal_to, "mix_val_even": mix_val_even, "mix_val_all": mix_val_all, "kd_extra": [str(p) for p in kd_extra], "kd_extra_times": kd_extra_times, "sam_rho": sam_rho, "sam_from": sam_from, **({"stop_aux": stop_aux} if stop_aux > 0 else {}), **({"distill_f5_mask_col": distill_f5_mask_col} if distill_f5_mask else {}), **({"feed_p_dir": feed_p_dir, "feed_p_min": feed_p_min, "feed_p_max": feed_p_max} if feed_p_dir else {}), **({"feed_frac": feed_frac} if feed_frac < 1.0 else {}), **holdout_info, **({"fge_epochs": fge_epochs, "fge_cycles": fge_cycles, "fge_lr_max": fge_lr_max, "fge_lr_min": fge_lr_min, **fge_report} if fge_epochs else {}), "val_contaminated": mix_val_all > 0, **snap_report,
              "history": history, "minutes": round((time.time() - started) / 60, 1)}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
