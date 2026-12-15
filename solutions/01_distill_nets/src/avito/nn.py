"""Listwise neural ranker: candidates attend to the user's history, then to each other.

GpuSplit keeps every array of a converted split (avito.io) on the GPU, including its
embedding table, and assembles padded batches of whole feeds there. With knrm=True the numeric
inputs also get kernel pooling over the candidate-history similarities (K-NRM, Xiong et al. 2017):
log soft counts of history events at similarity levels from 0.35 to 0.99, per recency window,
plus same-category counts per window. Ranker scores
all candidates of a feed jointly. Train-only "nuisance" terms are added to the logits
of train feeds: a learned position bias (production order) and a bias for leak_later
(the item shows up in a later history of the same user). They soak up label effects
that do not exist at inference, so val/test scores use neither.

Optional parts (all off by default, so older checkpoints load unchanged):
- pos_context: a train-only tower on position × feed context (feed size, share of positions
  cut out by the seen-item filter, rank among kept candidates, history length, anonymity):
  the click-by-position curve depends strongly on feed size, which one bias per position misses;
- obs_dropout: dropout on the position terms, so they cannot absorb relevance that the
  production ranker put into the order (Zhang et al., KDD 2023, "observation dropout");
- sim_bias: cosine(candidate, event) times a learned per-head scale added to the logits of
  the candidate→history attention (early fusion of the strongest raw signal);
- time_context: hour (MSK) and weekend embeddings added to candidate and user tokens;
- fp32_head: the scoring head runs in fp32 under autocast as well;
- hist_mask: in training, this share of the real history events gets a learned mask token
  instead of its item and category (event type, source and recency stay): augmentation;
- mask_aux: the history encoder also predicts the masked items (InfoNCE against the other
  masked items of the batch, cosine / 0.1), like BERT4Rec; the loss is left in `aux_loss`;
- mask_cat: the masked events' categories are predicted as well (cross-entropy over the 64 codes;
  category choice is the main headroom), left in `aux_cat_loss`;
- pep_gates: PEPNet-style personalization gates (Chang et al. KDD 2023; cf. STAR, CIKM 2021, for multi-domain data):
  2 · sigmoid(W [category embedding, user vector]) scales the candidate tokens (EPNet) and the scoring-head input (PPNet)
  per candidate category and user — 53 very different verticals share one network otherwise; zero-init W = identity;
- i2v_drop: vector dropout for students with item-vector inputs — in training this share of candidate / history item
  vectors is hidden (zero vector, has = 0, exactly the "no vector" input), so the model leans less on vector availability
  (2026-11-12: vector students rank positives WITHOUT a vector worse than content-only students; test has fewer vectors)
- drop_path: stochastic depth on every transformer block — in training each residual branch is dropped per feed with this
  probability and rescaled by 1 / (1 - p) (Noisy Student: a noised student can surpass its clean ensemble teacher);
- type_aux: feedback prediction (ARGUS, arXiv 2507.15994): an extra history-encoder pass in which 15 % of the events
  have their event type and source hidden (index 0, unused by the data); a linear head predicts the hidden type
  (view / contact / ...) from the item and its context; cross-entropy left in `aux_type_loss`;
- hist_cl: sequence-level contrastive SSL (CL4SRec / DuoRec style): a second pass of the history encoder over
  a differently masked copy of the history (other dropout as well); the mean-pooled history states of the two
  views of a user are pulled together against the other users of the batch (InfoNCE, τ 0.1), in `aux_cl_loss`;
- gated_attn: sigmoid gates on the attention values and output (ReST, arXiv 2609.01240: lets
  attention down-weight noisy behavior events);
- pointwise_cross: the cross (candidate -> history) blocks add an unnormalized attention path, SiLU(q·k) / 32 summed
  over the keys through its own zero-init output map (DIN, arXiv 1706.06978; HSTU, arXiv 2402.17152: the softmax
  normalizes away HOW MANY history events match the candidate, the pointwise path keeps that intensity);
- seq_aux: a training-only head scores candidates from what the cross layers took from the
  history alone (deep supervision of the sequence branch against "sequence starvation", ReST);
  its logits (with the position terms) are left in `seq_logits` for an auxiliary listwise loss;
- no_head_numeric: the scoring head sees only the transformer output, not the numeric inputs
  again (they still enter the candidate tokens): one shortcut around the history branch less;
- ctx_norm: the numeric inputs also enter as within-feed z-scores ("contextual normalization",
  a key trick of impression rankers, e.g. the RecSys Challenge 2024 FeatureSalad team);
- item_mlp: the item tower (shared by candidates and history events) is a 2-layer MLP instead of
  one linear map, so the matching space can bend away from Avito's embedding geometry;
- f5_head H: the f5 dynamics enter ONLY through a residual head outside the distillation (2026-11-16):
  the numeric columns f5_cols (the --xfeat-dir block) leave the main path, and logits = base + f5_head(x) with x = those
  columns + the candidate's other plain numeric inputs (f5_head_in "numeric"; "static" = f1..f5 only, T15s's inputs) + cold
  flag (no vector in any view, with i2v) + log feed size [+ the detached final candidate state, f5_head_token]; a zero-init
  MLP H -> H / 2 -> 1 in fp32. At init the model is exactly the model without those inputs. `relevance_base` (= relevance
  when the head is off) is what train_nn.py distils and gives to the stop-item auxiliary, so the f5-blind teacher never pulls
  the f5 term; the label losses and inference use the full logits. Why: at the CE + w * KD optimum a student keeps only
  1 / (1 + w) of what the teacher cannot see (w = 2 -> 1/3; measured 0.30 of T15s for the f5 students).
"""

from __future__ import annotations

import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import polars as pl

from avito.io import Split

EMB = 128
N_CATEGORIES = 64
N_EVENT_TYPES = 11
N_EVENT_SOURCES = 32
MAX_HISTORY = 256
MAX_POS = 302
I2V_DIM = 64  # frozen behavioural item vectors (item2vec over all histories), see --i2v-dir
I2V_ON_HOST = True  # keep the vector tables (≈ 2.4 GB per train chunk) in host RAM; only the batch rows go to the GPU
I2V_HOST_DEVICES = ("cuda",)  # device types that use the host tables (tests add "cpu" to exercise that path)
XFEAT_ON_HOST = False  # train_nn.py --xfeat-host (2026-11-15): --xfeat-dir columns stay in pinned host RAM, only the batch rows
                       # go to the device (same values; saves 2 B x columns x chunk rows of GPU memory, e.g. 0.56 GB for 9 columns)
HIST_AGE_EDGES_H = (1, 3, 6, 12, 24, 48, 96, 168, 336, 720)  # upper bound of a history event's age (hours) -> bucket 1..11
N_HIST_AGE = len(HIST_AGE_EDGES_H) + 2  # 0 = unknown (the item never appeared as a candidate anywhere)
END_BUCKETS = 8  # train-only end-of-feed bias: rank from the feed's last shown item (0 = last), 7 = 7 or more
END_PAGE_EDGES = (30, 31)  # end_by_page: regimes by the feed's last shown position. <= 29: the feed ends two items AFTER
# the contact (third from the end is a contact in 34-67 %, the last item in < 1 %); 30 = exactly one full page (13 % / 13 %);
# >= 31: the feed ends AT the contact (last item 45 % at 31, 30 % at 60, 16 % at 290+)
FUTURE_STEPS = 32  # privileged future events per feed (scripts/build_future.py --future)
# train_nn.py --fast: loss reductions without boolean indexing (each one is a device -> host sync that stops the CPU
# from queueing the next kernels); equal up to float rounding, so off by default (old runs stay reproducible)
SYNC_FREE = False
# Kernel pooling (K-NRM): narrow kernels at the top, where the click lift is (×2 at 0.9–0.95, ×4 above 0.98).
KNRM_MU = (0.35, 0.55, 0.65, 0.75, 0.82, 0.875, 0.925, 0.965, 0.99)
KNRM_SIGMA = (0.1, 0.05, 0.05, 0.05, 0.03, 0.025, 0.025, 0.015, 0.01)
KNRM_WINDOWS = ((0, 3), (3, 10), (10, 50), (50, 10_000))  # history positions (0 = newest)
N_KNRM = (len(KNRM_MU) + 1) * len(KNRM_WINDOWS)
# Near-duplicates (similarity >= 0.95) in the history by event type and by the most common event sources: the model
# over-scores near-duplicates of type-7 events (pred/true 1.31) and under-scores type 2 (0.80).
DUP_SIM = 0.95
DUP_SOURCES = (0, 1, 2, 3, 4, 7)
N_DUP = (N_EVENT_TYPES - 1) + len(DUP_SOURCES)
NUM_EMB_SIGMA, NUM_EMB_DIM = 4.0, 8  # periodic numeric embeddings: frequency scale (inputs in [0, 1]), width
N_NUMERIC = 11  # f1..f5, missing flag, u_cos, hs_max, hs_mean, hs_max10, hs_dmax97
F5_HEAD_STATIC = 5  # f5_head_in "static": the first numeric inputs the head also reads (f1..f5, T15s's static inputs)
COLLAB_INPUTS = ["pop_users", "pop_hist", "it_log_n", "it_ctr", "it_coec", "it_age_first_h", "it_age_last_h"]
# popularity in the histories of other users of the same split only (allowed test-wide aggregate; train rows: over train)
POP_C1_INPUTS = ["pop_users", "pop_hist"]


V2_INPUTS = [  # per-feed features from avito.features (no train/test coverage mismatch, unlike collab)
    "cat_cnt", "cat_share", "cat_first", "cat_rank", "cat_cnt10", "cat_cnt50", *[f"cat_cnt_et{t}" for t in range(1, 11)],
    "hs_top5", "hs_wmean", "hs_centroid", "hs_cnt80", "hs_cnt90", "hs_best_k", "hs_first70", "hs_first80", "hs_first90",
    *[f"hs_max_et{t}" for t in range(1, 11)],
]


POP3_INPUTS = {  # density-matched window popularity (scripts/build_popularity.py, *_c3.parquet)
    "all": ["pop3_w12", "pop3_w48", "pop3_past24", "pop3_past48", "pop3_next24", "pop3_w48_rk", "pop3_past48_rk"],
    "past": ["pop3_past24", "pop3_past48", "pop3_past48_rk"],  # no information from after the feed
}


def pop3_inputs(path, mode: str) -> np.ndarray:
    columns = POP3_INPUTS[mode]
    frame = pl.read_parquet(path, columns=columns)
    return frame.select(pl.col(c) if c.endswith("_rk") else pl.col(c).log1p() for c in columns).to_numpy().astype(np.float32)


def v2_inputs(path) -> np.ndarray:
    """Selected avito.features columns (*_v2.parquet) scaled for the network."""
    counts = ["cat_cnt", "cat_cnt10", "cat_cnt50", *[f"cat_cnt_et{t}" for t in range(1, 11)], "hs_cnt80", "hs_cnt90"]
    recency = ["cat_first", "hs_best_k", "hs_first70", "hs_first80", "hs_first90"]
    frame = pl.read_parquet(path, columns=V2_INPUTS)
    return frame.select(
        *(pl.col(c).fill_nan(None).fill_null(0).log1p() for c in counts),
        *((pl.col(c).fill_nan(None).fill_null(256) / 256) for c in recency),
        (pl.col("cat_rank").fill_nan(None).fill_null(64) / 64),
        pl.col("cat_share"),
        *(pl.col(c).fill_nan(None).fill_null(0) for c in ("hs_top5", "hs_wmean", "hs_centroid")),
        *(pl.col(f"hs_max_et{t}").fill_nan(None).fill_null(-1) for t in range(1, 11)),
    ).to_numpy().astype(np.float32)


def collab_inputs(path) -> np.ndarray:
    """Collaborative features (avito.collab, *_c1.parquet) scaled for the network."""
    frame = pl.read_parquet(path, columns=COLLAB_INPUTS)
    return frame.select(
        pl.col("pop_users").log1p(),
        pl.col("pop_hist").log1p(),
        pl.col("it_log_n"),
        pl.col("it_ctr") * 20,
        pl.col("it_coec").log(),
        *((pl.col(c).fill_nan(None).log1p() / 5).fill_null(-1.0) for c in ("it_age_first_h", "it_age_last_h")),
    ).to_numpy().astype(np.float32)


def pop_c1_inputs(path) -> np.ndarray:
    """log1p of the split-wide history popularity columns of *_c1.parquet (POP_C1_INPUTS)."""
    frame = pl.read_parquet(path, columns=POP_C1_INPUTS)
    return frame.select(pl.col(c).fill_nan(None).fill_null(0.0).clip(lower_bound=0).log1p() for c in POP_C1_INPUTS
                        ).to_numpy().astype(np.float32)


def _npz_mapped(path: str, keys: tuple[str, ...]) -> list[np.ndarray]:
    """Members of an uncompressed .npz (np.savez) as copy-on-write memory maps: processes that read the same file share
    one copy in the page cache (four multi-vector students hold one ≈ 52 GB set of tables instead of four; 2026-11-14,
    126 GB box). The values are the stored ones, so batches are bit-identical to np.load; compressed members are read."""
    out = []
    with zipfile.ZipFile(path) as archive, open(path, "rb") as handle:
        for key in keys:
            info = archive.getinfo(f"{key}.npy")
            if info.compress_type != zipfile.ZIP_STORED:
                with np.load(path) as z:
                    out.append(z[key])
                continue
            handle.seek(info.header_offset)
            local = handle.read(30)  # zip local file header; its name / extra lengths locate the member's data
            name_len, extra_len = struct.unpack("<HH", local[26:30])
            handle.seek(info.header_offset + 30 + name_len + extra_len)
            version = np.lib.format.read_magic(handle)
            read_header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, fortran, dtype = read_header(handle)
            out.append(np.memmap(path, dtype=dtype, mode="c", shape=shape, offset=handle.tell(), order="F" if fortran else "C"))
    return out


AGE_MASK_F4_ANCHOR = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 1.0])   # f4 -> listing age (round 21 / hm5 mapping)
AGE_MASK_LOG_DAYS = np.log(np.array([0.01, 0.11, 0.52, 2.25, 6.2, 30.0, 124.0, 588.0, 3000.0]))
AGE_MASK_EDGES_DAYS = (1.0, 7.0, 30.0)                                                    # bins 0-1 / 1-7 / 7-30 / >= 30 days


def age_mask_keep(f4: np.ndarray, keep: tuple, seed_name: str) -> np.ndarray:
    """--i2v-age-mask (2026-11-15): per candidate row, True = keep its behavioural vector. Train tables come from the whole train
    period, so young train listings carry vectors from their own future (rows with a vector, randomized train / val / test:
    < 1 d 0.233 / 0.007 / 0.002, 1-7 d 0.473 / 0.078 / 0.012, 7-30 d 0.596 / 0.431 / 0.298, >= 30 d 0.666 / 0.604 / 0.586);
    keeping each train row with p(age bin) = test / train makes 'no vector' mean 'new listing' in train as on test.
    Deterministic per split (seeded by the split name)."""
    age = np.exp(np.interp(np.nan_to_num(np.asarray(f4, np.float64), nan=0.5), AGE_MASK_F4_ANCHOR, AGE_MASK_LOG_DAYS))
    p = np.asarray(keep, np.float64)[np.searchsorted(np.asarray(AGE_MASK_EDGES_DAYS), age, side="right")]
    return np.random.default_rng(zlib.crc32(seed_name.encode()) ^ 0x5EED).random(len(p)) < p


HIST_MASK_EDGES = (1, 5, 20, 50, 100)   # history position bins 0 / 1-4 / 5-19 / 20-49 / 50-99 / 100+ (0 = newest event)


def hist_mask_keep(hist_off: np.ndarray, keep: tuple, seed_name: str) -> np.ndarray:
    """--i2v-hist-mask (2026-11-15, peer session's numbers): per history event, True = keep its behavioural vector. Recent history
    items on test are often new listings without vectors (coverage at position 0: randomized train 0.789, val 0.576, test 0.518),
    on train the tables span the whole period; keeping each train event with p(position bin) = test / train matches the coverage by
    position (not by item age: history items carry no f4). Deterministic per split."""
    off = np.asarray(hist_off).astype(np.int64)
    pos = np.arange(int(off[-1])) - np.repeat(off[:-1], np.diff(off))
    p = np.asarray(keep, np.float64)[np.searchsorted(np.asarray(HIST_MASK_EDGES), pos, side="right")]
    return np.random.default_rng(zlib.crc32(seed_name.encode()) ^ 0x415E).random(len(p)) < p


def _gpu(array, device, dtype=None) -> torch.Tensor:
    tensor = torch.from_numpy(np.array(array))
    return tensor.to(device=device, dtype=dtype) if dtype is not None else tensor.to(device)


class GpuSplit:
    """A converted split on the GPU; `batch(feeds)` returns padded tensors of those feeds."""

    def __init__(self, split: Split, device: torch.device, collab: bool = False, leak: bool = False,
                 features_dir: str = "data/features", v2: bool = False, pop3: str = "", knrm: bool = False,
                 dup_types: bool = False, future_dir: str | None = None, pop_c1: bool = False,
                 hist_age_dir: str | None = None, i2v_dir: str | None = None, xfeat_dir: str | None = None,
                 i2v_cos: str = "", i2v_fill: str = "", i2v_fill_only: bool = False, i2v_loo: str = "",
                 i2v_hcos: str = "", i2v_age_mask: str = "", i2v_hist_mask: str = ""):
        self.device = device
        self.knrm = knrm
        self.dup_types = dup_types
        self.n_feeds = split.n_feeds
        self.i2v_views = []  # per view: (table, cand_idx, hist_idx, index of its zero "no vector" row, history all empty)
        # explicit cos(user embedding, candidate view vector) per column range "a:b" of the concatenated view vector that lives in
        # the user-embedding space (audience / exposure-audience views); appended to the numeric inputs (2026-11-14)
        self.i2v_cos = [tuple(int(v) for v in r.split(":")) for r in i2v_cos.split(",") if r.strip()] if i2v_cos else []
        if self.i2v_cos and not i2v_dir:
            raise ValueError("i2v_cos needs i2v_dir")
        # explicit similarity of the candidate to the user's HISTORY inside a view (2026-11-15): per column range "a:b" of the
        # concatenated view vector, cos(candidate part, history-event part) over the history events that have a vector in that
        # range, aggregated like the content-space inputs (max, mean, max over the first 10 events, max with the 0.97 decay);
        # a candidate without a vector there, or no history event with one, gives 0. Four inputs per range, appended after
        # the --i2v-cos ones. Empty = off (inputs unchanged).
        self.i2v_hcos = [tuple(int(v) for v in r.split(":")) for r in i2v_hcos.split(",") if r.strip()] if i2v_hcos else []
        if self.i2v_hcos and not i2v_dir:
            raise ValueError("i2v_hcos needs i2v_dir")
        # "A:B:lo" (2026-11-14, ColdLLM-style pseudo-audience): where view A has no vector but view B has one, view B's vector
        # is written into view A's columns lo .. lo + dim(B); the has-bits stay as they are (A absent, B present), so a model
        # with per-view flags can tell the filled rows apart. Empty = off (inputs unchanged).
        self.i2v_fill = tuple(int(v) for v in i2v_fill.split(":")) if i2v_fill else None
        # fill_only: view B serves only as the fill source — its columns are dropped from the vector input (its has-bit stays),
        # so a model trained on view A alone reads filled rows as rows with a vector (zero-training test of the fill)
        self.i2v_fill_only = bool(i2v_fill_only)
        if self.i2v_fill_only and self.i2v_fill is None:
            raise ValueError("i2v_fill_only needs i2v_fill")
        # i2v_loo "v[,w]" (2026-11-14): those views hold UNNORMALIZED user-embedding sums (e.g. scripts/build_pseudo_audience.py
        # --numerator: sum of the unit user embeddings of the feeds that showed the item + lam x a clean prior); per batch the
        # row's own unit user embedding is subtracted from CANDIDATE vectors (its feed is always one of the item's exposures:
        # leave-own-feed-out) and every vector of the view is renormalized; zero rows stay zero
        self.i2v_loo = [int(v) for v in i2v_loo.split(",") if v.strip()] if i2v_loo else []
        # optional per-row flag `cand_loo` in a LOO view's npz (scripts/build_expaud_faithful.py, 2026-11-15): the row's own feed is
        # inside the stored sum only where it is True, so the own user embedding is subtracted only there (absent = every row)
        self.i2v_loo_mask = {}
        # train-only age-structured vector masking (train_nn.py passes it to the TRAIN chunks only): keep probabilities per listing-age
        # bin 0-1 / 1-7 / 7-30 / >= 30 days; masked candidate rows point at each view's "no vector" row
        self.i2v_age_mask = tuple(float(v) for v in i2v_age_mask.split(",")) if i2v_age_mask else None
        if self.i2v_age_mask is not None and (not i2v_dir or len(self.i2v_age_mask) != 4):
            raise ValueError("i2v_age_mask needs i2v_dir and four keep probabilities")
        age_keep = (age_mask_keep(np.asarray(split.cand_f)[:, 3], self.i2v_age_mask, split.path.name)
                    if self.i2v_age_mask is not None else None)
        self.i2v_age_mask_kept = None if age_keep is None else float(age_keep.mean())
        self.i2v_hist_mask = tuple(float(v) for v in i2v_hist_mask.split(",")) if i2v_hist_mask else None
        if self.i2v_hist_mask is not None and (not i2v_dir or len(self.i2v_hist_mask) != len(HIST_MASK_EDGES) + 1):
            raise ValueError(f"i2v_hist_mask needs i2v_dir and {len(HIST_MASK_EDGES) + 1} keep probabilities")
        hist_keep = hist_mask_keep(split.hist_off, self.i2v_hist_mask, split.path.name) if self.i2v_hist_mask is not None else None
        self.i2v_hist_mask_kept = None if hist_keep is None else float(hist_keep.mean())
        if self.i2v_loo and not i2v_dir:
            raise ValueError("i2v_loo needs i2v_dir")
        if self.i2v_fill is not None and (not i2v_dir or len(self.i2v_fill) != 3):
            raise ValueError("i2v_fill needs i2v_dir and the form A:B:lo")
        if i2v_dir:  # per split: table of the items' behavioural vectors (+ a zero row for "no vector") and row indices;
            # a comma list of table dirs reads several vector views side by side (2026-11-13): per batch their vectors are
            # concatenated in the order given and "has a vector" = any view has one — the same inputs as a
            # scripts/build_multi_tables.py table of those models, without building (and storing) that table
            self.i2v_host = I2V_ON_HOST and device.type in I2V_HOST_DEVICES
            for view_dir in i2v_dir.split(","):
                path = f"{view_dir}/{split.path.name}_i2v.npz"
                if self.i2v_host:  # two d192 students per 24 GB GPU only fit without the tables on the device; memory-
                    # mapped, so the students of one box share the tables in the page cache
                    arrays = _npz_mapped(path, ("table", "cand_idx", "hist_idx"))
                else:
                    with np.load(path) as z:
                        arrays = [z[key] for key in ("table", "cand_idx", "hist_idx")]
                missing = int(arrays[0].shape[0] - 1)
                if age_keep is not None:  # masked rows -> the "no vector" row of this view (a private copy of cand_idx)
                    masked_idx = np.array(arrays[1]); masked_idx[~age_keep] = missing
                    arrays = [arrays[0], masked_idx, arrays[2]]
                if hist_keep is not None:  # masked history events -> the "no vector" row (a private copy of hist_idx)
                    masked_hist = np.array(arrays[2]); masked_hist[~hist_keep] = missing
                    arrays = [arrays[0], arrays[1], masked_hist]
                parts = ([torch.from_numpy(np.ascontiguousarray(a)) for a in arrays] if self.i2v_host
                         else [_gpu(a, device) for a in arrays])
                # a candidate-only view (build_i2v_tables.py CAND_ONLY=1): no history row has a vector -> its history
                # columns are zeros made on the device per batch instead of gathered (and shipped) as zero rows
                hist_empty = bool((np.asarray(arrays[2]) == missing).all())
                self.i2v_views.append((*parts, missing, hist_empty))
                view_no = len(self.i2v_views) - 1
                if view_no in self.i2v_loo:
                    with zipfile.ZipFile(path) as archive:
                        has_loo_flag = "cand_loo.npy" in archive.namelist()
                    if has_loo_flag:
                        loo_flag = (_npz_mapped(path, ("cand_loo",))[0] if self.i2v_host else np.load(path)["cand_loo"])
                        self.i2v_loo_mask[view_no] = torch.from_numpy(np.ascontiguousarray(loo_flag)) if self.i2v_host else _gpu(loo_flag, device)
            if self.i2v_fill is not None:
                a, b, lo = self.i2v_fill
                if not (0 <= a < len(self.i2v_views) and 0 <= b < len(self.i2v_views) and a != b):
                    raise ValueError(f"i2v_fill views {a}:{b} out of range for {len(self.i2v_views)} views")
                if lo + self.i2v_views[b][0].shape[1] > self.i2v_views[a][0].shape[1]:
                    raise ValueError("i2v_fill: view B does not fit into view A at that offset")
        self.hist_age = None
        if hist_age_dir:  # per history event: bucket of the upper bound of its age (scripts: history dating via f4)
            bound = np.load(f"{hist_age_dir}/hist_bound_{split.path.name}.npy")
            edges = np.asarray(HIST_AGE_EDGES_H, dtype=np.float64) * 3600.0
            ids = np.where(np.isfinite(bound), 1 + np.searchsorted(edges, bound, side="right"), 0).astype(np.int8)
            self.hist_age = _gpu(ids, device)
        self.cand_off = _gpu(split.cand_off, device)
        self.hist_off = _gpu(split.hist_off, device)
        self.cand_emb = _gpu(split.cand_emb, device)
        self.cand_cat = _gpu(split.cand_cat, device)
        self.cand_f = _gpu(split.cand_f, device)
        self.target = _gpu(split.cand_target, device, torch.float32) if split.has("cand_target") else None
        self.pos = _gpu(split.cand_pos, device) if split.has("cand_pos") else None
        self.end = None
        self.end_page = None
        if split.has("cand_pos"):  # in train logs the feed ends soon after a contact: last / third-from-last CTR ≈ 18 % vs ≈ 2 %
            off = np.asarray(split.cand_off).astype(np.int64)
            counts = np.diff(off)
            feed = np.repeat(np.arange(len(counts)), counts)
            order = np.lexsort((np.asarray(split.cand_pos), feed))
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order)) - off[:-1][feed[order]]
            self.end = torch.from_numpy(np.minimum(counts[feed] - 1 - rank, END_BUCKETS - 1).astype(np.int8)).to(device)
            last_pos = np.zeros(len(counts), dtype=np.int64)
            np.maximum.at(last_pos, feed, np.asarray(split.cand_pos).astype(np.int64))
            regime = np.searchsorted(np.asarray(END_PAGE_EDGES), last_pos[feed], side="right")  # per candidate: its feed's regime
            self.end_page = torch.from_numpy(regime.astype(np.int8)).to(device)
        self.after = None
        if split.has("cand_pos") and split.has("cand_target"):  # DBN: shown after the feed's last contact (likely unseen)
            off = np.asarray(split.cand_off).astype(np.int64)
            counts = np.diff(off)
            feed = np.repeat(np.arange(len(counts)), counts)
            pos = np.asarray(split.cand_pos).astype(np.int64)
            positive = np.asarray(split.cand_target) > 0
            last = np.full(len(counts), np.iinfo(np.int64).max)
            has = np.zeros(len(counts), dtype=bool); has[feed[positive]] = True
            last[has] = -1
            np.maximum.at(last, feed[positive], pos[positive])
            self.after = torch.from_numpy(pos > last[feed]).to(device)
        self.hist_emb = _gpu(split.hist_emb, device)
        self.hist_cat = _gpu(split.hist_cat, device)
        self.hist_et = _gpu(split.hist_etype, device)
        self.hist_es = _gpu(split.hist_esrc, device)
        self.user = _gpu(split.user_emb, device, torch.float32)
        # Row E is an all-zero vector used for missing embeddings (-1) and padding.
        # Filled in place (no torch.cat copy: on a 15 GB T4 the transient second copy of a 3.7 GB table ran out of memory)
        rows = split.emb.shape[0]
        self.emb = torch.zeros(rows + 1, EMB, dtype=torch.int8, device=device)
        self.emb[:rows].copy_(torch.from_numpy(np.ascontiguousarray(split.emb)))
        self.inv_norm = torch.zeros(rows + 1, device=device)
        self.inv_norm[:rows].copy_(torch.from_numpy(np.asarray(split.emb_inv_norm, dtype=np.float32)))
        self.sizes = (self.cand_off[1:] - self.cand_off[:-1]).cpu()
        self.hist_sizes = (self.hist_off[1:] - self.hist_off[:-1]).cpu()
        self.sync_free = False  # train_nn.py --fast: padding sizes from the host copies, pinned index uploads
        self.decay = 0.97 ** torch.arange(MAX_HISTORY, device=device, dtype=torch.float32)
        extra = f"{features_dir}/{split.path.name}_c1.parquet"
        self.collab = _gpu(collab_inputs(extra), device) if collab else None
        self.v2 = _gpu(v2_inputs(f"{features_dir}/{split.path.name}_v2.parquet"), device) if v2 else None
        self.pop3 = _gpu(pop3_inputs(f"{features_dir}/{split.path.name}_c3.parquet", pop3), device) if pop3 else None
        self.pop_c1 = _gpu(pop_c1_inputs(f"{features_dir}/{split.path.name}_c1.parquet"), device) if pop_c1 else None
        # extra per-candidate numeric inputs (e.g. exposure history, scripts/build_exposure.py): <dir>/<split>_x.npy, appended last;
        # with XFEAT_ON_HOST the float16 columns stay in host RAM (pinned on CUDA) and batch() ships only the batch rows
        self.xfeat_host = bool(xfeat_dir) and XFEAT_ON_HOST and device.type in I2V_HOST_DEVICES
        if not xfeat_dir:
            self.xfeat = None
        elif self.xfeat_host:
            xfeat_cpu = torch.from_numpy(np.array(np.load(f"{xfeat_dir}/{split.path.name}_x.npy"))).to(dtype=torch.float16)
            self.xfeat = xfeat_cpu.pin_memory() if device.type == "cuda" else xfeat_cpu
        else:
            self.xfeat = _gpu(np.load(f"{xfeat_dir}/{split.path.name}_x.npy"), device, torch.float16)
        self.leak = _gpu(pl.read_parquet(extra, columns=["leak_later"])["leak_later"].to_numpy(), device) if leak else None
        self.anon = _gpu(np.asarray(split.user_id) == 0, device)
        self.fut_off = None
        future = None if future_dir is None else Path(future_dir) / split.path.name
        if future is not None and (future / "fut_off.npy").exists():  # privileged teacher inputs (train chunks only)
            vec = np.load(future / "fut_vec.npy")
            n = len(vec)  # row n: an all-zero padding event
            self.fut_off = _gpu(np.load(future / "fut_off.npy"), device)
            self.fut_vec = torch.zeros(n + 1, EMB, dtype=torch.int8, device=device)
            self.fut_vec[:n].copy_(torch.from_numpy(vec))
            norm = np.sqrt((vec.astype(np.float32) ** 2).sum(1))
            self.fut_inv = _gpu(np.append(np.where(norm > 0, 1 / np.maximum(norm, 1e-6), 0), 0).astype(np.float32), device)
            self.fut_cat, self.fut_et, self.fut_es, self.fut_step = (
                _gpu(np.append(np.load(future / f"fut_{name}.npy"), 0), device) for name in ("cat", "etype", "esrc", "step"))
        moscow = np.asarray(split.timestamp).astype(np.int64) + 3 * 3600
        self.hour = _gpu((moscow // 3600) % 24, device)
        self.weekend = _gpu((moscow // 86400 + 3) % 7 >= 5, device)  # 1970-01-01 was a Thursday

    def _vectors(self, index: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        index = torch.where(valid & (index >= 0), index, self.emb.shape[0] - 1).long()
        return self.emb[index].float() * self.inv_norm[index].unsqueeze(-1)

    @torch.no_grad()
    def batch(self, feeds: torch.Tensor) -> dict[str, torch.Tensor]:
        sync_free = self.sync_free and not feeds.is_cuda
        if sync_free:  # same tensors, but no device -> host round trips (int(m.max()), pageable index copies)
            m_max, h_max = int(self.sizes[feeds].max()), int(self.hist_sizes[feeds].max())
            feeds = (feeds.pin_memory() if self.device.type == "cuda" else feeds).to(self.device, non_blocking=True)
        else:
            feeds = feeds.to(self.device)
        c0 = self.cand_off[feeds]
        m = self.cand_off[feeds + 1] - c0
        steps = torch.arange(m_max if sync_free else int(m.max()), device=self.device)
        cand_mask = steps[None] < m[:, None]
        rows = torch.where(cand_mask, c0[:, None] + steps[None], 0)
        cand_vec = self._vectors(self.cand_emb[rows], cand_mask)

        h0 = self.hist_off[feeds]
        h = self.hist_off[feeds + 1] - h0
        steps_h = torch.arange(max(h_max if sync_free else int(h.max()), 1), device=self.device)
        hist_mask = steps_h[None] < h[:, None]
        events = torch.where(hist_mask, h0[:, None] + steps_h[None], 0)
        hist_emb = self.hist_emb[events]
        hist_vec = self._vectors(hist_emb, hist_mask)

        user = self.user[feeds]
        user = user / user.norm(dim=1, keepdim=True).clamp(min=1e-6)
        u_cos = torch.einsum("bmd,bd->bm", cand_vec, user)
        sims = torch.einsum("bmd,bhd->bmh", cand_vec, hist_vec)
        with_vec = hist_mask & (hist_emb >= 0)
        n_vec = with_vec.sum(1).clamp(min=1)[:, None]
        masked = sims.masked_fill(~with_vec[:, None], -2.0)
        hs_max = masked.max(2).values
        hs_mean = (sims * with_vec[:, None]).sum(2) / n_vec
        hs_max10 = masked[:, :, :10].max(2).values
        hs_dmax = (sims.clamp(min=0) * self.decay[: sims.shape[2]] * with_vec[:, None]).max(2).values
        no_history = (~with_vec.any(1))[:, None]
        hs_max = hs_max.masked_fill(no_history, 0.0)
        hs_max10 = torch.where(hs_max10 > -2.0, hs_max10, 0.0)
        missing = (self.cand_emb[rows] < 0).float()
        parts = [self.cand_f[rows], torch.stack([missing, u_cos, hs_max, hs_mean, hs_max10, hs_dmax], dim=-1)]
        if self.knrm:
            parts.append(self._kernels(sims, with_vec, hist_mask, self.cand_cat[rows], self.hist_cat[events]))
        if self.dup_types:
            dup = (sims >= DUP_SIM) & with_vec[:, None, :]
            etype, esrc = self.hist_et[events].long(), self.hist_es[events].long()
            counts = [(dup & (etype == t)[:, None, :]).sum(2) for t in range(1, N_EVENT_TYPES)]
            counts += [(dup & (esrc == s)[:, None, :]).sum(2) for s in DUP_SOURCES]
            parts.append(torch.log1p(torch.stack(counts, dim=-1).float()))
        if self.collab is not None:
            parts.append(self.collab[rows])
        if self.v2 is not None:
            parts.append(self.v2[rows])
        if self.pop_c1 is not None:
            parts.append(self.pop_c1[rows])
        if self.pop3 is not None:
            parts.append(self.pop3[rows])
        if self.xfeat is not None:
            if self.xfeat_host:  # gather the batch rows on the host, then ship them
                parts.append(self.xfeat[rows.cpu()].to(rows.device, non_blocking=True).float())
            else:
                parts.append(self.xfeat[rows].float())
        numeric = torch.cat(parts, dim=-1)
        out = {
            "cand_vec": cand_vec, "cand_cat": self.cand_cat[rows].long(), "numeric": numeric, "cand_mask": cand_mask,
            "hist_vec": hist_vec, "hist_cat": self.hist_cat[events].long(), "hist_et": self.hist_et[events].long(),
            "hist_es": self.hist_es[events].long().clamp(max=N_EVENT_SOURCES - 1), "hist_mask": hist_mask,
            "user": user, "rows": rows, "sims": sims, "anon": self.anon[feeds],
            "hour": self.hour[feeds].long(), "weekend": self.weekend[feeds].long(),
        }
        if self.hist_age is not None:
            out["hist_age"] = self.hist_age[events].long()
        if self.i2v_views:
            dev = rows.device
            row_ids, event_ids = (rows.cpu(), events.cpu()) if self.i2v_host else (rows, events)
            cand_vecs, hist_parts, cand_has, hist_has = [], [], None, None
            cand_rows, hist_rows = [], []  # per view: gathered row indices (for --i2v-fill)
            # "has a vector" travels as one bit per view (bit v = view v has a vector); the default model reads "any bit"
            # (the old shared flag), Ranker(i2v_flags > 1) gives every combination its own embedding (research round 24)
            for view_no, (table, cand_idx, hist_idx, missing, hist_empty) in enumerate(self.i2v_views):
                ci = cand_idx[row_ids].long()
                cand_vecs.append(table[ci])
                cand_rows.append(ci)
                cand_bit = (ci != missing).long() << view_no
                cand_has = cand_bit if cand_has is None else cand_has | cand_bit
                if hist_empty:  # zeros for its history columns, made on the device below (same values as the zero row)
                    hist_parts.append((table.shape[1], table.dtype))
                    hist_rows.append(None)
                    continue
                hi = hist_idx[event_ids].long()
                hist_parts.append(table[hi])
                hist_rows.append(hi)
                hist_bit = (hi != missing).long() << view_no
                hist_has = hist_bit if hist_has is None else hist_has | hist_bit
            if self.i2v_loo:  # leave-own-feed-out for unnormalized exposure sums, then unit length
                u_rows = user.to(cand_vecs[0].device).float()  # (feeds, 128) unit user embeddings of the batch
                for v in self.i2v_loo:
                    miss_v = self.i2v_views[v][3]
                    cv = cand_vecs[v].float()
                    has_v = cand_rows[v] != miss_v
                    if v in self.i2v_loo_mask:  # subtract only where the own feed is inside the stored sum
                        has_v = has_v & self.i2v_loo_mask[v][row_ids].to(has_v.device)
                    cv = torch.where(has_v[..., None], cv - u_rows[:, None, :], cv)
                    cand_vecs[v] = (cv / cv.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(cand_vecs[v].dtype)
                    if hist_rows[v] is not None:
                        hv = hist_parts[v].float()
                        hist_parts[v] = (hv / hv.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(hist_parts[v].dtype)
            if self.i2v_fill is not None:  # pseudo-audience: view B's vector into view A's columns where A has none
                a, b, lo = self.i2v_fill
                miss_a, miss_b = self.i2v_views[a][3], self.i2v_views[b][3]
                fill = (cand_rows[a] == miss_a) & (cand_rows[b] != miss_b)
                va = cand_vecs[a].clone()
                va[..., lo:lo + cand_vecs[b].shape[-1]][fill] = cand_vecs[b][fill].to(va.dtype)
                cand_vecs[a] = va
                if hist_rows[a] is not None and hist_rows[b] is not None:
                    hfill = (hist_rows[a] == miss_a) & (hist_rows[b] != miss_b)
                    ha = hist_parts[a].clone()
                    ha[..., lo:lo + hist_parts[b].shape[-1]][hfill] = hist_parts[b][hfill].to(ha.dtype)
                    hist_parts[a] = ha
                if self.i2v_fill_only:  # drop the source view's columns, keep its has-bit
                    cand_vecs = [v for i, v in enumerate(cand_vecs) if i != b]
                    hist_parts = [v for i, v in enumerate(hist_parts) if i != b]
            cand_vec = cand_vecs[0] if len(cand_vecs) == 1 else torch.cat(cand_vecs, -1)
            if hist_has is None:
                hist_has = torch.zeros(event_ids.shape, dtype=torch.long, device=event_ids.device)
            hist_dev = [torch.zeros((*event_ids.shape, part[0]), dtype=part[1], device=dev) if isinstance(part, tuple)
                        else (part.to(dev, non_blocking=True) if self.i2v_host else part) for part in hist_parts]
            hist_vec = hist_dev[0] if len(hist_dev) == 1 else torch.cat(hist_dev, -1)
            if self.i2v_host:  # gathered on the CPU, ship only the batch's vectors (≈ 3 MB per step)
                out["cand_i2v"] = cand_vec.to(dev, non_blocking=True).float()
                out["hist_i2v"] = hist_vec.float()
                out["cand_i2v_has"] = cand_has.long().to(dev, non_blocking=True)
                out["hist_i2v_has"] = hist_has.long().to(dev, non_blocking=True)
            else:
                out["cand_i2v"], out["cand_i2v_has"] = cand_vec.float(), cand_has.long()
                out["hist_i2v"], out["hist_i2v_has"] = hist_vec.float(), hist_has.long()
            if self.i2v_cos:  # cos(user, view part); a missing vector (zero row) gives 0
                cv = out["cand_i2v"]
                cos = [torch.einsum("bmd,bd->bm", cv[..., a:b], user) / cv[..., a:b].norm(dim=-1).clamp(min=1e-6) for a, b in self.i2v_cos]
                out["numeric"] = torch.cat([out["numeric"], torch.stack(cos, -1).to(out["numeric"].dtype)], -1)
            if self.i2v_hcos:  # cos(candidate part, history-event part), aggregated over the events with a vector in that part
                hc_feats = []
                for hc_lo, hc_hi in self.i2v_hcos:
                    hc_cand = out["cand_i2v"][..., hc_lo:hc_hi]
                    hc_hist = out["hist_i2v"][..., hc_lo:hc_hi]
                    hc_hist_norm = hc_hist.norm(dim=-1)
                    hc_with = hist_mask & (hc_hist_norm > 0)  # real events (not padding) that have a vector here
                    hc_sims = torch.einsum("bmd,bhd->bmh", hc_cand / hc_cand.norm(dim=-1, keepdim=True).clamp(min=1e-6),
                                           hc_hist / hc_hist_norm.unsqueeze(-1).clamp(min=1e-6))
                    hc_masked = hc_sims.masked_fill(~hc_with[:, None], -2.0)
                    hc_max = hc_masked.max(2).values
                    hc_max10 = hc_masked[:, :, :10].max(2).values
                    hc_mean = (hc_sims * hc_with[:, None]).sum(2) / hc_with.sum(1).clamp(min=1)[:, None]
                    hc_dmax = (hc_sims.clamp(min=0) * self.decay[: hc_sims.shape[2]] * hc_with[:, None]).max(2).values
                    hc_feats += [torch.where(hc_max > -2.0, hc_max, 0.0), hc_mean, torch.where(hc_max10 > -2.0, hc_max10, 0.0), hc_dmax]
                out["numeric"] = torch.cat([out["numeric"], torch.stack(hc_feats, -1).to(out["numeric"].dtype)], -1)
        if self.target is not None:
            out["target"] = self.target[rows] * cand_mask
        if self.pos is not None:
            out["pos"] = self.pos[rows].long().clamp(0, MAX_POS - 1)
        if self.end is not None:
            out["end"] = self.end[rows].long()
            out["end_page"] = self.end_page[rows].long()
        if self.after is not None:
            out["after"] = self.after[rows]
        if self.leak is not None:
            out["leak"] = self.leak[rows].float() * cand_mask
        if self.fut_off is not None:
            f0 = self.fut_off[feeds]
            nf = self.fut_off[feeds + 1] - f0
            steps_f = torch.arange(max(int(nf.max()), 1), device=self.device)
            fut_mask = steps_f[None] < nf[:, None]
            slots = torch.where(fut_mask, f0[:, None] + steps_f[None], self.fut_vec.shape[0] - 1)
            out.update({"fut_vec": self.fut_vec[slots].float() * self.fut_inv[slots].unsqueeze(-1),
                        "fut_cat": self.fut_cat[slots].long(), "fut_et": self.fut_et[slots].long(),
                        "fut_es": self.fut_es[slots].long().clamp(max=N_EVENT_SOURCES - 1),
                        "fut_step": self.fut_step[slots].long().clamp(0, FUTURE_STEPS - 1), "fut_mask": fut_mask})
        return out

    def _kernels(self, sims, with_vec, hist_mask, cand_cat, hist_cat) -> torch.Tensor:
        """[batch, cands, N_KNRM]: per recency window, log(1 + soft count) of events per similarity kernel, then
        log(1 + count) of same-category events."""
        steps = torch.arange(sims.shape[2], device=sims.device)
        same = (cand_cat[:, :, None] == hist_cat[:, None, :]) & (cand_cat[:, :, None] > 0)
        out, counts = [], []
        for lo, hi in KNRM_WINDOWS:
            window = (steps >= lo) & (steps < hi)
            weight = (with_vec & window)[:, None, :].float()
            for mu, sigma in zip(KNRM_MU, KNRM_SIGMA):
                out.append(torch.log1p((torch.exp(-0.5 * ((sims - mu) / sigma) ** 2) * weight).sum(2)))
            counts.append(torch.log1p((same & (hist_mask & window)[:, None, :]).sum(2).float()))
        return torch.stack(out + counts, dim=-1)

    def batches(
        self, batch_size: int, shuffle: bool, generator: torch.Generator | None = None, window: int = 64,
        feeds: torch.Tensor | None = None,
    ):
        """Feed index batches with similar candidate counts (little padding); optionally only `feeds`."""
        feeds = torch.arange(self.n_feeds) if feeds is None else feeds
        order = feeds[torch.randperm(len(feeds), generator=generator)] if shuffle else feeds
        span = batch_size * window
        batches = []
        for start in range(0, len(order), span):
            block = order[start : start + span]
            block = block[torch.argsort(self.sizes[block], stable=True)]
            batches += list(torch.split(block, batch_size))
        if shuffle:
            batches = [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]
        return batches


@torch.no_grad()
def predict(model: "Ranker", data: GpuSplit, batch_size: int) -> np.ndarray:
    """Scores of every candidate of a split in row order. In fp32: bf16 logits tie within ~75% of feeds."""
    was_training = model.training
    model.eval()
    scores = torch.zeros(int(data.cand_off[-1]), device=data.device)
    for feeds in data.batches(batch_size, shuffle=False):
        batch = data.batch(feeds)
        logits = model(batch)
        scores[batch["rows"][batch["cand_mask"]]] = logits[batch["cand_mask"]]
    model.train(was_training)
    return scores.cpu().numpy()


class Block(nn.Module):
    """Pre-norm transformer block where queries attend to a (possibly different) key set."""

    def __init__(self, d: int, heads: int, dropout: float, gated: bool = False, pointwise: bool = False, drop_path: float = 0.0):
        super().__init__()
        self.drop_path = drop_path  # stochastic depth (Huang et al. 2016; Noisy Student): per-sample residual-branch drop
        self.gate_v = self.gate_o = None
        self.pw_out = None
        if pointwise:  # zero init: the block starts as the plain softmax block
            self.pw_out = nn.Linear(d, d)
            nn.init.zeros_(self.pw_out.weight)
            nn.init.zeros_(self.pw_out.bias)
        if gated:  # start near pass-through: zero weights, sigmoid(2) = 0.88
            self.gate_v, self.gate_o = nn.Linear(d, d), nn.Linear(d, d)
            for gate in (self.gate_v, self.gate_o):
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 2.0)
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor | None, kv_pad: torch.Tensor,
                attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """attn_bias: optional [batch * heads, queries, keys] addition to the attention logits."""
        query = self.norm_q(q)
        keys = query if kv is None else self.norm_kv(kv)
        if self.pw_out is not None:
            values = keys if self.gate_v is None else torch.sigmoid(self.gate_v(keys)) * keys
            attended = self._attend_pointwise(query, keys, values, kv_pad, attn_bias)
        else:
            if attn_bias is not None:  # one float mask: padding folded into the bias (rows b * heads + h)
                pad = kv_pad.repeat_interleave(self.attn.num_heads, 0)[:, None, :]
                attn_bias, kv_pad = attn_bias.masked_fill(pad, float("-inf")), None
            values = keys if self.gate_v is None else torch.sigmoid(self.gate_v(keys)) * keys
            attended = self.attn(query, keys, values, key_padding_mask=kv_pad, attn_mask=attn_bias, need_weights=False)[0]
        if self.gate_o is not None:
            attended = attended * torch.sigmoid(self.gate_o(query))
        if self.drop_path > 0 and self.training:
            x = q + self._dropped(self.drop(attended))
            return x + self._dropped(self.drop(self.ff(self.norm_ff(x))))
        x = q + self.drop(attended)
        return x + self.drop(self.ff(self.norm_ff(x)))

    def _dropped(self, branch: torch.Tensor) -> torch.Tensor:
        keep = (torch.rand(branch.shape[0], *([1] * (branch.dim() - 1)), device=branch.device) >= self.drop_path)
        return branch * keep.to(branch.dtype) / (1.0 - self.drop_path)

    def _attend_pointwise(self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, kv_pad: torch.Tensor,
                          attn_bias: torch.Tensor | None) -> torch.Tensor:
        """The softmax attention of self.attn (same projections, same weights) plus the unnormalized SiLU path."""
        mha, d = self.attn, query.shape[-1]
        h = mha.num_heads
        w, b = mha.in_proj_weight, mha.in_proj_bias
        q = F.linear(query, w[:d], b[:d])
        k = F.linear(keys, w[d:2 * d], b[d:2 * d])
        v = F.linear(values, w[2 * d:], b[2 * d:])
        bsz, m, n = q.shape[0], q.shape[1], k.shape[1]
        q = q.view(bsz, m, h, -1).transpose(1, 2)
        k = k.view(bsz, n, h, -1).transpose(1, 2)
        v = v.view(bsz, n, h, -1).transpose(1, 2)
        s = (q @ k.transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)  # [batch, heads, queries, keys]
        if attn_bias is not None:  # rows b * heads + h
            s = s + attn_bias.view(bsz, h, m, n).float()
        pad = kv_pad[:, None, None, :]
        soft = F.dropout(torch.softmax(s.masked_fill(pad, float("-inf")), dim=-1), mha.dropout, self.training)
        point = F.silu(s.masked_fill(pad, 0.0)).masked_fill(pad, 0.0) * POINTWISE_SCALE
        out_soft = (soft.to(v.dtype) @ v).transpose(1, 2).reshape(bsz, m, d)
        out_point = (point.to(v.dtype) @ v).transpose(1, 2).reshape(bsz, m, d)
        return mha.out_proj(out_soft) + self.pw_out(out_point)


POINTWISE_SCALE = 1 / 32  # the SiLU weights are summed over up to ~260 keys
TYPE_MASK_RATE = 0.15  # type_aux: share of history events whose type / source is hidden


N_POS_CONTEXT = 7  # inputs of the contextual position tower besides the position embedding


def position_context(pos: torch.Tensor, cand_mask: torch.Tensor, hist_mask: torch.Tensor,
                     anon: torch.Tensor) -> torch.Tensor:
    """Per-candidate examination context of a train feed, [batch, cands, N_POS_CONTEXT]."""
    m = cand_mask.sum(1, keepdim=True).float()
    shown = pos.masked_fill(~cand_mask, -1).max(1, keepdim=True).values.float() + 1  # positions incl. cut-out ones
    # Candidates are stored in random order: rank among the kept candidates by position.
    rank = pos.masked_fill(~cand_mask, MAX_POS).argsort(1).argsort(1).float()
    p = pos.float()
    h = hist_mask.sum(1, keepdim=True).float()
    return torch.stack([
        torch.log1p(p) / np.log(MAX_POS),
        rank / m,
        torch.log1p(m).expand_as(p) / np.log(MAX_POS),
        ((shown - m) / shown).expand_as(p),  # share of the shown feed removed by the seen-item filter
        (p - rank) / (p + 1),  # share of cut-out positions above this candidate
        (torch.log1p(h) / np.log(MAX_HISTORY + 1)).expand_as(p),
        anon.float()[:, None].expand_as(p),
    ], dim=-1)


class Ranker(nn.Module):
    def __init__(self, d: int = 128, heads: int = 4, cross_layers: int = 2, self_layers: int = 2, dropout: float = 0.1,
                 n_numeric: int = N_NUMERIC, hist_layers: int = 0, nuisance_idx: tuple[int, ...] = (),
                 pos_context: bool = False, obs_dropout: float = 0.0, sim_bias: bool = False,
                 time_context: bool = False, fp32_head: bool = False, hist_mask: float = 0.0, mask_aux: bool = False,
                 gated_attn: bool = False, seq_aux: bool = False, no_head_numeric: bool = False,
                 ctx_norm: bool = False, item_mlp: bool = False, mask_cat: bool = False, hist_cl: bool = False,
                 interleave: bool = False, co_attn: bool = False, user_mlp: bool = False,
                 item_mlp_cat: bool = False, num_emb: int = 0, uv_prod: bool = False,
                 mask_recency: float = 0.0, item_hidden: int = 2, item_layers: int = 2, cross_head: int = 0,
                 user_tokens: int = 1, future: bool = False, mask_separate: bool = False,
                 sid_levels: tuple[int, ...] = (), sid_table: int = 65536, match_aux: bool = False,
                 end_bias: bool = False, hist_age: bool = False, i2v: bool = False,
                 pointwise_cross: bool = False, type_aux: bool = False, i2v_dim: int = I2V_DIM, pep_gates: bool = False,
                 drop_path: float = 0.0, i2v_drop: float = 0.0, key_mix: bool = False,
                 end_by_page: bool = False, i2v_flags: int = 1, user_film: bool = False, ua_prod: str = "",
                 cold_adapter: int = 0, f5_head: int = 0, f5_cols: tuple[int, int] | list[int] | None = None,
                 f5_head_in: str = "numeric", f5_head_token: bool = False):
        super().__init__()
        self.i2v_flags = max(int(i2v_flags), 1)  # > 1: a has-vector flag per vector view (2 ** views states) instead of "any view"
        self.i2v_drop = i2v_drop  # training only: hide this share of item vectors (as if the item had none)
        self.pep_gates = pep_gates
        self.pep_src = None
        self.type_head = nn.Linear(d, N_EVENT_TYPES) if type_aux else None
        self.aux_type_loss = None
        # match task (AT4CTR-style auxiliary): in-batch InfoNCE between the encoded user token and the item tower output of
        # the feed's positive — a global user-item alignment signal next to the within-feed listwise loss
        self.match_user = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) if match_aux else None
        self.match_item = nn.Linear(d, d) if match_aux else None
        self.aux_match_loss = None
        # semantic ids (Singh et al. RecSys 2024): residual k-means codes of the item vector, computed on the fly from
        # centroid buffers (filled from scripts/build_sid.py, saved with the checkpoint); level 1 has its own table,
        # deeper levels hash the code prefix (n-gram) into sid_table rows; zero-init = the plain model at the start
        self.sid_levels = tuple(int(k) for k in sid_levels)
        self.sid_table = sid_table
        self.sid_emb = None
        if self.sid_levels:
            for level, k in enumerate(self.sid_levels):
                self.register_buffer(f"sid_c{level}", torch.zeros(k, EMB))
            self.sid_emb = nn.ModuleList(
                [nn.Embedding(self.sid_levels[0], d)] + [nn.Embedding(sid_table, d) for _ in self.sid_levels[1:]])
            for table in self.sid_emb:
                nn.init.zeros_(table.weight)
        # decoupled SSL: the masked history pass only feeds the SSL heads, ranking / distillation read the full history
        # (masking the ranking path makes the student match a full-history teacher from partial inputs)
        self.mask_separate = mask_separate
        # privileged teacher (train-time inputs only): the user's events after the feed as extra cross-attention keys
        self.future_step = nn.Embedding(FUTURE_STEPS, d) if future else None
        self.future_marker = nn.Parameter(torch.zeros(d)) if future else None
        if interleave and seq_aux:
            raise ValueError("interleave and seq_aux are not combined")
        self.interleave = interleave  # cross / self blocks in turns (C S C S C) instead of all cross first
        self.cl_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) if hist_cl else None
        self.aux_cl_loss = None
        self.mask_cat_head = nn.Linear(d, N_CATEGORIES) if mask_cat else None
        self.aux_cat_loss = None
        self.ctx_norm = ctx_norm
        # f5_head: the f5 columns leave the main path (they enter only through the head), so every main-path layer is built for
        # n_numeric - (hi - lo) inputs: at init a head model is exactly the model without those inputs (plus a zero head)
        self.f5_cols = None
        f5_numeric_full = n_numeric
        if int(f5_head) > 0:
            if f5_cols is None or len(f5_cols) != 2 or not 0 <= int(f5_cols[0]) < int(f5_cols[1]) <= n_numeric:
                raise ValueError(f"f5_head needs f5_cols = (lo, hi) inside the {n_numeric} numeric inputs, got {f5_cols!r}")
            self.f5_cols = (int(f5_cols[0]), int(f5_cols[1]))
            n_numeric = n_numeric - (self.f5_cols[1] - self.f5_cols[0])
        n_numeric = 2 * n_numeric if ctx_norm else n_numeric
        self.head_numeric = not no_head_numeric
        self.seq_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) if seq_aux else None
        self.seq_logits = None
        self.hist_mask = hist_mask
        self.tta_mask = 0.0  # inference-time history masking (test-time augmentation); 0 = off
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d)) if hist_mask > 0 else None
        self.mask_head = nn.Linear(d, EMB) if mask_aux else None
        self.mask_recency = mask_recency  # > 0: weight the masked-item InfoNCE by exp(-event index / mask_recency)
        self.aux_loss = None
        self.fp32_head = fp32_head
        self.obs_dropout = obs_dropout
        # The new parts start as no-ops (zero last layers / scales): same function as the plain model at step 0.
        self.pos_context = None
        if pos_context:
            self.pos_embedding = nn.Embedding(MAX_POS, 16)
            self.pos_context = nn.Sequential(nn.Linear(16 + N_POS_CONTEXT, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.pos_context[-1].weight)
            nn.init.zeros_(self.pos_context[-1].bias)
        self.sim_scale = nn.Parameter(torch.zeros(cross_layers, heads)) if sim_bias else None
        self.hour = self.weekend = None
        if time_context:
            self.hour = nn.Embedding(24, d)
            self.weekend = nn.Embedding(2, d)
            nn.init.zeros_(self.hour.weight)
            nn.init.zeros_(self.weekend.weight)
        # Numeric inputs moved out of the main model into a train-only tower (like the position bias):
        # features whose link to clicks in production-ordered train feeds does not carry over to shuffled feeds.
        self.nuisance_idx = list(nuisance_idx)
        self.nuisance = (
            nn.Sequential(nn.Linear(len(self.nuisance_idx), 32), nn.GELU(), nn.Linear(32, 1)) if self.nuisance_idx else None
        )
        # item_mlp_cat: the MLP item tower also sees a small category embedding (category-specific use of the vector)
        self.item_cat = nn.Embedding(N_CATEGORIES, 32) if item_mlp_cat else None
        item_in = EMB + (32 if item_mlp_cat else 0)
        # MLP item tower: item_layers linear layers, hidden width item_hidden * d (2 / 2 = the original --item-mlp)
        if item_mlp or item_mlp_cat:
            width, layers = item_hidden * d, [nn.Linear(item_in, item_hidden * d), nn.GELU()]
            for _ in range(item_layers - 2):
                layers += [nn.Linear(width, width), nn.GELU()]
            self.item = nn.Sequential(*layers, nn.Linear(width, d))
        else:
            self.item = nn.Linear(EMB, d)
        self.category = nn.Embedding(N_CATEGORIES, d)
        # num_emb K: periodic embeddings of the numeric inputs (Gorishniy et al. 2022, PLR): K learned frequencies per
        # input, sin / cos in fp32, a per-input linear map to NUM_EMB_DIM + ReLU; concatenated to the raw values
        self.num_freq = nn.Parameter(torch.randn(n_numeric, num_emb) * NUM_EMB_SIGMA) if num_emb else None
        if num_emb:
            self.num_w = nn.Parameter(torch.randn(n_numeric, 2 * num_emb, NUM_EMB_DIM) / np.sqrt(2 * num_emb))
            self.num_b = nn.Parameter(torch.zeros(n_numeric, NUM_EMB_DIM))
        numeric_in = n_numeric * (1 + NUM_EMB_DIM) if num_emb else n_numeric
        self.numeric = nn.Sequential(nn.Linear(numeric_in, d), nn.GELU(), nn.Linear(d, d))
        self.event_type = nn.Embedding(N_EVENT_TYPES, d)
        self.event_source = nn.Embedding(N_EVENT_SOURCES, d)
        self.recency = nn.Embedding(MAX_HISTORY, d)
        # uv_prod: the element-wise product of the unit user and candidate vectors (a learned generalization of u_cos)
        self.uv = nn.Linear(EMB, d) if uv_prod else None
        # user_tokens k > 1: the user embedding becomes k key tokens (one MLP, output split; OneTrans auto-split)
        self.user_tokens = user_tokens
        self.user_split = (nn.Sequential(nn.Linear(EMB, 2 * d), nn.GELU(), nn.Linear(2 * d, (user_tokens - 1) * d))
                           if user_tokens > 1 else None)
        self.user = nn.Sequential(nn.Linear(EMB, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) if user_mlp else nn.Linear(EMB, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.history = nn.ModuleList(Block(d, heads, dropout, gated_attn, drop_path=drop_path) for _ in range(hist_layers))
        self.cross = nn.ModuleList(Block(d, heads, dropout, gated_attn, pointwise_cross, drop_path) for _ in range(cross_layers))
        self.context = nn.ModuleList(Block(d, heads, dropout, gated_attn, drop_path=drop_path) for _ in range(self_layers))
        # history (with null and user tokens) attends once to the feed's candidates before the candidates read it
        self.co = Block(d, heads, dropout, gated_attn) if co_attn else None
        # key_mix (ladder reading; OneTrans / HSTU read the history at every depth, not only its last layer; research round 10):
        # cross block c reads keys + sum_l a[c, l] * (state_l - keys), state_l = the history tokens before history block l + 1
        # (l = 0: the input tokens); a starts at zero = the plain model (older checkpoints load with strict=False, score identically)
        if key_mix and (co_attn or future or hist_layers == 0):
            raise ValueError("key_mix needs a history encoder and is not combined with co_attn / future")
        self.key_mix = nn.Parameter(torch.zeros(cross_layers, hist_layers)) if key_mix else None
        self.norm = nn.LayerNorm(d)
        head_width = d + (n_numeric if self.head_numeric else 0)
        self.pep_in = nn.Linear(2 * d, d) if pep_gates else None  # zero init: gates 2 * sigmoid(0) = 1
        self.pep_head = nn.Linear(2 * d, head_width) if pep_gates else None
        for lin in (self.pep_in, self.pep_head):
            if lin is not None:
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        # cross_head N: DCN-v2 cross layers on the head input, x <- x0 * (W x + b) + x (explicit feature crosses)
        self.cross_head = nn.ModuleList(nn.Linear(head_width, head_width) for _ in range(cross_head))
        for layer in self.cross_head:  # start as identity: W = 0, b = 0
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.score = nn.Sequential(nn.Linear(head_width, d), nn.GELU(), nn.Linear(d, 1))
        self.pos_bias = nn.Embedding(MAX_POS, 1)
        nn.init.zeros_(self.pos_bias.weight)
        self.end_by_page = bool(end_by_page and end_bias)  # one end-bias table per regime of the feed's last position
        self.end_bias = nn.Embedding(END_BUCKETS * ((len(END_PAGE_EDGES) + 1) if self.end_by_page else 1), 1) if end_bias else None
        if self.end_bias is not None:
            nn.init.zeros_(self.end_bias.weight)
        # history dating: an embedding of the event-age bucket added to every history token (zero-init = the old model)
        self.hist_age_emb = nn.Embedding(N_HIST_AGE, d) if hist_age else None
        # frozen behavioural item vectors: zero-init projection + has-vector flag (start = the old model)
        self.i2v_proj = nn.Linear(i2v_dim, d) if i2v else None  # 64 (item2vec / GPSD) or 128 (audience vectors)
        self.i2v_has = nn.Embedding(2 ** self.i2v_flags, d) if i2v else None
        if self.i2v_proj is not None:
            nn.init.zeros_(self.i2v_proj.weight); nn.init.zeros_(self.i2v_proj.bias); nn.init.zeros_(self.i2v_has.weight)
        if self.hist_age_emb is not None:
            nn.init.zeros_(self.hist_age_emb.weight)
        self.leak_bias = nn.Parameter(torch.zeros(1))

        # user-conditioned candidate (2026-11-14 evening): the students reach the user embedding only through ONE key token in
        # the cross-attention and the scalar u_cos, and under-use user x item relations (the post-hoc cos(user, audience) term
        # adds +0.0006 even over the teacher, +0.004 on short histories). Both options are zero-initialised (identity at the
        # start) and created last, so the rest of the model initialises as without them.
        #   user_film: cand * (1 + gamma(u)) + beta(u)            (FiLM on the candidate token, any user x item relation)
        #   ua_prod "a:b": cand + W (u * cand_i2v[..., a:b])      (element-wise user x audience, a:b = a 128-d view part)
        self.film = nn.Linear(EMB, 2 * d) if user_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.ua_cols = tuple(int(v) for v in ua_prod.split(":")) if ua_prod else None
        if self.ua_cols is not None and (len(self.ua_cols) != 2 or self.ua_cols[1] - self.ua_cols[0] != EMB):
            raise ValueError(f"ua_prod needs a:b with b - a = {EMB}, got {ua_prod!r}")
        self.ua = nn.Linear(EMB, d) if self.ua_cols is not None else None
        if self.ua is not None:
            nn.init.zeros_(self.ua.weight); nn.init.zeros_(self.ua.bias)

        # cold_adapter K (2026-11-15; MoE-IGR / GNP / Cold & Warm Net: cold items get their own capacity): after every cross
        # block, candidates WITHOUT a behavioural vector add sum_k g_k(numeric) * expert_{layer,k}(cand); g = softmax of a
        # linear gate over the candidate's raw numeric inputs (f1-f5, and the f5 dynamics when --xfeat-dir is on). Expert
        # outputs and the gate are zero-initialised and created last: at the start the model scores exactly as without it.
        self.cold_adapter = int(cold_adapter)
        if self.cold_adapter > 0:
            if not i2v:
                raise ValueError("cold_adapter needs behavioural vectors (i2v): 'cold' = no vector in any view")
            self.cold_gate = nn.Linear(n_numeric, self.cold_adapter)
            nn.init.zeros_(self.cold_gate.weight); nn.init.zeros_(self.cold_gate.bias)
            self.cold_experts = nn.ModuleList(
                nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)) for _ in range(self.cold_adapter))
                for _ in range(cross_layers))
            for layer in self.cold_experts:
                for expert in layer:
                    nn.init.zeros_(expert[2].weight); nn.init.zeros_(expert[2].bias)

        # f5_head H (2026-11-16): the f5 residual head outside the distillation (see the module docstring). Inputs: the f5 columns
        # f5_cols = (lo, hi) (located by train_nn.py), the other plain numeric inputs ("numeric") or f1..f5 ("static"), the cold
        # flag (with i2v), log feed size [and the detached final candidate state, f5_head_token]. Created last, on a forked RNG,
        # with a zero output layer: the rest of the model initialises and trains with the RNG stream of the model without it.
        self.f5_head = None
        self.f5_head_cold = False
        self.f5_head_in = f5_head_in
        self.f5_head_token = bool(f5_head_token)
        if int(f5_head) > 0:
            if f5_head_in not in ("numeric", "static") or int(f5_head) < 2:
                raise ValueError(f"f5_head needs H >= 2 and f5_head_in numeric / static, got {f5_head!r}, {f5_head_in!r}")
            self.f5_head_cold = bool(i2v)
            f5_lo, f5_hi = self.f5_cols
            f5_width = ((f5_hi - f5_lo) + (f5_numeric_full - (f5_hi - f5_lo) if f5_head_in == "numeric" else F5_HEAD_STATIC)
                        + int(self.f5_head_cold) + 1 + (d if self.f5_head_token else 0))
            with torch.random.fork_rng(devices=[]):
                self.f5_head = nn.Sequential(nn.Linear(f5_width, int(f5_head)), nn.GELU(), nn.Linear(int(f5_head), int(f5_head) // 2),
                                             nn.GELU(), nn.Linear(int(f5_head) // 2, 1))
            nn.init.zeros_(self.f5_head[-1].weight); nn.init.zeros_(self.f5_head[-1].bias)

    def f5_residual(self, b: dict[str, torch.Tensor], f5_src: torch.Tensor, cand_state: torch.Tensor | None = None) -> torch.Tensor:
        """--f5-head: the f5 term [batch, cands] in fp32 from all raw numeric inputs f5_src (after the nuisance columns are hidden,
        before ctx_norm): f5 dynamics, the other plain numeric inputs (or f1..f5), cold flag, log1p(feed size) / log(MAX_POS)
        [, the final candidate state, detached]. Padded slots are masked by the caller."""
        lo, hi = self.f5_cols
        with torch.autocast(device_type=f5_src.device.type, enabled=False):
            f5_parts = [f5_src[..., lo:hi].float()]
            if self.f5_head_in == "static":
                f5_parts.append(f5_src[..., :F5_HEAD_STATIC].float())
            else:
                f5_parts += [f5_src[..., :lo].float(), f5_src[..., hi:].float()]
            if self.f5_head_cold:
                if "cand_i2v_has" not in b:
                    raise ValueError("f5_head of an i2v model needs cand_i2v_has in the batch (the cold flag)")
                f5_parts.append((b["cand_i2v_has"] == 0).float()[..., None])
            f5_feed_size = torch.log1p(b["cand_mask"].sum(1, keepdim=True).float()) / np.log(MAX_POS)
            f5_parts.append(f5_feed_size[:, :, None].expand(-1, f5_src.shape[1], 1))
            if self.f5_head_token:
                f5_parts.append(cand_state.detach().float())
            return self.f5_head(torch.cat(f5_parts, dim=-1)).squeeze(-1)

    def sid_embed(self, vec: torch.Tensor) -> torch.Tensor:
        """Sum of the semantic-id code embeddings of unit item vectors [..., EMB] (zero vectors -> zero)."""
        with torch.no_grad(), torch.autocast(device_type=vec.device.type, enabled=False):
            residual, codes = vec.float(), []
            for level in range(len(self.sid_levels)):
                centers = getattr(self, f"sid_c{level}")
                idx = (2 * residual @ centers.T - (centers * centers).sum(1)).argmax(-1)  # nearest centroid
                codes.append(idx)
                residual = residual - centers[idx]
        out, key = self.sid_emb[0](codes[0]), codes[0]
        for level in range(1, len(self.sid_levels)):
            key = key * self.sid_levels[level] + codes[level]
            out = out + self.sid_emb[level](key % self.sid_table)
        return out * (vec.abs().sum(-1, keepdim=True) > 0).to(out.dtype)

    def encode_item(self, vec: torch.Tensor, cat: torch.Tensor) -> torch.Tensor:
        if self.item_cat is None:
            x = self.item(vec)
        else:
            x = self.item(torch.cat([vec, self.item_cat(cat).to(vec.dtype)], dim=-1))
        if self.sid_emb is not None:
            x = x + self.sid_embed(vec).to(x.dtype)
        return x


    def _view_flags(self, has: torch.Tensor) -> torch.Tensor:
        """Index of the has-vector embedding from the per-view bits of a batch: the shared flag (any view) by default,
        the bits of the first i2v_flags views otherwise (later views then have no flag of their own)."""
        if self.i2v_flags <= 1:
            return (has > 0).long()
        return has & (2 ** self.i2v_flags - 1)

    def forward(self, b: dict[str, torch.Tensor], nuisance: bool = False) -> torch.Tensor:
        numeric = b["numeric"]
        if self.nuisance_idx:
            hidden = numeric[..., self.nuisance_idx]
            numeric = numeric.clone()
            numeric[..., self.nuisance_idx] = 0.0
        f5_head_src = numeric if self.f5_head is not None else None  # all raw inputs, for the f5 residual head (before ctx_norm)
        if self.f5_head is not None:  # the f5 columns leave the main path: they enter only through the head
            f5_lo, f5_hi = self.f5_cols
            numeric = torch.cat([numeric[..., :f5_lo], numeric[..., f5_hi:]], dim=-1)
        cold_gate_in = numeric if self.cold_adapter > 0 else None
        cold = None
        if self.ctx_norm:
            real = b["cand_mask"][..., None].to(numeric.dtype)
            count = real.sum(1, keepdim=True).clamp(min=1)
            mean = (numeric * real).sum(1, keepdim=True) / count
            std = ((((numeric - mean) ** 2) * real).sum(1, keepdim=True) / count).sqrt()
            numeric = torch.cat([numeric, (numeric - mean) / (std + 1e-3) * real], dim=-1)
        numeric_in = numeric
        if self.num_freq is not None:
            with torch.autocast(device_type=numeric.device.type, enabled=False):
                angle = 2 * np.pi * numeric.float()[..., None] * self.num_freq  # [batch, cands, inputs, K]
                periodic = torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)
                embedded = torch.relu(torch.einsum("bmnk,nke->bmne", periodic, self.num_w) + self.num_b)
            numeric_in = torch.cat([numeric, embedded.flatten(-2).to(numeric.dtype)], dim=-1)
        item_repr = self.encode_item(b["cand_vec"], b["cand_cat"])
        cand = item_repr + self.category(b["cand_cat"]) + self.numeric(numeric_in)
        if self.pep_gates:  # [category, user] -> gates; cached for the head gate
            self.pep_src = torch.cat([self.category(b["cand_cat"]), self.user(b["user"])[:, None].expand(-1, cand.shape[1], -1)], dim=-1)
        if self.i2v_proj is not None and "cand_i2v" in b:
            cand_i2v, cand_has = b["cand_i2v"], b["cand_i2v_has"]
            if self.training and self.i2v_drop > 0:  # vector dropout: the missing-vector row is zero, has = 0
                keep = torch.rand(cand_has.shape, device=cand_has.device) >= self.i2v_drop
                cand_i2v, cand_has = cand_i2v * keep[..., None].to(cand_i2v.dtype), cand_has * keep.long()
            cand = cand + self.i2v_proj(cand_i2v) + self.i2v_has(self._view_flags(cand_has))
            if self.cold_adapter > 0:
                cold = (cand_has == 0)
        if self.uv is not None:
            cand = cand + self.uv(b["cand_vec"] * b["user"][:, None])
        if self.ua is not None:
            lo, hi = self.ua_cols
            cand = cand + self.ua(b["cand_i2v"][..., lo:hi].float() * b["user"][:, None].float()).to(cand.dtype)
        if self.film is not None:
            gamma, beta = self.film(b["user"].float()).to(cand.dtype).chunk(2, dim=-1)
            cand = cand * (1 + gamma[:, None]) + beta[:, None]
        if self.pep_gates:
            cand = cand * (2 * torch.sigmoid(self.pep_in(self.pep_src))).to(cand.dtype)
        user = self.user(b["user"])
        if self.hour is not None:
            when = self.hour(b["hour"]) + self.weekend(b["weekend"])
            cand = cand + when[:, None]
            user = user + when
        steps = torch.arange(b["hist_vec"].shape[1], device=cand.device)
        content = self.encode_item(b["hist_vec"], b["hist_cat"]) + self.category(b["hist_cat"])
        if self.i2v_proj is not None and "hist_i2v" in b:  # before masking: a masked event loses its vector too
            hist_i2v, hist_has = b["hist_i2v"], b["hist_i2v_has"]
            if self.training and self.i2v_drop > 0:
                keep = torch.rand(hist_has.shape, device=hist_has.device) >= self.i2v_drop
                hist_i2v, hist_has = hist_i2v * keep[..., None].to(hist_i2v.dtype), hist_has * keep.long()
            content = content + self.i2v_proj(hist_i2v) + self.i2v_has(self._view_flags(hist_has))
        clean = content
        masked = None
        rate = self.hist_mask if self.training else self.tta_mask
        if rate > 0 and self.mask_token is not None:
            masked = (torch.rand(b["hist_mask"].shape, device=cand.device) < rate) & b["hist_mask"]
            content = torch.where(masked[..., None], self.mask_token.to(content.dtype), content)
        meta = self.event_type(b["hist_et"]) + self.event_source(b["hist_es"]) + self.recency(steps)[None]
        if self.hist_age_emb is not None and "hist_age" in b:
            meta = meta + self.hist_age_emb(b["hist_age"])
        hist = content + meta
        batch = cand.shape[0]
        users = user[:, None]
        if self.user_split is not None:  # extra user tokens next to the original one
            extra = self.user_split(b["user"]).view(batch, self.user_tokens - 1, -1).to(user.dtype)
            users = torch.cat([users, extra], dim=1)
        prefix = 1 + users.shape[1]  # null + user tokens before the history events
        keys = torch.cat([self.null.expand(batch, 1, -1), users, hist], dim=1)
        always = torch.zeros(batch, prefix, dtype=torch.bool, device=cand.device)
        keys_pad = torch.cat([always, ~b["hist_mask"]], dim=1)
        hist_states = []  # key_mix: the history tokens before each history block (of the pass that feeds the ranking path)
        for block in self.history:  # history events (with null and user tokens) attend to each other
            hist_states.append(keys)
            keys = block(keys, None, keys_pad)
        ssl_keys = keys
        self.aux_type_loss = None
        if self.training and self.type_head is not None:  # feedback prediction on a pass with hidden event types
            hide = (torch.rand(b["hist_mask"].shape, device=cand.device) < TYPE_MASK_RATE) & b["hist_mask"]
            meta_t = (self.event_type(torch.where(hide, 0, b["hist_et"])) + self.event_source(torch.where(hide, 0, b["hist_es"]))
                      + self.recency(steps)[None])
            if self.hist_age_emb is not None and "hist_age" in b:
                meta_t = meta_t + self.hist_age_emb(b["hist_age"])
            keys_t = torch.cat([self.null.expand(batch, 1, -1), users, clean + meta_t], dim=1)
            for block in self.history:
                keys_t = block(keys_t, None, keys_pad)
            with torch.autocast(device_type=keys_t.device.type, enabled=False):  # sync-free: weighted mean over hidden events
                type_logits = self.type_head(keys_t[:, prefix:].float())
                ce = F.cross_entropy(type_logits.transpose(1, 2), b["hist_et"].long(), reduction="none")
                weight = hide.float()
                self.aux_type_loss = (ce * weight).sum() / weight.sum().clamp(min=1.0)
        self.aux_match_loss = None
        if self.training and self.match_user is not None and "target" in b:
            positive = b["target"] > 0
            keep = positive.any(1)
            if int(keep.sum()) > 1:  # one positive per feed (random among several), other feeds' positives as negatives
                pick = (positive.float() + 0.1 * torch.rand(positive.shape, device=positive.device)).argmax(1)[keep]
                items = item_repr[keep, pick]
                with torch.autocast(device_type=items.device.type, enabled=False):
                    u = F.normalize(self.match_user(keys[keep, 1].float()), dim=-1)
                    v = F.normalize(self.match_item(items.float()), dim=-1)
                    logits = u @ v.T / 0.1
                    self.aux_match_loss = F.cross_entropy(logits, torch.arange(len(u), device=u.device))
        if self.mask_separate and masked is not None and self.training:
            keys = torch.cat([self.null.expand(batch, 1, -1), users, clean + meta], dim=1)
            hist_states = []
            for block in self.history:
                hist_states.append(keys)
                keys = block(keys, None, keys_pad)
        self.aux_cl_loss = None
        if self.training and self.cl_head is not None and self.history and self.mask_token is not None:
            # second view: another random mask (and dropout) over the same history
            other = (torch.rand(b["hist_mask"].shape, device=cand.device) < max(self.hist_mask, 0.15)) & b["hist_mask"]
            content2 = self.encode_item(b["hist_vec"], b["hist_cat"]) + self.category(b["hist_cat"])
            content2 = torch.where(other[..., None], self.mask_token.to(content2.dtype), content2)
            keys2 = torch.cat([self.null.expand(batch, 1, -1), users, content2 + meta], dim=1)
            for block in self.history:
                keys2 = block(keys2, None, keys_pad)
            real = b["hist_mask"][..., None].to(keys.dtype)
            has = b["hist_mask"].any(1)
            if int(has.sum()) > 1:
                pool1 = (ssl_keys[:, prefix:] * real).sum(1) / real.sum(1).clamp(min=1)
                pool2 = (keys2[:, prefix:] * real).sum(1) / real.sum(1).clamp(min=1)
                with torch.autocast(device_type=pool1.device.type, enabled=False):  # fp32: see the mask head
                    z1 = F.normalize(self.cl_head(pool1[has].float()), dim=-1)
                    z2 = F.normalize(self.cl_head(pool2[has].float()), dim=-1)
                    logits_cl = z1 @ z2.T / 0.1
                    labels = torch.arange(len(z1), device=z1.device)
                    self.aux_cl_loss = 0.5 * (F.cross_entropy(logits_cl, labels) + F.cross_entropy(logits_cl.T, labels))
        self.aux_loss = self.aux_cat_loss = None
        if not self.training:
            masked = None  # test-time masking: no auxiliary losses
        if masked is not None and self.mask_cat_head is not None:
            states = ssl_keys[:, prefix:][masked]
            if len(states) > 0:
                self.aux_cat_loss = F.cross_entropy(self.mask_cat_head(states).float(), b["hist_cat"][masked])
        if masked is not None and self.mask_head is not None and SYNC_FREE:
            # the same InfoNCE without device -> host syncs: a fixed-size top-k over random scores picks up to 4096 valid
            # masked events uniformly at random (all of them when fewer, as below); the other picked slots are masked
            # out of the softmax and get zero row weight. Fewer than 2 valid events give a zero loss (below: no loss).
            hist_vec = b["hist_vec"]
            valid = (masked & (hist_vec.norm(dim=-1) > 0.5)).flatten()
            k = min(6144, valid.numel())  # covers 128 feeds x 256 events x 0.15 masking (~4.9K) with margin
            idx = (torch.rand(valid.shape, device=valid.device) + valid.float()).topk(k).indices
            ok = valid[idx]
            states = ssl_keys[:, prefix:].reshape(-1, ssl_keys.shape[-1])[idx]
            target = hist_vec.reshape(-1, hist_vec.shape[-1])[idx]
            where = steps.expand_as(masked).reshape(-1)[idx]
            with torch.autocast(device_type=states.device.type, enabled=False):
                pred = self.mask_head(states.float())
                similarity = (F.normalize(pred, dim=-1) @ target.float().T / 0.1).masked_fill(~ok[None, :], -1e4)
                losses = F.cross_entropy(similarity, torch.arange(k, device=target.device), reduction="none")
                weight = ok.float()
                if self.mask_recency > 0:
                    weight = weight * torch.exp(-where.float() / self.mask_recency)
                self.aux_loss = (losses * weight).sum() / weight.sum().clamp(min=1e-6)
        elif masked is not None and self.mask_head is not None:
            target = b["hist_vec"][masked]  # unit vectors; zero = no embedding
            keep = target.norm(dim=-1) > 0.5
            if int(keep.sum()) > 1:
                states, target = ssl_keys[:, prefix:][masked][keep], target[keep]
                where = steps.expand_as(masked)[masked][keep]  # event index of each target (0 = newest)
                if len(target) > 4096:
                    pick = torch.randperm(len(target), device=target.device)[:4096]
                    states, target, where = states[pick], target[pick], where[pick]
                # fp32 head and similarities: under bf16 autocast a matmul rounds the InfoNCE logits (|x| up to 10 at
                # tau 0.1) to steps of 0.0625 (fp16: 0.008); .float() on the inputs does not stop autocast
                with torch.autocast(device_type=states.device.type, enabled=False):
                    pred = self.mask_head(states.float())
                    similarity = F.normalize(pred, dim=-1) @ target.float().T / 0.1
                    labels = torch.arange(len(target), device=target.device)
                    if self.mask_recency > 0:
                        weight = torch.exp(-where.float() / self.mask_recency)
                        losses = F.cross_entropy(similarity, labels, reduction="none")
                        self.aux_loss = (losses * weight).sum() / weight.sum().clamp(min=1e-6)
                    else:
                        self.aux_loss = F.cross_entropy(similarity, labels)
        if self.future_step is not None and "fut_mask" in b:
            fut = (self.encode_item(b["fut_vec"], b["fut_cat"]) + self.category(b["fut_cat"]) + self.event_type(b["fut_et"])
                   + self.event_source(b["fut_es"]) + self.future_step(b["fut_step"]) + self.future_marker)
            keys = torch.cat([keys, fut.to(keys.dtype)], dim=1)
            keys_pad = torch.cat([keys_pad, ~b["fut_mask"]], dim=1)
        if self.co is not None:
            keys = self.co(keys, cand, ~b["cand_mask"])
        if self.sim_scale is not None:  # null and user keys get no similarity term
            sims = F.pad(b["sims"], (prefix, keys.shape[1] - prefix - b["sims"].shape[-1]))[:, None]  # [batch, 1, cands, keys]
        before_cross = cand
        cand_pad = ~b["cand_mask"]

        def read_history(layer: int, cand: torch.Tensor) -> torch.Tensor:
            bias = None
            if self.sim_scale is not None:
                bias = (self.sim_scale[layer][None, :, None, None] * sims).flatten(0, 1)  # [batch * heads, cands, keys]
            read = keys
            if self.key_mix is not None:
                for depth, state in enumerate(hist_states):
                    read = read + self.key_mix[layer, depth].to(keys.dtype) * (state - keys)
            out = self.cross[layer](cand, read, keys_pad, bias)
            if self.cold_adapter > 0 and cold is not None:
                with torch.autocast(device_type=out.device.type, enabled=False):
                    gate = torch.softmax(self.cold_gate(cold_gate_in.float()), dim=-1)          # [batch, cands, K]
                    x = out.float()
                    delta = sum(gate[..., k:k + 1] * expert(x) for k, expert in enumerate(self.cold_experts[layer]))
                out = out + (delta * cold[..., None].to(delta.dtype)).to(out.dtype)
            return out

        self.seq_logits = None
        seq_logits = None
        if self.interleave:  # candidates compare with each other between history reads
            for layer in range(max(len(self.cross), len(self.context))):
                if layer < len(self.cross):
                    cand = read_history(layer, cand)
                if layer < len(self.context):
                    cand = self.context[layer](cand, None, cand_pad)
        else:
            for layer in range(len(self.cross)):
                cand = read_history(layer, cand)
            seq_logits = self.seq_head(cand - before_cross).squeeze(-1).float() if self.training and self.seq_head else None
            for block in self.context:
                cand = block(cand, None, cand_pad)
        head_in = torch.cat([self.norm(cand), numeric], dim=-1) if self.head_numeric else self.norm(cand)
        if self.pep_gates:
            head_in = head_in * (2 * torch.sigmoid(self.pep_head(self.pep_src))).to(head_in.dtype)
        def head(x: torch.Tensor) -> torch.Tensor:
            x0 = x
            for layer in self.cross_head:
                x = x0 * layer(x) + x
            return self.score(x).squeeze(-1)

        if self.fp32_head:  # softmax CE leaves the mean logit free; once it drifts, bf16 logits get coarse steps
            with torch.autocast(device_type=head_in.device.type, enabled=False):
                logits = head(head_in.float())
        else:
            logits = head(head_in)
        # relevance_base: without the f5 residual head (the same tensor as relevance when it is off) -> distillation and the
        # stop-item auxiliary (train_nn.py); relevance / the returned logits add the head -> label losses and inference
        self.relevance_base = logits
        if self.f5_head is not None:
            logits = logits + self.f5_residual(b, f5_head_src, self.norm(cand) if self.f5_head_token else None)
        self.relevance = logits  # before the train-only nuisance terms (position, leak): what a distillation targets
        if nuisance and "pos" in b:
            observation = self.pos_bias(b["pos"]).squeeze(-1)
            if self.pos_context is not None:
                context = position_context(b["pos"], b["cand_mask"], b["hist_mask"], b["anon"])
                tower_in = torch.cat([self.pos_embedding(b["pos"]), context], dim=-1)
                observation = observation + self.pos_context(tower_in).squeeze(-1)
            if self.obs_dropout > 0:
                observation = F.dropout(observation, self.obs_dropout, self.training)
            logits = logits + observation
            if seq_logits is not None:
                seq_logits = seq_logits + observation
        if nuisance and self.end_bias is not None and "end" in b:
            end_idx = b["end"] + END_BUCKETS * b["end_page"] if self.end_by_page else b["end"]
            logits = logits + self.end_bias(end_idx).squeeze(-1)
        if nuisance and "leak" in b:
            logits = logits + self.leak_bias * b["leak"]
        if nuisance and self.nuisance is not None:
            logits = logits + self.nuisance(hidden).squeeze(-1)
        if seq_logits is not None:
            self.seq_logits = seq_logits.masked_fill(cand_pad, -1e4)
        return logits.float().masked_fill(cand_pad, -1e4)


def pointwise_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy over the real (unpadded) candidates."""
    return F.binary_cross_entropy_with_logits(logits[mask], target[mask])


def weighted_feed_mean(per_feed: torch.Tensor, weight: torch.Tensor, keep: torch.Tensor | None = None) -> torch.Tensor:
    """Mean of per-feed losses under per-feed (importance) weights, over the kept feeds."""
    weight = weight.to(per_feed.dtype) if keep is None else weight.to(per_feed.dtype) * keep
    return (per_feed * weight).sum() / weight.sum().clamp(min=1e-6)


def listwise_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Softmax cross-entropy against the normalized positives of each feed (optionally weighted per feed)."""
    positives = target.sum(1, keepdim=True)
    keep = positives.squeeze(1) > 0
    probs = target / positives.clamp(min=1)
    loss = -(probs * F.log_softmax(logits, dim=1)).sum(1)
    if weight is not None:
        return weighted_feed_mean(loss, weight, keep)
    return (loss * keep).sum() / keep.sum().clamp(min=1) if SYNC_FREE else loss[keep].mean()


def distill_loss(student: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor, temperature: float,
                 form: str = "softmax", shift: float = 0.0, weight: torch.Tensor | None = None,
                 target: torch.Tensor | None = None, gate: float = 1.0) -> torch.Tensor:
    """Listwise distillation per feed over the real candidates.
    softmax: KL(softmax(teacher / T) || softmax(student / T)) * T^2.
    affine (SDR, arXiv 2109.15285: beat the softmax transform at every T): the teacher's within-feed z-scores become
    graded labels max(z + shift, 0), normalized per feed, under the softmax cross-entropy of the student.
    pl (PLD, Plackett-Luce distillation, arXiv 2506.12542): the Plackett-Luce likelihood of the teacher-optimal order
    (positives first, then the teacher's order), each choice weighted by the teacher's softmax probability of the
    chosen candidate: sum_k q(pi_k) * (logsumexp_{l >= k} s(pi_l) - s(pi_k)).
    gate < 1 (softmax form; PSD, arXiv 2607.27055): distill only the `gate` share of the batch's feeds with the lowest
    teacher-student KL (the largest disagreements may be teacher-only evidence the student cannot learn).
    neg: the softmax KL over the feed's negatives only (needs `target`): an in-sample teacher has seen these labels, so
    its mass on the positives partly echoes them; the student then takes the positives from the labels alone."""
    if form == "pl":
        t = (teacher.float() / temperature).masked_fill(~mask, -1e4)
        q = F.softmax(t, dim=1)
        key = t + (1e5 * (target > 0).float() if target is not None else 0.0)
        order = torch.argsort(key.masked_fill(~mask, -1e9), dim=1, descending=True)
        real = mask.gather(1, order)
        s_sorted = student.float().gather(1, order).masked_fill(~real, -1e4)
        suffix = torch.logcumsumexp(s_sorted.flip(1), dim=1).flip(1)  # logsumexp over the not yet chosen candidates
        per_feed = (q.gather(1, order) * (suffix - s_sorted)).masked_fill(~real, 0.0).sum(1)
        return per_feed.mean() if weight is None else weighted_feed_mean(per_feed, weight)
    if form == "affine":
        real = mask.float()
        count = real.sum(1, keepdim=True).clamp(min=1)
        t = teacher.float() * real
        mean = t.sum(1, keepdim=True) / count
        std = ((((t - mean) * real) ** 2).sum(1, keepdim=True) / count).sqrt().clamp(min=1e-6)
        gain = ((t - mean) / std + shift).clamp(min=0) * real
        total = gain.sum(1, keepdim=True)
        keep = total.squeeze(1) > 0
        log_p = F.log_softmax(student.float().masked_fill(~mask, -1e4), dim=1)
        per_feed = (-(gain / total.clamp(min=1e-6)) * log_p).sum(1)
        return per_feed[keep].mean() if weight is None else weighted_feed_mean(per_feed, weight, keep)
    if form == "neg" and target is not None:  # KL over the negatives only: the positives are learned from the labels
        mask = mask & (target <= 0)
    t = (teacher / temperature).masked_fill(~mask, -1e4)
    s = (student.float() / temperature).masked_fill(~mask, -1e4)
    p = F.softmax(t, dim=1)
    per_feed = (p * (F.log_softmax(t, dim=1) - F.log_softmax(s, dim=1))).sum(1)
    if gate < 1.0:
        keep = (per_feed <= torch.quantile(per_feed.detach(), gate)).float()
        weight = keep if weight is None else weight * keep
    return (per_feed.mean() if weight is None else weighted_feed_mean(per_feed, weight)) * temperature ** 2


def stop_item_loss(relevance: torch.Tensor, end: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                   min_cands: int = 20) -> torch.Tensor:
    """Stop-item auxiliary (research round 15): a train feed's log ends at the item that stopped the user; when that LAST
    displayed item (end == 0) is not a contact it still looks like one (randomized feeds: within-feed teacher rank 0.62 vs
    0.49 for its neighbours; contact share of last items 35 %). Softmax cross-entropy that ranks it first among the feed's
    candidates, on the nuisance-free relevance logits (the end-of-feed bias would absorb it otherwise); feeds with at least
    `min_cands` candidates (short feeds show no stop effect). Sync-free mean over the feeds that have such an item."""
    stop = (end == 0) & mask & (target <= 0)
    use = (stop.any(1) & (mask.sum(1) >= min_cands)).float()
    logp = F.log_softmax(relevance.float().masked_fill(~mask, -1e4), dim=1)
    per_feed = -(logp * stop.float()).sum(1)
    return (per_feed * use).sum() / use.sum().clamp(min=1.0)


def listwise_excl_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Softmax CE per positive against the negatives only (the other positives leave the denominator):
    with several positives, plain softmax CE also makes them compete with each other."""
    positives = target.sum(1)
    keep = positives > 0
    negatives = torch.logsumexp(logits.masked_fill(target > 0, -1e4), dim=1, keepdim=True)
    per_positive = F.softplus(negatives - logits) * target  # -log(e^s / (e^s + sum over negatives e^n))
    return (per_positive.sum(1) / positives.clamp(min=1))[keep].mean()


def within_category_loss(logits: torch.Tensor, target: torch.Tensor, cand_cat: torch.Tensor,
                         cand_mask: torch.Tensor) -> torch.Tensor:
    """Listwise loss restricted to the candidates of the positives' categories: the positive's median rank inside its
    category is 2, so this adds a direct signal for telling similar items of one category apart."""
    cats = cand_cat.clamp(0, N_CATEGORIES - 1)
    has_pos = torch.zeros(len(cats), N_CATEGORIES, device=cats.device).scatter_add(1, cats, target) > 0
    keep = has_pos.gather(1, cats) & cand_mask
    return listwise_loss(logits.masked_fill(~keep, -1e4), target)


def approx_ndcg_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, alpha: float = 1.0,
                     k: int = 30) -> torch.Tensor:
    """1 − ApproxNDCG (Qin et al. 2010, as in allRank): ranks smoothed with pairwise sigmoids,
    full-list DCG over IDCG@k like the competition metric. Binary targets."""
    positives = target.sum(1)
    keep = positives > 0
    logits, target, mask, positives = logits[keep].float(), target[keep], mask[keep], positives[keep]
    above = torch.sigmoid(alpha * (logits[:, None, :] - logits[:, :, None])) * mask[:, None, :]  # [b, i, j]: j above i
    rank = 1 + above.sum(2) - 0.5  # the j = i term is sigmoid(0)
    dcg = (target / torch.log2(1 + rank)).sum(1)
    discounts = 1 / torch.log2(torch.arange(2, k + 2, device=logits.device, dtype=torch.float32))
    idcg = torch.cumsum(discounts, 0)[(positives.clamp(max=k) - 1).long()]
    return (1 - dcg / idcg).mean()


RANKER_OPTIONS = ("f5_head", "f5_cols", "f5_head_in", "f5_head_token", "cold_adapter", "user_film", "ua_prod", "key_mix", "end_by_page", "pos_context", "obs_dropout", "sim_bias", "time_context", "fp32_head", "hist_mask", "mask_aux",
                  "gated_attn", "seq_aux", "no_head_numeric", "ctx_norm", "item_mlp",
                  "mask_cat", "hist_cl", "interleave", "co_attn", "user_mlp", "item_mlp_cat", "num_emb", "uv_prod", "mask_recency", "item_hidden", "item_layers", "cross_head", "user_tokens", "future", "mask_separate", "sid_levels", "sid_table", "match_aux", "end_bias", "hist_age", "i2v", "i2v_flags", "pointwise_cross", "type_aux", "i2v_dim", "pep_gates", "drop_path", "i2v_drop")


def ranker_from_config(config: dict) -> Ranker:
    """The architecture saved in a run.json of scripts/train_nn.py."""
    return Ranker(config["d"], config.get("heads", 4), config["cross_layers"], config["self_layers"], config["dropout"],
                  config.get("n_numeric", N_NUMERIC), config.get("hist_layers", 0), config.get("nuisance_idx", []),
                  **{k: config[k] for k in RANKER_OPTIONS if k in config})
