"""hz_polish_gate (research_1123, 29.11): go / stop after the first polished pair, on the box, CPU, seconds.

    cd /workspace/hivaze && .venv/bin/python -I /workspace/agents/main/hzpol/hz_polish_gate.py hz_s961f,hz_s962f [--suffix _pol]

For the members given (originals; their polished copies are <member><suffix>): pools = mean of within-feed z-scores,
    P0 = pool of the originals, P1 = pool of the polished copies, D = P1 - P0,  lam = 0.09 / rms(D), kept inside [1, 3].
Val NDCG (the package's metric) on scored-like feeds (the last feed of each logged-in user) and on all feeds for
P0, P1 (= lam 1), P0 + lam * D and the reverse sign, plus the within-feed correlation between the members' own moves.
Last line: "GATE GO ..." if P0 + lam * D is not below P0 on scored-like feeds, else "GATE STOP ...".
Reads predictions/nn_<name>_trainonly_val.npy of the run folder; writes nothing.
"""
import argparse
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("members")
parser.add_argument("--suffix", default="_pol")
parser.add_argument("--repo", type=Path, default=Path.cwd())
args = parser.parse_args()
sys.path.insert(0, str(args.repo.resolve()))

import numpy as np  # noqa: E402

from avito_ranker.data.flatten import read_feeds, read_flat  # noqa: E402
from avito_ranker.metrics import ndcg_per_feed  # noqa: E402
from avito_ranker.paths import path  # noqa: E402

members = [m for m in args.members.split(",") if m]
feeds = read_feeds("val")
sizes = feeds["M"].to_numpy().astype(np.int64)
offsets = feeds["cand_off"].to_numpy().astype(np.int64)
n = len(sizes)
feed = np.repeat(np.arange(n), sizes)
targets = np.asarray(read_flat("val", "cand_target", mmap=False)).astype(np.float64)
user = feeds["user_id"].to_numpy().astype(np.int64)
stamp = feeds["timestamp"].to_numpy().astype(np.int64)
order = np.lexsort((stamp, user))
last = np.zeros(n, bool)
last[order] = np.r_[user[order][1:] != user[order][:-1], True]
scored = (user != 0) & last
rows = scored[feed]


def z(x):
    centred = x - (np.bincount(feed, x, n) / sizes)[feed]
    return centred / (np.sqrt(np.bincount(feed, centred * centred, n) / sizes)[feed] + 1e-9)


def load(name):
    values = np.load(path("outputs.runs") / "predictions" / f"nn_{name}_trainonly_val.npy").astype(np.float64)
    if values.shape != (len(feed),) or not np.isfinite(values).all():
        raise SystemExit(f"{name}: bad val predictions")
    return z(values)


def level(x):
    per_feed = ndcg_per_feed(x, targets, offsets, sizes)
    return float(per_feed[scored].mean()), float(per_feed.mean()), per_feed


original = {m: load(m) for m in members}
polished = {m: load(m + args.suffix) for m in members}
for m in members:
    a, b = level(original[m]), level(polished[m])
    print(f"{m}: val scored-like {a[0]:.5f} -> {b[0]:.5f} ({b[0] - a[0]:+.5f}); all feeds {a[1]:.5f} -> {b[1]:.5f}")
moves = [polished[m] - original[m] for m in members]
if len(moves) > 1:
    corr = np.mean([float((np.bincount(feed, z(moves[i]) * z(moves[j]), n) / sizes)[scored].mean())
                    for i in range(len(moves)) for j in range(i + 1, len(moves))])
    print(f"within-feed correlation between the members' own moves: {corr:+.3f} (a common correction gives a clear plus, noise gives 0)")
P0, P1 = z(np.mean(list(original.values()), 0)), z(np.mean(list(polished.values()), 0))
D = P1 - P0
size = float(np.sqrt(np.mean(D[rows] ** 2)))
lam = float(np.clip(0.09 / max(size, 1e-9), 1.0, 3.0))
base = level(P0)
print(f"pool of the originals: scored-like {base[0]:.5f}, all feeds {base[1]:.5f}; displacement rms {size:.4f} z -> lam {lam:.2f}")
result = {}
for label, value in (("lam 1 (plain swap)", 1.0), (f"lam {lam:.2f} (rule)", lam), (f"lam -{lam:.2f} (reverse)", -lam)):
    cand = level(z(P0 + value * D))
    d = (cand[2] - base[2])[scored]
    result[label] = float(d.mean())
    print(f"  {label:22s} scored-like {d.mean():+.5f} ± {d.std(ddof=1) / np.sqrt(len(d)):.5f}; all feeds {cand[1] - base[1]:+.5f}")
gain = result[f"lam {lam:.2f} (rule)"]
print(f"GATE {'GO' if gain >= 0 else 'STOP'}: pool at the rule lam {gain:+.5f} against the pool of the originals "
      f"(plain swap {result['lam 1 (plain swap)']:+.5f}, reverse sign {result[f'lam -{lam:.2f} (reverse)']:+.5f})")
