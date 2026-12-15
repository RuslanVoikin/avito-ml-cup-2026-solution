"""CPU smoke of the hivaze full_noenc_f5n view (26.11): loads val with the as-is view and with the f5n view, checks that
the first 28 pre-computed inputs are identical and the 19 new ones equal our xfeat_f5n val columns row by row, then builds a Ranker for the
f5n view and scores 3 val batches. Prints SMOKE PASS / SMOKE FAIL.
    cd /workspace/hivaze && .venv/bin/python -I /workspace/agents/main/hivaze/hz_f5n_smoke.py
"""
import os
import sys

import numpy as np
import torch

os.environ["AVITO_HOST_INPUTS"] = "0"  # plain CPU load: the host-inputs path pins memory = a CUDA context next to s78's full GPUs
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, "/workspace/hivaze")
sys.path.insert(0, "/workspace/agents/main/hivaze")
from avito_ranker.data.loader import load_split  # noqa: E402
from avito_ranker.model import Ranker, dense_statistics, load_recipe  # noqa: E402
from hz_f5n_features import row_map  # noqa: E402  (hivaze's row order differs from ours: the same feed-id map as the writer)

torch.set_num_threads(8)
base, f5n = load_recipe("full_noenc"), load_recipe("full_noenc_f5n")
print("inputs:", base.view.n_inputs, "->", f5n.view.n_inputs)
assert f5n.view.n_inputs == base.view.n_inputs + 19
a = load_split("val", base.view, "cpu")
b = load_split("val", f5n.view, "cpu")
print("val inputs", tuple(a.inputs.shape), tuple(b.inputs.shape), a.inputs.dtype)
same = torch.equal(a.inputs, b.inputs[:, :base.view.n_inputs])
perm, _ = row_map("val", ["val"])
xf = np.load("/workspace/avito/xfeat_f5n/val_x.npy")
ours = torch.from_numpy(xf if perm is None else xf[perm]).to(b.inputs.dtype)
new = b.inputs[:, base.view.n_inputs:]
match = new.shape == ours.shape and torch.equal(new, ours)
print("first inputs identical:", same, "| new inputs == xfeat_f5n val:", match)
model = Ranker(f5n)
feeds = np.arange(b.n_feeds)
model.set_dense_scaling(*dense_statistics(b, feeds, f5n.view, n_batches=4))
model.eval()
finite = True
for chunk in b.plan_batches(feeds, shuffle=True, rng=np.random.default_rng(0))[:3]:
    batch = b.gather(chunk)
    with torch.no_grad():
        scores = model(batch)
    finite &= bool(torch.isfinite(scores).all())
    print("batch scores", tuple(scores.shape), "finite", bool(torch.isfinite(scores).all()))
print("SMOKE PASS" if same and match and finite else "SMOKE FAIL")
