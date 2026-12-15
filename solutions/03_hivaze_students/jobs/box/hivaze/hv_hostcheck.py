"""Bit-identity check of the HOST-INPUTS patch (26.11): load a split normally and with AVITO_HOST_INPUTS=1 on the same GPU,
gather the same batches, compare every tensor of the Batch exactly. Prints PASS / FAIL.
    cd /workspace/hivaze && .venv/bin/python /workspace/agents/main/hivaze/hv_hostcheck.py val
"""
import os
import sys

import numpy as np
import torch

split = sys.argv[1] if len(sys.argv) > 1 else "val"
from avito_ranker.data import loader  # noqa: E402

os.environ["AVITO_HOST_INPUTS"] = "0"
a = loader.load_split(split, "full_noenc", "cuda:0")
os.environ["AVITO_HOST_INPUTS"] = "1"
b = loader.load_split(split, "full_noenc", "cuda:0")
print(f"normal: inputs on {a.inputs.device}, host: inputs on {b.inputs.device}; host_inputs flags {a.host_inputs} / {b.host_inputs}")
batches = a.plan_batches(np.arange(a.n_feeds), shuffle=True, rng=np.random.default_rng(0))[:40]
bad = 0
for feeds in batches:
    x, y = a.gather(feeds), b.gather(feeds)
    for name, value in vars(x).items():
        if isinstance(value, torch.Tensor):
            other = getattr(y, name)
            if value.shape != other.shape or value.dtype != other.dtype or not torch.equal(value, other):
                bad += 1
                print("DIFF", name, tuple(value.shape), tuple(other.shape))
print(f"{len(batches)} batches compared: {'PASS' if bad == 0 else f'FAIL ({bad} tensors differ)'}")
