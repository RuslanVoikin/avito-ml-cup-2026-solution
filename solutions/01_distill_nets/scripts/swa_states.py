"""Average the saved snapshot weights of a run into one state dict (SWA over the last K evaluations).

train_nn.py --save-snap-states keeps the EMA weights of the last max(K, K2) evaluations in <run>/snap_states.pt; their
plain average is a single model in the same late-training basin (stochastic weight averaging, Izmailov et al. 2018) —
one forward pass instead of K, e.g. for cheaper / smoother teacher logits on the train chunks.
    python -I scripts/swa_states.py runs/nn-169 6   ->  runs/nn-169/model_swa6.pt
"""
import sys
from pathlib import Path

import torch


def main(run_dir: str, k: int) -> None:
    states = torch.load(Path(run_dir) / "snap_states.pt", map_location="cpu", weights_only=True)[-k:]
    avg = {}
    for name, value in states[0].items():
        if value.is_floating_point():
            avg[name] = sum(s[name].double() for s in states).div(len(states)).to(value.dtype)
        else:  # integer buffers (e.g. counters): keep the newest
            avg[name] = states[-1][name]
    out = Path(run_dir) / f"model_swa{k}.pt"
    torch.save(avg, out)
    print(f"averaged {len(states)} states -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)
