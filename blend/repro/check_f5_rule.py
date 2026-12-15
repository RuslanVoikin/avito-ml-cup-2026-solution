"""Level 1, after step 3: the hand rule on f5 that apply_item_dynamics.py has added is the one that make_c9t15.py (step 5) will subtract.

    python -I repro/check_f5_rule.py BLEND_BEFORE BLEND_AFTER SCALE
Stops if the difference of the two blends on val is not SCALE x the rule (+0.2 up, -0.05 down, -0.45 frozen, +0.3 short-up).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
from apply_item_dynamics import dynamics_term  # noqa: E402
from avito.io import Split  # noqa: E402

before, after = (np.load(Path(d) / "val_scores.npy").astype(np.float64) for d in sys.argv[1:3])
rule, _ = dynamics_term(Split("data/compact/val"), 0.2, -0.05, -0.45, 0.3)
error = np.abs(after - before - float(sys.argv[3]) * rule)
if not np.isfinite(error).all() or error.max() >= 1e-4:
    raise SystemExit(f"the added f5 rule differs from the rule to be subtracted: {error.max()}")
print(f"f5 rule: largest difference {error.max():.1e}")
