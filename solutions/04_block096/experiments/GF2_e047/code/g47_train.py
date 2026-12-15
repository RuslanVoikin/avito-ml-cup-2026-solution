"""GF2 base: experiments/GF_full_g/code/gf_train.py (= E048_nn.train line for line + resume + test preds) with the E047 preset.
E047 recipe (pipeline/run_all.sh step2): b1_full, --level 2 --epochs 8 --train-mod 1 --no-holdout-train --emb-cpu --max-min 0,
--pair 8, Adam 1e-2 / 3e-4 / 1e-3, cosine, clip 5, bs 512; budget 24000 (chunking only, same math).
  python -I g47_train.py train --seed 0 --root runs/GF2_e047/base --tag g47 --budget 24000 \
      --g-kwargs '{"histctx":true,"uh":true,"res":true,"cgraph":true,"sres":true}'
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g47net  # noqa: E402,F401  (sets gnet.E049_KW = E047_KW before gf_train uses it)
import gf_train  # noqa: E402  (GF module, unchanged)

assert gf_train.gnet is g47net.gnet and gf_train.gnet.E049_KW is g47net.E047_KW

if __name__ == "__main__":
    gf_train.main()
