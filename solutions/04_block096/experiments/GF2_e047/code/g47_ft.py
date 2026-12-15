"""GF2 fine-tune = F47R (E069) protocol on the G-E047 bases, via experiments/GF_full_g/code/gf_ft.py (bench/ft.py unchanged).
F47R (pipeline/run_all.sh step3): E064_nn.py FT from runs/047_full_pair/fullpair8_s{k}, 100k ft_{A,B}_R feeds (post weights),
cache E064/s3, 2 epochs, LR x0.1, cosine, clip 5, bs 512, budget 24000, runs A<-s0, B<-s1, A<-s1, B<-s0, seed = start.
= the E070 protocol of bench/ft.py except init and budget -> family "GF" with GF_INIT / GF_FT_BUDGET set here.
The checkpoint carries the E047 preset (ckpt["e049"] = E047_KW), so gf_ft.build_model builds the G-E047 net.
  python -I g47_ft.py --name GF2_ft47_o0 --seed-offset 0
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("GF_INIT", str(Path(__file__).resolve().parents[3] / "runs/GF2_e047/base") + "/g47_s{k}/model.pt")
os.environ.setdefault("GF_FT_BUDGET", "24000")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g47net  # noqa: E402,F401
import gf_ft  # noqa: E402

assert gf_ft.ft.FAMILY["GF"]["budget"] == int(os.environ["GF_FT_BUDGET"])

if __name__ == "__main__":
    if "--family" not in sys.argv:
        sys.argv += ["--family", "GF"]
    gf_ft.ft.main()
