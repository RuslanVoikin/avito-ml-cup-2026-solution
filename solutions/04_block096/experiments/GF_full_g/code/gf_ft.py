"""GF fine-tune: the E070 protocol of bench/ft.py (unchanged code) on the G full bases instead of E049.

bench/ft.py is imported, not edited. Three module globals are rebound before its main() runs:
  ft.M            -> gnet (G Split / predict / flat_arrays / batches; RLAST off, so batches() = plain E048 batches)
  ft.build_model  -> gnet.load_net-equivalent from the GF checkpoint (G net, schedule flags dropped)
  ft.FAMILY["GF"] -> init GF_INIT (template with {k}, default runs/GF_full_g/base/gfull_s{k}/model.pt), same budget,
                     same lists ft_{A,B}_R and cache E064/s3 as E070.
Everything else is the E070 protocol as reproduced by ctrl_off0: --starts 2 (A<-s0, B<-s1, A<-s1, B<-s0), 2 epochs,
LR x0.1, cosine, clip 5, bs 512, post weights, loss = ft.feed_losses (per-feed softmax; no rw weighting: all FT feeds are
found-random anyway). Matched control: runs/bench/ft/ctrl_off0 (= E070 bit for bit, ledger ft_ctrl_off0).

  python -I gf_ft.py --family GF --name GF_ft_o0 --seed-offset 0      (all bench/ft.py arguments pass through)
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gnet  # noqa: E402

BENCH = HERE.parents[2] / "bench"
sys.path.insert(0, str(BENCH))
_sp = importlib.util.spec_from_file_location("bench_ft_gf", BENCH / "ft.py")
ft = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(ft)

INIT = os.environ.get("GF_INIT", str(gnet.DR / "runs/GF_full_g/base/gfull_s{k}/model.pt"))
ft.FAMILY["GF"] = dict(ft.FAMILY["E070"], init=INIT, budget=int(os.environ.get("GF_FT_BUDGET", ft.FAMILY["E070"]["budget"])))
ft.M = gnet


def build_model(ck, dev):
    assert ck.get("gf"), "GF fine-tune needs a GF checkpoint (gnet.ckpt_dict)"
    m = gnet.make_net(ck["g_kwargs"], ck["e049"], train=False).to(dev)
    m.load_state_dict(ck["state"])
    assert not gnet.Q6.RLAST["on"]
    print("GF init", {k: v for k, v in ck["g_kwargs"].items()}, flush=True)
    return m


ft.build_model = build_model

if __name__ == "__main__":
    if "--family" not in sys.argv:
        sys.argv += ["--family", "GF"]
    ft.main()
