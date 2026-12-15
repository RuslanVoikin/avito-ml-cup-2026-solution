"""GF2: G_arch on the E047 base (L2 + pair net k = 8, runs/047_full_pair/fullpair8_s{0,1}).

No network code is copied. E047 = pipeline/E048_nn.py Net(level 2, pair=8, shape="") — E048_nn.py is a copy of
E047_nn.py whose only addition is --shape ("без него модель та же (L2)"); with shape="" no module is created and the
forward skips the shape branch (CPU test smoke_cpu.py: bit-identical to pipeline/E047_nn.py on the real checkpoint).
The GF port (experiments/GF_full_g/code/gnet.py -> bench-M chain MQ26 -> MQ16 -> MQ13 -> MQ9 -> MQ6 -> MQ1 -> E048) is
reused as is; this module only swaps its preset: gnet.E049_KW <- E047_KW (read at call time by make_net / ckpt_dict /
gf_train params), so the G_arch modules {histctx, uh, res, cgraph, sres} attach to the same hooks (h_proj, head_in,
similarity S, s_bilinear s) with identical code. All five are defined on E047: they use only E048 L2 internals
(H, C, u, hm/cm, h_proj, head_in, S, s) and none uses the conv profile of E049 (shape="conv"), so none is dropped.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GF = HERE.parents[1] / "GF_full_g" / "code"
sys.path.insert(0, str(GF))
import gnet  # noqa: E402  (GF module, unchanged)

E = gnet.E
# E047 preset = runs/047_full_pair/fullpair8_s0/params.json: heads 4, t_init (0.02, 0.05, 0.1, 0.3), pair 8, no pair_only,
# no comp, no lesions; shape "" (conv_k / conv_lesion unused without a shape: E048 defaults)
E047_KW = {"heads": E.HEADS, "t_init": tuple(E.T_INIT), "pair": 8, "pair_only": False, "shape": "", "conv_k": 5, "conv_lesion": ()}
G_ARCH = {"histctx": True, "uh": True, "res": True, "cgraph": True, "sres": True}
gnet.E049_KW = E047_KW  # the GF code reads the preset from this module global
