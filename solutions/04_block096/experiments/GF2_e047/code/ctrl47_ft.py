"""GF2 control FT: the F47R (E069) recipe through bench/ft.py on the ORIGINAL E047 bases (runs/047_full_pair/fullpair8_s{k}),
to check that the bench FT path reproduces E069 (pipeline E064_nn.py) bit for bit — then G-F47R vs E069 is a matched pair.
bench/ft.py is imported unchanged; added: family "E069" (init fullpair8, budget 24000, same lists / cache as E070) and a
build_model for E047 checkpoints (they carry no "shape" key) -> pipeline/E047_nn.py Net, as E064_nn.py does.
  python -I ctrl47_ft.py --name GF2_ctrl47_o0 --family E069 --seed-offset 0
"""
import importlib.util
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "bench"))
_sp = importlib.util.spec_from_file_location("bench_ft_ctrl47", WT / "bench" / "ft.py")
ft = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(ft)
_sp2 = importlib.util.spec_from_file_location("e047_ctrl", WT / "pipeline" / "E047_nn.py")
E47 = importlib.util.module_from_spec(_sp2)
_sp2.loader.exec_module(E47)
ft.FAMILY["E069"] = dict(ft.FAMILY["E070"], init="runs/047_full_pair/fullpair8_s{k}/model.pt", budget=24000)
_orig = ft.build_model


def build_model(ck, dev):
    if "shape" in ck:
        return _orig(ck, dev)
    assert ck["level"] == 2 and ck["pair"] and not ck.get("lesion") and not ck.get("comp")
    m = E47.Net(2, heads=ck["heads"], t_init=tuple(ck["t_init"]), pair=ck["pair"], pair_only=ck["pair_only"]).to(dev)  # = E064_nn.py
    m.load_state_dict(ck["state"])
    return m


ft.build_model = build_model

if __name__ == "__main__":
    ft.main()
