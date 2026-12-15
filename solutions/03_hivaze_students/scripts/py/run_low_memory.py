"""Run a script of the open solution; with --host-table the item table of the train split (9.7 GB) stays in host RAM, so that training and
teacher scoring fit a 16 GB card. The batches are the same (third_party/hivaze_polish/hz_stale_common.py, HostTable).
    python -I run_low_memory.py [--host-table] scripts/04_train_member.py ARGS...          (from the folder of the open solution)"""
import runpy
import sys
from pathlib import Path

args = sys.argv[1:]
host_table = args[0] == "--host-table"
args = args[1:] if host_table else args
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/hivaze_polish"))
import hz_stale_common as common  # noqa: E402
from avito_ranker.data import loader  # noqa: E402

timing = {}
plain = loader.load_split


def load_split(split, view, device="cuda", *more, **named):
    if split != "train":
        return plain(split, view, device, *more, **named)
    tensors = common.load_with_host_table(plain, split, view, device, *more, **named) if host_table else plain(split, view, device, *more, **named)
    common.install_timer(tensors, timing)
    return tensors


assert "avito_ranker.training.train" not in sys.modules, "the trainer was imported before the loader was replaced"
loader.load_split = load_split
sys.argv = args
runpy.run_path(args[0], run_name="__main__")
print(common.memory_line(), flush=True)
print(common.speed_line(timing), flush=True)
