"""hz_stale_polish_member (research_1123, 01.12): the polish of hz_polish_member.py on a TEST-LIKE view of the popularity inputs.

The same stage as the polish (2 epochs from the member's last step, dropout 0, the member's own teacher, the same seed and batch plan),
with one difference: every TRAINING batch reads its 8 popularity inputs through the age-binned mask of hz_stale_common.py, so that
"no counts" means in train what it means on test.  Val and test are read as stored.  Nothing installed is changed: the mask is put on
the train split object after the package has loaded it.

    cd /workspace/hivaze && AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python /workspace/agents/main/hzstale/hz_stale_polish_member.py \
        --member hz_s961f --device cuda:0                    # -> hz_s961f_stl   (exact twin: hz_s961f_pol)
    ... --member hz_s961f --trial-steps 40 --out-dir <scratch>   # GPU smoke
Own options (everything else is passed to hz_polish_member.py unchanged):
    --stale-dose 1.0      1 = train coverage moved all the way to the test's in every age bin;
                          0 = NO mask: the plain polish through this wrapper (bit for bit hz_polish_member.py) -> <member>_pol
    --stale-seed 0        seed of the fixed row draw
    --host-table          small cards (16 GB): the item table of the train split stays in host RAM (+9.7 GiB host RAM, same batches)
    --micro K             every training batch runs as K micro-batches with gradient accumulation (less activation memory)
    --polish-driver FILE  hz_polish_member.py (default: next to this file, then ../hzpol/)
With a mask only full-view members: a popularity-light member reads none of the 8 inputs and is refused.
Twin rule: the polish seed is the member's seed + 7000, so <member>_stl and <member>_pol see the same batches; run BOTH through this
wrapper with the same --host-table / --micro so that the pair differs by the mask alone.
At the end the run prints the peak GPU memory and the training speed (steps per second).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--stale-dose", type=float, default=1.0)
    own.add_argument("--stale-seed", type=int, default=0)
    own.add_argument("--host-table", action="store_true")
    own.add_argument("--micro", type=int, default=1)
    own.add_argument("--polish-driver", type=Path, default=None)
    own.add_argument("--repo", type=Path, default=Path.cwd())
    own.add_argument("--member", default=None)
    own.add_argument("--out-member", default=None)
    own.add_argument("--out-dir", type=Path, default=None)
    own.add_argument("--keep-dropout", action="store_true")
    args, rest = own.parse_known_args()
    if not args.member:
        raise SystemExit("--member is required")
    if not 0.0 <= args.stale_dose <= 1.0:
        raise SystemExit("--stale-dose must be in [0, 1] (0 = the plain polish)")
    if args.micro < 1:
        raise SystemExit("--micro must be >= 1")
    masked = args.stale_dose > 0
    out_member = args.out_member or f"{args.member}_{'stl' if masked else 'pol'}"
    driver = args.polish_driver or next((p for p in (HERE / "hz_polish_member.py", HERE.parent / "hzpol" / "hz_polish_member.py") if p.exists()), None)
    if driver is None or not Path(driver).exists():
        raise SystemExit("hz_polish_member.py not found: pass --polish-driver")

    sys.path.insert(0, str(args.repo.resolve()))
    sys.path.insert(0, str(HERE))
    import hz_stale_common as stale
    from avito_ranker.data import loader
    from avito_ranker.paths import path

    table = None
    if masked:
        table = stale.keep_table("train", "test", args.stale_dose)
        print(stale.describe(table), flush=True)
    else:
        print("stale mask: dose 0 -> no mask, this run is the plain polish", flush=True)
    run_dir = Path(args.out_dir) if args.out_dir else path("outputs.runs")
    state, timing = {}, {}
    plain_load_split = loader.load_split

    def load_split(split, view, device="cuda", *more, **named):
        if split == "train" and args.host_table:
            tensors = stale.load_with_host_table(plain_load_split, split, view, device, *more, **named)
        else:
            tensors = plain_load_split(split, view, device, *more, **named)
        if split == "train":
            if masked:
                state["mask"] = stale.install(tensors, stale.drop_rows("train", table, args.stale_seed))
            stale.install_timer(tensors, timing)
            state["train"] = True
        return tensors

    loader.load_split = load_split
    if args.micro > 1:
        stale.install_micro(args.micro)

    spec = importlib.util.spec_from_file_location("hz_polish_member", driver)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    sys.argv = [str(driver), "--member", args.member, "--out-member", out_member, "--repo", str(args.repo)] \
        + (["--out-dir", str(args.out_dir)] if args.out_dir else []) + (["--keep-dropout"] if args.keep_dropout else []) + rest
    base.main()
    if "train" not in state or (masked and "mask" not in state):
        raise SystemExit("the train split was never loaded through the patched loader: the run is a PLAIN polish, do not use it")
    print(stale.memory_line(), flush=True)
    print(stale.speed_line(timing), flush=True)
    if masked:
        stale.save_table(run_dir / "logs" / f"{out_member}.stale.json", table,
                         dict(member=args.member, out_member=out_member, seed=args.stale_seed, driver=str(driver), host_table=args.host_table,
                              micro=args.micro, **state["mask"]))
        print(f"stale table {run_dir / 'logs' / (out_member + '.stale.json')}")


if __name__ == "__main__":
    main()
