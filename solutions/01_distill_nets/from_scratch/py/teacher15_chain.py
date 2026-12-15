"""Teacher 15 from the raw data: 52 networks in 15 generations, every generation taught by the average of earlier ones (teacher15_chain.json).

    teacher15_chain.py list GENERATION [--one-per-recipe]                  networks of a generation
    teacher15_chain.py ready GENERATION                                    teachers complete after this generation
    teacher15_chain.py members TEACHER
    teacher15_chain.py trainer --solution1 DIR --work DIR                  scripts/train_nn.py with --stop-after-eval-step (only nn-30 and nn-31 need it)
    teacher15_chain.py train NETWORK --solution1 DIR --work DIR [--trial-minutes M]     train it in DIR/runs/<network>, compare run.json with the record
    teacher15_chain.py alias --work DIR                                    (trial) link the untrained members to the trained one of their recipe
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CHAIN = json.loads((Path(__file__).resolve().parent.parent / "teacher15_chain.json").read_text())
NETS, TEACHERS = CHAIN["networks"], CHAIN["teachers"]
TRIAL_MAY_DIFFER = {"max_minutes", "snap_evals", "snaplong_evals"}
STOP = [  # (text of scripts/train_nn.py, the same text with the new option)
    ('@click.option("--max-minutes", default=0.0',
     '@click.option("--stop-after-eval-step", default=0, help="stop right after this scheduled val evaluation (0: no limit)")\n@click.option("--max-minutes", default=0.0'),
    ("patience, device, max_minutes, prefetch", "patience, device, stop_after_eval_step, max_minutes, prefetch"),
    ('                        evaluate(f"epoch{epoch}")\n                    if max_minutes',
     '                        evaluate(f"epoch{epoch}")\n                        if step == stop_after_eval_step:\n'
     '                            raise StopTraining(f"scheduled evaluation limit at step {step}")\n                    if max_minutes')]


def trained_names() -> dict[str, str]:
    """(trial) network -> the trained network of the same recipe: equal options apart from the seed and the teacher"""
    first, out = {}, {}
    for name, net in NETS.items():
        o = net["options"].split()
        for flag in ("--seed", "--distill"):
            if flag in o:
                del o[o.index(flag):o.index(flag) + 2]
        out[name] = first.setdefault(" ".join(o), name)
    return out


def trainer(args) -> None:
    text = (args.solution1 / "scripts/train_nn.py").read_text()
    for old, new in STOP:
        if text.count(old) != 1:
            raise SystemExit(f"scripts/train_nn.py has changed: {text.count(old)} places like {old[:60]!r}")
        text = text.replace(old, new)
    (args.work / "train_nn_stop.py").write_text(text)


def set_option(options: list[str], flag: str, value) -> None:
    if flag in options:
        options[options.index(flag) + 1] = str(value)
    else:
        options += [flag, str(value)]


def train(args) -> int:
    net, out = NETS[args.network], args.work / "runs" / args.network
    options = net["options"].split()
    if args.trial_minutes:
        for flag, value in (("--max-minutes", args.trial_minutes), ("--eval-every", 50), ("--snap-evals", 2), ("--snap-evals-long", 2)):
            set_option(options, flag, value)
        if "--stop-after-eval-step" in options:
            set_option(options, "--stop-after-eval-step", 100)
    if out.exists():  # an interrupted attempt: the trainer refuses to write into an existing folder
        if (out / "run.json").exists() and "partial" not in json.loads((out / "run.json").read_text()):
            print(f"{out}: finished before"); return compare(net, out, bool(args.trial_minutes))
        aside = out.with_name(f"{args.network}.interrupted-{int(out.stat().st_mtime)}"); out.rename(aside); print("interrupted attempt moved to", aside)
    script = args.work / "train_nn_stop.py" if "--stop-after-eval-step" in options else args.solution1 / "scripts/train_nn.py"
    chunks = [a for c in os.environ["AVITO_CHUNKS"].split() for a in ("--train", f"data/compact/{c}")]
    command = [sys.executable, "-I", str(script), *chunks, *options, "--out", f"runs/{args.network}"]
    print(" ".join(command), flush=True)
    return subprocess.run(command, cwd=args.work).returncode or compare(net, out, bool(args.trial_minutes))


def compare(net: dict, out: Path, trial: bool) -> int:
    new = json.loads((out / "run.json").read_text())
    keys = [k for k in net["record"] if not (trial and k in TRIAL_MAY_DIFFER)]
    diff = {k: (net["record"][k], new.get(k)) for k in keys if net["record"][k] != new.get(k) and not (k not in new and not net["record"][k])}
    print("settings against the record:", f"DIFFERENT {diff}" if diff else f"equal ({len(keys)} keys)", flush=True)
    print(f"val NDCG {new.get('best_val')}, the original run {net['val']}", flush=True)
    return 3 if diff else 0


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("list"); p.add_argument("generation", type=int); p.add_argument("--one-per-recipe", action="store_true")
    p = sub.add_parser("ready"); p.add_argument("generation", type=int)
    p = sub.add_parser("members"); p.add_argument("teacher")
    p = sub.add_parser("trainer"); p.add_argument("--solution1", type=Path, required=True); p.add_argument("--work", type=Path, required=True)
    p = sub.add_parser("train"); p.add_argument("network"); p.add_argument("--solution1", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True); p.add_argument("--trial-minutes", type=float, default=0.0)
    p = sub.add_parser("alias"); p.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    if args.action == "list":      # long networks first, so that the cards finish together
        source = trained_names()
        names = [n for n, net in NETS.items() if net["generation"] == args.generation and (not args.one_per_recipe or source[n] == n)]
        print(" ".join(sorted(names, key=lambda n: -(NETS[n]["minutes"] or 0))))
    elif args.action == "ready":
        print(" ".join(t for t, m in TEACHERS.items() if max(NETS[n]["generation"] for n in m) == args.generation))
    elif args.action == "members":
        print(" ".join(TEACHERS[args.teacher]))
    elif args.action == "trainer":
        trainer(args)
    elif args.action == "train":
        raise SystemExit(train(args))
    else:
        for folder in ("runs", "runs/t15_scores"):
            (args.work / folder).mkdir(parents=True, exist_ok=True)
            for name, source in trained_names().items():
                target = args.work / folder / name
                if source != name and not target.exists() and not target.is_symlink():
                    target.symlink_to(source); print(target, "->", source)


if __name__ == "__main__":
    main()
