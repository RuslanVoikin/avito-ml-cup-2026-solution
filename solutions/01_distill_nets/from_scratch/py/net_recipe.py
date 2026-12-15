"""The training command of any of the 63 networks, from its own record manifests/run_json/<network>.json.

    net_recipe.py list RUN_JSON_DIR reference|base|polish [--one-per-recipe]     names of a group, in training order
    net_recipe.py show RUN_JSON                                                  the options of scripts/train_nn.py
    net_recipe.py train RUN_JSON --solution1 DIR --work DIR [--trial-minutes M]  train it in DIR/runs/<network>, then compare the new record
    net_recipe.py alias RUN_JSON_DIR --work DIR                                  (trial) link the untrained members to the trained one of their recipe

Every key of the record is either turned into an option, known to be a result or a derived value, or stops the script: a setting is never
dropped silently. After training, the settings in the new run.json are compared with the record (the trial differs in the training time only).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VALUE = {  # key of run.json -> (option, its default in train_nn.py)
    "d": ("--d", 128), "heads": ("--heads", 4), "cross_layers": ("--cross-layers", 2), "self_layers": ("--self-layers", 2),
    "hist_layers": ("--hist-layers", 0), "dropout": ("--dropout", 0.1), "obs_dropout": ("--obs-dropout", 0.0), "hist_mask": ("--hist-mask", 0.0),
    "num_emb": ("--num-emb", 0), "mask_recency": ("--mask-recency", 0.0), "item_hidden": ("--item-hidden", 2), "item_layers": ("--item-layers", 2),
    "cross_head": ("--cross-head", 0), "user_tokens": ("--user-tokens", 1), "drop_path": ("--drop-path", 0.0), "pop3": ("--pop3", ""),
    "since": ("--since", ""), "until": ("--until", ""), "amp": ("--amp", "bf16"), "optimizer": ("--optimizer", "adamw"), "epochs": ("--epochs", 2),
    "batch_size": ("--batch-size", 128), "lr": ("--lr", 1e-3), "ema": ("--ema", 0.0), "loss": ("--loss", "listwise"),
    "ndcg_weight": ("--ndcg-weight", 0.0), "ndcg_alpha": ("--ndcg-alpha", 1.0), "cat_loss": ("--cat-loss", 0.0), "mask_aux_weight": ("--mask-aux", 0.0),
    "mask_cat_weight": ("--mask-cat", 0.0), "type_aux_weight": ("--type-aux", 0.0), "hist_cl_weight": ("--hist-cl", 0.0),
    "seq_aux_weight": ("--seq-aux", 0.0), "distill": ("--distill", None), "distill_weight": ("--distill-weight", 1.0),
    "distill_temp": ("--distill-temp", 1.0), "distill_form": ("--distill-form", "softmax"), "distill_shift": ("--distill-shift", 0.0),
    "reweight_to": ("--reweight-to", None), "recency_halflife": ("--recency-halflife", 0.0), "match_aux_weight": ("--match-aux", 0.0),
    "future_dir": ("--future-dir", None), "sid": ("--sid", None), "distill_gate": ("--distill-gate", 1.0), "ssl_extra": ("--ssl-extra", ""),
    "hist_age_dir": ("--hist-age-dir", ""), "i2v_dir": ("--i2v-dir", ""), "ssl_extra_weight": ("--ssl-extra-weight", 1.0),
    "ssl_extra_batch": ("--ssl-extra-batch", 0), "aug_cand_drop": ("--aug-cand-drop", 0.0), "aug_hist_drop": ("--aug-hist-drop", 0.0),
    "pos_prior": ("--pos-prior", -1.0), "patience": ("--patience", 0), "max_minutes": ("--max-minutes", 0.0), "seed": ("--seed", 0),
    "post_contact_weight": ("--post-contact-weight", 1.0), "distill_anneal_to": ("--distill-anneal-to", 1.0), "mix_val_even": ("--mix-val-even", 0),
    "mix_val_all": ("--mix-val-all", 0), "kd_extra_times": ("--kd-extra-times", 1), "sam_rho": ("--sam-rho", 0.0), "sam_from": ("--sam-from", 0.8),
    "snap_evals": ("--snap-evals", 0), "init": ("--init", ""), "ua_prod": ("--ua-prod", ""), "xfeat_dir": ("--xfeat-dir", ""),
    "i2v_cos": ("--i2v-cos", ""), "f5_head": ("--f5-head", 0), "f5_head_in": ("--f5-head-in", "numeric"), "stop_aux": ("--stop-aux", 0.0),
    "holdout_randp": ("--holdout-randp", ""), "holdout_thr": ("--holdout-thr", 0.5), "i2v_age_mask": ("--i2v-age-mask", ""),
    "i2v_hist_mask": ("--i2v-hist-mask", "")}
SWITCH = {  # key -> (option when true, option when false); all are off by default except use_pos
    **{k: ("--" + k.replace("_", "-"), None) for k in (
        "collab", "v2", "pop_c1", "pos_context", "sim_bias", "time_context", "fp32_head", "gated_attn", "no_head_numeric", "ctx_norm", "item_mlp", "knrm",
        "dup_types", "interleave", "co_attn", "user_mlp", "item_mlp_cat", "uv_prod", "mask_separate", "end_bias", "pointwise_cross", "pep_gates",
        "user_film", "fast", "xfeat_host", "leak_nuisance", "distill_skip_future", "polish")},
    "use_pos": ("--pos", "--no-pos")}
EMPTY = ("nuisance_idx", "sid_levels", "online_teachers", "kd_extra", "pos_prior_curve", "val_contaminated")        # must be empty: no recipe uses them
DERIVED = {"train", "n_numeric", "i2v_dim", "f5_cols", "parameters",                                                  # follow from the inputs
           "mask_aux", "mask_cat", "hist_cl", "seq_aux", "future", "match_aux", "hist_age", "i2v", "type_aux",          # "is the weight above 0"
           "holdout_feeds", "holdout_rows", "holdout_chunks",
           "best_val", "snap_val", "snap_val_a", "snap_val_b", "last_val", "mean_last_val", "snaplong_evals", "snaplong_val", "snaplong_val_a",
           "snaplong_val_b", "history", "minutes"}                                                                      # results
RESULTS = {"best_val", "snap_val", "snap_val_a", "snap_val_b", "last_val", "mean_last_val", "snaplong_val", "snaplong_val_a", "snaplong_val_b",
           "history", "minutes"}
TRIAL_MAY_DIFFER = {"max_minutes", "snap_evals", "snaplong_evals", "train", "holdout_feeds", "holdout_rows", "holdout_chunks"}


def local(key, value):
    """paths of the training machine -> paths relative to the work folder"""
    return value.removeprefix("/workspace/avito/") if key == "xfeat_dir" and value else value


def options(record: dict) -> list[str]:
    unknown = set(record) - set(VALUE) - set(SWITCH) - set(EMPTY) - DERIVED
    if unknown:
        raise SystemExit(f"settings without a known option: {sorted(unknown)}")
    used = [k for k in EMPTY if record.get(k)]
    if used:
        raise SystemExit(f"settings this script does not support: {used}")
    out = []
    for key, (option, default) in VALUE.items():
        value = local(key, record.get(key, default))
        if value is not None and value != default:
            out += [option, str(value)]
    for key, (on, off) in SWITCH.items():
        value = bool(record.get(key, key == "use_pos"))
        if value and key != "use_pos":
            out.append(on)
        elif not value and off:
            out.append(off)
    # not kept in run.json, the same for all 63: evaluation every 8000 steps (visible in "history"), 12 long snapshots, saved snapshot weights
    if record["history"][0]["step"] != 8000:
        raise SystemExit(f"evaluation step {record['history'][0]['step']} instead of 8000")
    return out + ["--eval-every", "8000", "--snap-evals-long", "12", "--save-snap-states"]


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def group_of(record: dict) -> str:
    if record.get("polish"):
        return "polish"
    return "reference" if "runs/multi_tables" in record["i2v_dir"] else "base"                  # the three networks behind teacher 16 come first


def recipe_key(record: dict) -> str:
    """Members with equal keys differ only in the seed (and, for the polish, in the base network of the same recipe)."""
    return " ".join(f"{a}" for a in options({**record, "seed": 0, "init": ""}))


def trained_names(run_json: Path) -> dict[str, str]:
    """(trial) network -> the trained network of the same recipe"""
    first, out = {}, {}
    for name, record in records(run_json):
        out[name] = first.setdefault(recipe_key(record), name)
    return out


def records(run_json: Path):
    return [(p.stem, load(p)) for p in sorted(Path(run_json).glob("nn-*.json"), key=lambda p: int(p.stem[3:]))]


def train(args) -> int:
    record, name = load(args.run_json), Path(args.run_json).stem
    work = args.work.resolve(); out = work / "runs" / name
    opts = options(record)
    if record.get("init"):  # the polish starts from the last snapshot of its base network
        base = record["init"].removeprefix("runs/").removesuffix("-last"); start = work / record["init"]
        if args.trial_minutes:  # only one network per recipe was trained
            start = work / f"runs/{trained_names(Path(args.run_json).parent)[base]}-last"; base = start.name.removesuffix("-last")
            opts[opts.index("--init") + 1] = f"runs/{start.name}"
        if not (start / "model.pt").exists():
            import torch
            start.mkdir(parents=True, exist_ok=True)
            states = torch.load(work / "runs" / base / "snap_states.pt", map_location="cpu", weights_only=True)
            torch.save(states[-1], start / "model.part"); shutil.copy(work / "runs" / base / "run.json", start / "run.json")
            os.replace(start / "model.part", start / "model.pt")
    if args.trial_minutes:
        for option, value in (("--max-minutes", args.trial_minutes), ("--eval-every", 50), ("--snap-evals", 2), ("--snap-evals-long", 2)):
            if option in opts:
                opts[opts.index(option) + 1] = str(value)
            else:
                opts += [option, str(value)]
    if out.exists():  # an interrupted attempt: the trainer refuses to write into an existing folder
        if (out / "test_scores_snap.npy").exists() and "partial" not in load(out / "run.json"):
            print(f"{out}: finished before"); return compare(record, load(out / "run.json"), bool(args.trial_minutes))
        aside = out.with_name(f"{name}.interrupted-{int(out.stat().st_mtime)}"); out.rename(aside); print("interrupted attempt moved to", aside)
    chunks = [a for c in os.environ["AVITO_CHUNKS"].split() for a in ("--train", f"data/compact/{c}")]
    command = [sys.executable, "-I", str(args.solution1 / "scripts/train_nn.py"), *chunks, *opts, "--out", f"runs/{name}"]
    print(" ".join(command), flush=True)
    code = subprocess.run(command, cwd=work).returncode
    return code or compare(record, load(out / "run.json"), bool(args.trial_minutes))


def compare(record: dict, new: dict, trial: bool) -> int:
    skip = RESULTS | (TRIAL_MAY_DIFFER | {"init"} if trial else set())
    diff = {k: (record.get(k), new.get(k)) for k in sorted(set(record) | set(new)) if k not in skip and local(k, record.get(k)) != new.get(k)}
    print("settings against the record:", f"DIFFERENT {diff}" if diff else f"equal ({len(set(record) - skip)} keys)", flush=True)
    return 3 if diff else 0


def alias(args) -> None:
    for name, source in trained_names(args.run_json_dir).items():
        target = args.work / "runs" / name
        if source != name and not target.exists():
            target.symlink_to(source)
            print(name, "->", source)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("list"); p.add_argument("run_json_dir", type=Path); p.add_argument("group"); p.add_argument("--one-per-recipe", action="store_true")
    p = sub.add_parser("show"); p.add_argument("run_json", type=Path)
    p = sub.add_parser("train"); p.add_argument("run_json", type=Path); p.add_argument("--solution1", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True); p.add_argument("--trial-minutes", type=float, default=0.0)
    p = sub.add_parser("alias"); p.add_argument("run_json_dir", type=Path); p.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    if args.action == "list":
        source = trained_names(args.run_json_dir)
        print(" ".join(n for n, r in records(args.run_json_dir) if group_of(r) == args.group and (not args.one_per_recipe or source[n] == n)))
    elif args.action == "show":
        print(" ".join(options(load(args.run_json))))
    elif args.action == "train":
        raise SystemExit(train(args))
    else:
        alias(args)


if __name__ == "__main__":
    main()
