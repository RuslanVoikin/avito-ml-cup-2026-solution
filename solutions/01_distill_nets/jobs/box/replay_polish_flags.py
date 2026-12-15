"""Member-specific train_nn.py flags that REPLAY one production polish run from its own run.json (s86, 03.12).

    python3 -I replay_polish_flags.py runs/orig_json/nn-905.json  ->  --init runs/nn-333-last --distill runs/teacher16 --xfeat-dir ... --seed 2403 ...

The 36 polished members of the finals (nn-671..674, 701..718, 771..774, 901..910) were trained without --save-snap-states, so the
snapshot-averaged weights behind their stored predictions are lost.  s86 re-runs each polish with the SAME start state (last snapshot
of its base), seed, teacher, inputs and masks and keeps the snapshot states (code hand-in).  The shared recipe goes on the command line
of s86; this helper prints only what differs per member and exits 2 (reason on stderr) when the run.json departs from that shared
recipe, so a member with an unexpected recipe is skipped, never polished with the wrong options.
"""
import json
import sys

j = json.load(open(sys.argv[1]))
expect = {"stop_aux": 0.3, "i2v_dir": "runs/multi_clean_tables", "i2v_cos": "64:192", "distill_weight": 2.0, "distill_form": "softmax",
          "distill_temp": 1.0, "distill_shift": 0.0, "ema": 0.999, "amp": "fp16", "fast": True, "end_bias": True, "fp32_head": True,
          "mask_separate": True, "item_mlp": True, "item_hidden": 4, "item_layers": 3, "cross_head": 2, "hist_mask": 0.15,
          "mask_aux_weight": 1.0, "xfeat_host": True, "loss": "listwise", "ndcg_weight": 0.0, "batch_size": 128, "optimizer": "adamw",
          "recency_halflife": 0.0, "reweight_to": None, "distill_anneal_to": 1.0, "kd_extra_times": 1, "sam_rho": 0.0,
          "polish": True, "epochs": 2, "lr": 1e-4, "snap_evals": 6}
bad = {k: (j.get(k), v) for k, v in expect.items() if j.get(k) != v}
if len(j.get("train", [])) != 8:
    bad["train"] = (len(j.get("train", [])), 8)
for k in ("init", "distill", "xfeat_dir", "seed"):
    if not j.get(k):
        bad[k] = (j.get(k), "required")
if bad:
    print(f"recipe differs: {bad}", file=sys.stderr)
    sys.exit(2)
out = [f"--init {j['init']}", f"--distill {j['distill']}", f"--xfeat-dir {j['xfeat_dir']}", f"--seed {j['seed']}"]
if j.get("f5_head"):
    out.append(f"--f5-head {j['f5_head']} --f5-head-in {j.get('f5_head_in', 'static')}")
if j.get("holdout_randp"):
    out.append(f"--holdout-randp {j['holdout_randp']} --holdout-thr {j.get('holdout_thr', 0.5)}")
if j.get("i2v_age_mask"):
    out.append(f"--i2v-age-mask {j['i2v_age_mask']}")
if j.get("i2v_hist_mask"):
    out.append(f"--i2v-hist-mask {j['i2v_hist_mask']}")
print(" ".join(out))
