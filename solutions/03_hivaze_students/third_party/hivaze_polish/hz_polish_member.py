"""hz_polish_member (research_1123, 29.11): POLISH of one trained member of the GitHub pipeline (hivaze/avito-personal-ranking-2026).

Our own polish (s55 / s58: 2 more epochs from the final state with dropout 0 and a small step, the member's own teacher) gave a score
displacement that extrapolates: blend + 2 x (polished - original) helps at family level.  The GitHub students
train with dropout 0.1 in every block and were never polished.  This driver does the same stage inside their package without changing
one installed file:

  * start = the member's stored checkpoint (the last step of its run), its own recipe (read from the checkpoint), its own teacher;
  * dropout 0 in every layer (attention weights, feed-forward, residual branches, retrieval); --keep-dropout = the control twin;
  * the regime of the end of their cooldown: production-order loss at its end weight, random-order batches with the recipe's
    probability, the recipe's batch sizes and weight decay, AdamW + Muon built fresh by the package;
  * step size: linear warm-up over --warmup steps, then a cosine from --lr to --lr-end over the whole run (the shape of our polish:
    1e-4 -> 1e-5; their run ended at 6e-5);
  * the last step is kept; outputs as 04_train_member.py writes them: checkpoints/<out>.pt, logs/<out>.log,
    predictions/nn_<out>_trainonly_{val,test}.npy.  Nothing is replaced.

Before the first step the loaded model is scored on val and compared with the value stored in the checkpoint: a wrong checkpoint,
view or scaling stops the run ("start check").

    cd /workspace/hivaze && AVITO_HOST_INPUTS=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python /workspace/agents/main/hzpol/hz_polish_member.py \
        --member hz_s961f --device cuda:0                       # -> hz_s961f_pol
    ... --member hz_s961f --keep-dropout                        # control continuation -> hz_s961f_con
    ... --member hz_s961f --trial-steps 40 --out-dir <scratch>  # GPU smoke: 40 steps, outputs outside the run folder
AVITO_ARCH must be unset (the package's own Ranker).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

START_TOLERANCE = 2e-4      # allowed |val NDCG of the loaded model - value stored in the checkpoint|
SEED_SHIFT = 7000           # polish seed = member seed + this, unless --seed is given


def polish_rate(step: int, total: int, peak: float, floor: float, warmup: int) -> float:
    """Step size of polish step ``step`` (from 0): linear warm-up times a cosine from ``peak`` to ``floor`` over ``total`` steps."""
    ramp = min(1.0, (step + 1) / max(1, warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(step, total) / max(1, total)))
    return ramp * (floor + (peak - floor) * cosine)


def dropout_sites(model) -> list[tuple[str, float]]:
    """Every place of the model that drops units in training: nn.Dropout modules and float ``dropout`` attributes (attention)."""
    import torch.nn as nn
    sites = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout):
            sites.append((name, float(module.p)))
        elif isinstance(getattr(module, "dropout", None), float):
            sites.append((f"{name}.dropout", float(module.dropout)))
    return sites


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--member", required=True, help="trained member to polish (checkpoints/<member>.pt of the run folder)")
    parser.add_argument("--out-member", default=None, help="name of the result (default <member>_pol, with --keep-dropout <member>_con)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="checkpoint file, if not <run folder>/checkpoints/<member>.pt")
    parser.add_argument("--recipe", type=Path, default=None, help="training recipe (default: the one named in the checkpoint)")
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="checkout of the package (default: the current folder)")
    parser.add_argument("--out-dir", type=Path, default=None, help="run folder for the outputs (default outputs.runs)")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4, help="step size after the warm-up")
    parser.add_argument("--lr-end", type=float, default=1e-5, help="step size at the last step")
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout of the polish (0 = the polish)")
    parser.add_argument("--keep-dropout", action="store_true", help="control twin: the member's own dropout, everything else equal")
    parser.add_argument("--seed", type=int, default=None, help=f"default: the member's seed + {SEED_SHIFT}")
    parser.add_argument("--eval-every", type=int, default=None, help="steps between two val scores in the log (default: the recipe's)")
    parser.add_argument("--trial-steps", type=int, default=0, help="smoke run: stop after this many steps (warm-up shortened)")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def polish(args, checkpoint, recipe, seed: int, dropout: float, device, log):
    """Load the splits, rebuild the member with the polish dropout, check it, run the steps.

    Returns the polished model, its val scores and a summary.  The train split is freed when this returns.
    """
    import numpy as np
    import torch

    from avito_ranker.data.loader import load_split
    from avito_ranker.model.checkpoint import build_ranker
    from avito_ranker.paths import path
    from avito_ranker.training.cooldown import ExplorationBatches, exploration_pool
    from avito_ranker.training.optim import build_optimizers, set_learning_rate
    from avito_ranker.training.train import (GRADIENT_CLIP, LOSS_SAMPLE_EVERY, input_names, load_teacher, plan_run, training_loss,
                                             validation_ndcg)

    info = checkpoint.info
    torch.manual_seed(seed)
    plan_recipe = replace(recipe, epochs=args.epochs, select_from_step=1 if recipe.holdout_feeds else recipe.select_from_step)
    run_plan = plan_run(plan_recipe, seed)                          # numpy only; the member's own holdout stays out
    batches = run_plan.plan[:args.trial_steps] if args.trial_steps else run_plan.plan
    total = len(batches)
    warmup = min(args.warmup, max(1, total // 10)) if args.trial_steps else args.warmup
    config = checkpoint.config
    train = load_split("train", config.view, device)
    val = load_split("val", config.view, device)
    log(f"[data] {train.summary()}")
    log(f"[data] {val.summary()}")
    log(f"train-stage extra features ({config.view.n_inputs}): {input_names(config)}")

    checkpoint.config = replace(config, dropout=dropout)            # the weights do not depend on it
    model = build_ranker(checkpoint).to(device)
    if type(model).__name__ != "Ranker":
        raise SystemExit(f"built a {type(model).__name__}: unset AVITO_ARCH, this stage is for the package's own Ranker")
    sites = dropout_sites(model)
    active = [name for name, p in sites if p > 0]
    log(f"dropout: member {config.dropout}, this run {dropout}; {len(sites)} dropout sites, {len(active)} active")
    if (dropout == 0) != (not active):
        raise SystemExit(f"dropout switch failed: asked for {dropout}, active sites {active[:5]}")

    start_scores, start_val = validation_ndcg(model, val)
    stored_val = info.get("val_ndcg")
    log(f"start: val_ndcg {start_val:.5f}, checkpoint says {stored_val if stored_val is None else round(stored_val, 5)}")
    if stored_val is not None and abs(start_val - stored_val) > START_TOLERANCE:
        raise SystemExit(f"start check FAILED: the loaded model scores {start_val:.5f} on val, the checkpoint says {stored_val:.5f}")
    source_val_file = path("outputs.runs") / "predictions" / f"nn_{args.member}_trainonly_val.npy"
    if source_val_file.exists():
        log(f"start: max |score - stored val prediction| {float(np.abs(start_scores - np.load(source_val_file)).max()):.2e}")
    log("start check OK")

    start_state = {key: value.detach().float().cpu().clone() for key, value in model.state_dict().items()
                   if value.dtype.is_floating_point and not key.startswith("dense_")}
    train.set_domain_mix(run_plan.exploration)
    exploration = torch.from_numpy(run_plan.exploration).to(device)
    optimizers = build_optimizers(model, args.lr, recipe.weight_decay)
    teacher = None
    if recipe.teacher:
        teacher = load_teacher(recipe.teacher, train.n_candidates, device)
        log(f"teacher {recipe.teacher} ({path(f'teachers.{recipe.teacher}').name}), weight {recipe.teacher_weight}")
    pool = exploration_pool(run_plan.feeds, run_plan.exploration)
    explorer = ExplorationBatches(train, pool, recipe.exploration_probability, seed + 1, recipe.max_candidates, recipe.max_feeds)
    eval_every = args.eval_every or recipe.eval_every
    log(f"polish: {total} steps ({run_plan.steps_per_epoch} per epoch), warm-up {warmup}, step size {args.lr:g} -> {args.lr_end:g}, "
        f"production-order weight {recipe.position_weight_end}, random-order batches with probability "
        f"{recipe.exploration_probability} (pool {len(pool)} feeds), training feeds {len(run_plan.feeds)}")

    loss_sum, loss_n = 0.0, 0
    started = time.time()
    model.train()
    for step, batch_feeds in enumerate(batches):
        rate = polish_rate(step, total, args.lr, args.lr_end, warmup)
        set_learning_rate(optimizers, rate)
        if explorer.replaces():
            batch_feeds = explorer.next()
        batch = train.gather(batch_feeds, with_positions=True)
        loss = training_loss(model, batch, recipe, teacher, exploration, recipe.position_weight_end)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
        for optimizer in optimizers:
            optimizer.step()
        if step % LOSS_SAMPLE_EVERY == 0 or args.trial_steps:
            loss_sum, loss_n = loss_sum + loss.item(), loss_n + 1
        if (step + 1) % eval_every == 0 or step == total - 1:
            _, val_now = validation_ndcg(model, val)
            mean_loss = loss_sum / loss_n if loss_n else float("nan")
            log(f"step {step + 1}/{total} loss {mean_loss:.4f} val_ndcg {val_now:.5f} lr {rate:.2e} "
                f"{(time.time() - started) / 60:.1f} min, exploration batches so far {explorer.used}")
            loss_sum, loss_n = 0.0, 0
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise SystemExit("non-finite weights after the polish; nothing written")
    train_minutes = round((time.time() - started) / 60, 1)
    end_state = model.state_dict()
    moved = math.sqrt(sum(float(((end_state[key].detach().float().cpu() - value) ** 2).sum()) for key, value in start_state.items()))
    log(f"weights moved {100 * moved / math.sqrt(sum(float((value ** 2).sum()) for value in start_state.values())):.2f} % of their norm")
    val_scores, val_score = validation_ndcg(model, val)
    summary = dict(kept_step=total, total_steps=total, train_minutes=train_minutes, val_ndcg=val_score, holdout_ndcg=None)
    return model, val_scores, summary, start_val


def main() -> None:
    args = parse_arguments()
    sys.path.insert(0, str(args.repo.resolve()))
    import torch

    from avito_ranker.data.loader import load_split
    from avito_ranker.model.checkpoint import read_checkpoint, save_checkpoint
    from avito_ranker.paths import path, recipe_dir
    from avito_ranker.training.predict import predict, save_scores, tf32_matmul
    from avito_ranker.training.train import RunFiles, RunLog, TrainingRecipe

    run_dir = Path(args.out_dir) if args.out_dir else path("outputs.runs")
    source_file = args.checkpoint or path("outputs.runs") / "checkpoints" / f"{args.member}.pt"
    out_member = args.out_member or f"{args.member}_{'con' if args.keep_dropout else 'pol'}"
    files = RunFiles.under(run_dir, out_member)
    files.refuse_existing()
    device = torch.device(args.device)

    checkpoint = read_checkpoint(source_file)
    info = checkpoint.info
    stored = info.get("recipe") or {}
    recipe_file = args.recipe or recipe_dir() / f"{stored.get('recipe', '')}.toml"
    if not recipe_file.exists():
        raise SystemExit(f"{source_file}: recipe file {recipe_file} not found; pass --recipe")
    recipe = TrainingRecipe.read(recipe_file)
    if recipe.model != checkpoint.config:
        raise SystemExit(f"recipe {recipe.name} does not describe the model of {source_file.name}: "
                         f"{recipe.model.view.n_inputs} inputs / width {recipe.model.d_model} / dropout {recipe.model.dropout} against "
                         f"{checkpoint.config.view.n_inputs} / {checkpoint.config.d_model} / {checkpoint.config.dropout}")
    for key in ("teacher", "teacher_weight", "max_feeds", "max_candidates"):
        if key in stored and stored[key] != recipe.settings()[key]:
            raise SystemExit(f"recipe {recipe.name}: {key} = {recipe.settings()[key]!r}, the member was trained with {stored[key]!r}")
    if info.get("kept_step") != info.get("total_steps"):
        print(f"note: {source_file.name} holds step {info.get('kept_step')} of {info.get('total_steps')} (a selected step, not the last)")
    seed = args.seed if args.seed is not None else int(info.get("seed", 0)) + SEED_SHIFT
    dropout = checkpoint.config.dropout if args.keep_dropout else args.dropout
    polish_settings = dict(source=args.member, source_val_ndcg=info.get("val_ndcg"), epochs=args.epochs, lr=args.lr, lr_end=args.lr_end,
                           warmup=args.warmup, dropout=dropout, source_dropout=checkpoint.config.dropout, seed=seed,
                           trial_steps=args.trial_steps, position_weight=recipe.position_weight_end)

    log = RunLog(files.log)
    log(f"==== {time.ctime()} args: {dict(variant=out_member, seed=seed, polish=polish_settings, **recipe.settings())}")
    view = checkpoint.config.view
    with tf32_matmul(True):
        model, val_scores, summary, start_val = polish(args, checkpoint, recipe, seed, dropout, device, log)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        files.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(files.checkpoint, model, name=out_member, seed=seed, recipe=recipe.settings(), polish=polish_settings, **summary)
        save_scores(files.predictions["val"], val_scores)
        log(f"kept step {summary['kept_step']} val_ndcg {summary['val_ndcg']:.5f} (start {start_val:.5f}, change "
            f"{summary['val_ndcg'] - start_val:+.5f}); train time {summary['train_minutes']} min")
        test = load_split("test", view, device)
        save_scores(files.predictions["test"], predict(model, test))
        log(f"saved {files.checkpoint.name} and the val and test predictions")
    print(f"checkpoint {files.checkpoint}\nlog {files.log}\n" + "\n".join(map(str, files.predictions.values())))


if __name__ == "__main__":
    main()
