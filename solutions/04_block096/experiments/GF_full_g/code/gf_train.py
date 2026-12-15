"""GF full-scale base: E049 base training (pipeline/run_all.sh step2, E048_nn.train) with the network G (gnet.py).

train() is E048_nn.train() line for line (same data b1_full, 8 epochs, Adam 1e-2 / 3e-4 / 1e-3, cosine over steps, clip 5,
bs 512 with length grouping, chunking by --budget = same math, no time limit), with these changes only (marked GF):
  - model = gnet.make_net(G_KW) instead of E048 Net(E049 args); checkpoint carries g_kwargs (gnet.ckpt_dict);
  - the train split carries the found-random flag (b["grp"]) -> rw3 loss weighting and the rlast epoch order, with the
    rw normalisation share computed on the actual training feeds (gnet.set_group);
  - resume: model / optimiser / scheduler / RNG state saved after every epoch (resume.pt), a restarted run continues
    from the next epoch (cudaErrorLaunchTimeout on long runs happened in PX/RM; batch lists are seeded by seed + epoch);
  - after training: val_pred.parquet, test_pred.parquet (b1/test), model.pt, params.json in --root/<tag>_s<seed>.
  - model.pt = final weights + network config (g_kwargs, e049 preset) + train_args (seed, epochs, bs, lr); saved atomically.
    If model.pt already exists, `train` does not train: it loads model.pt and writes val_pred / test_pred by the same predict
    code (= `predict --run DIR`; a model.pt from other settings is an error). Without model.pt the run trains as before
    (resume.pt included).
  - --smoke-steps N: debug run (forced worst-case batch first, no resume, prints peak GPU memory and the loss curve).

  python -I gf_train.py train --seed 0 --root runs/GF_full_g/base --tag gfull --budget 14000
  python -I gf_train.py predict --run runs/GF_full_g/base/gfull_s0         (val_pred + test_pred from model.pt)
  python -I gf_train.py predict-test --run runs/GF_full_g/base/gfull_s0
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import gnet  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

E = gnet.E
DR = gnet.DR
TRAIN_CACHE = DR / "data" / "cache" / "b1_full"
VAL_CACHE = DR / "data" / "cache" / "b1"


def write_pred(split, ids, s, path, f64=True):
    f, _, it = gnet.flat_arrays(split, ids)
    pl.DataFrame({"feed_id": split.feed[f].astype(np.int32), "item_id": it.astype(np.int32),
                  "score": s if f64 else s.astype(np.float32)}).write_parquet(path)


def predict_test_into(model, out, dev):
    te = gnet.Split("test", dev, True, cache=VAL_CACHE)
    ids = np.arange(len(te.feed))
    s = gnet.predict(model, te, torch.from_numpy(ids).to(dev))
    write_pred(te, ids, s.astype(np.float32), out / "test_pred.parquet", f64=False)
    n_nan = int(np.isnan(s).sum())
    print("test строк", len(s), "NaN", n_nan, flush=True)
    return len(s), n_nan


def train_args(args):
    """Настройки обучения, от которых зависят веса (--budget только режет батч на куски, математика та же, поэтому не входит)."""
    return {"seed": args.seed, "epochs": args.epochs, "bs": args.bs, "lr_w": args.lr_w, "lr_scalar": args.lr_scalar, "lr_net": args.lr_net}


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(args):
    from lab import ndcg_per_feed

    name = f"{args.tag}_s{args.seed}" + ("_smoke" if args.smoke_steps else "")
    out = Path(args.root) / name
    g_kw = json.loads(args.g_kwargs) if args.g_kwargs else dict(gnet.G_KW)
    if not args.smoke_steps and (out / "model.pt").exists():  # готовые итоговые веса: без обучения, только предсказания
        print("есть", out / "model.pt", "-> обучение пропущено, предсказания из чекпойнта", flush=True)
        return predict_run(out, g_kw, train_args(args))
    torch.set_num_threads(5)
    torch.manual_seed(args.seed)
    dev = "cuda"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    feed = np.load(TRAIN_CACHE / "train" / "feed.npy")
    group = gnet.found_random_group(feed)  # GF
    tr = gnet.Split("train", dev, True, cache=TRAIN_CACHE, emb_cpu=True, group=group)
    va = gnet.Split("val", dev, True, cache=VAL_CACHE)
    print("загружено", round(time.time() - t0), "сек, GPU", round(torch.cuda.memory_allocated() / 2**30, 2), "ГБ", flush=True)

    usable = (tr.npos_all > 0) & (tr.nneg_all > 0)
    tr_ids = np.flatnonzero(usable & (tr.h250 != 1))  # = E048: --train-mod 1 --no-holdout-train
    in_ids = np.flatnonzero(tr.h250 == 0)
    out_ids = np.flatnonzero(tr.h250 == 1)
    va_ids = np.arange(len(va.feed))
    print("лент обучения (полный набор)", len(tr_ids), flush=True)
    if args.smoke_steps:
        hl = tr.hlen.cpu().numpy() if hasattr(tr.hlen, "cpu") else tr.hlen
        full_h = tr_ids[hl[tr_ids] >= int(hl[tr_ids].max())]
        worst = full_h[np.argsort(-tr.mlen_np[full_h], kind="stable")[:args.bs]]  # longest feeds among max-history feeds
        rest = np.random.default_rng(0).permutation(np.setdiff1d(tr_ids, worst))[: args.bs * 3]
        tr_ids = np.sort(np.r_[worst, rest])
        smoke_bl = [worst] + [rest[i * args.bs:(i + 1) * args.bs] for i in range(3)]
    share = gnet.set_group(group, tr_ids, Path(args.root) / "group_b1full.npy")  # GF
    print("лент обучения", len(tr_ids), "найденных случайных", int(group[tr_ids].sum()), f"доля {share:.5f}",
          "контроль в обучении/отложено", len(in_ids), len(out_ids), flush=True)
    vf, vt, vi = gnet.flat_arrays(va, va_ids)
    nd = lambda fl, s: float(ndcg_per_feed(fl[0], s.astype(np.float64), fl[1]).mean())  # noqa: E731

    model = gnet.make_net(g_kw).to(dev)  # GF
    print("G:", g_kw, "rlast", gnet.rlast_state(), "R_SHARE", gnet.Q1.R_SHARE, flush=True)
    va_t = torch.from_numpy(va_ids).to(dev)
    init = None if args.smoke_steps else nd((vf, vt), gnet.predict(model, va, va_t))
    print("val до обучения", init, "параметров", sum(p.numel() for p in model.parameters()), flush=True)

    scal = [model.log_T, model.raw_d, model.log_a, model.u_w]
    rest = [p for n, p in model.named_parameters() if n != "W" and not any(p is q for q in scal)]
    opt = torch.optim.Adam([{"params": scal, "lr": args.lr_scalar}, {"params": [model.W], "lr": args.lr_w}, {"params": rest, "lr": args.lr_net}])
    steps = args.epochs * (len(tr_ids) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * min(t, steps) / max(steps, 1))))
    epochs_log, n_step, ep0 = [], 0, 0
    rpath = out / "resume.pt"
    budgets = []
    if rpath.exists() and not args.smoke_steps:  # GF: resume after a crash
        ck = torch.load(rpath, map_location=dev, weights_only=True)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        torch.set_rng_state(ck["rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        epochs_log, n_step, ep0, budgets = ck["epochs_log"], ck["n_step"], ck["epoch"] + 1, ck["budget_hist"]
        print("продолжение с эпохи", ep0, "шаг", n_step, flush=True)
    budgets = budgets + [{"from_epoch": ep0, "budget": args.budget}]
    smoke_log = []
    for ep in range(ep0, args.epochs):
        bl = gnet.batches(tr_ids, tr.mlen_np, args.bs, args.seed + ep)
        if args.smoke_steps:
            bl = (smoke_bl * args.smoke_steps)[: args.smoke_steps]
        run, n, te = 0.0, 0, time.time()
        for ids in bl:
            opt.zero_grad(set_to_none=True)
            nsub = int(np.ceil(len(ids) * tr.mlen_np[ids].max() / args.budget))
            loss = 0.0
            for part in np.array_split(ids, nsub):
                li = model.loss(tr.batch(torch.from_numpy(part).to(dev))) * (len(part) / len(ids))
                li.backward()
                loss += li.item()
            nn.utils.clip_grad_norm_(rest, 5.0)
            opt.step()
            sched.step()
            run, n, n_step = run + loss, n + 1, n_step + 1
            if not np.isfinite(run):
                raise RuntimeError(f"лосс не конечен, шаг {n_step}")
            if args.smoke_steps:
                smoke_log.append(round(loss, 5))
            if n % 300 == 0:
                print(f"ep{ep} шаг {n}/{len(bl)} лосс {run / n:.4f} a {model.log_a.exp().item():.2f} {(time.time() - te) / n * 1000:.0f} мс/шаг, "
                      f"GPU пик {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ", flush=True)
        if args.smoke_steps:
            print("smoke loss по шагам", smoke_log, flush=True)
            print(f"smoke {(time.time() - te) / max(n, 1) * 1000:.0f} мс/шаг, GPU пик {torch.cuda.max_memory_allocated() / 2**30:.2f} ГБ", flush=True)
            break
        row = {"epoch": ep, "train_loss": run / max(n, 1), "val_ndcg": nd((vf, vt), gnet.predict(model, va, va_t)), "sec": round(time.time() - te)}
        epochs_log.append(row)
        print(row, flush=True)
        torch.save({"epoch": ep, "n_step": n_step, "epochs_log": epochs_log, "state": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                    "budget_hist": budgets}, out / "resume.tmp")
        (out / "resume.tmp").replace(rpath)

    tp = time.time()
    s_val = gnet.predict(model, va, va_t)
    write_pred(va, va_ids, s_val, out / "val_pred.parquet")
    nd_val = nd((vf, vt), s_val)
    vday = pl.DataFrame({"feed_id": va.feed}).join(pl.read_parquet(DR / "runs/064_random_train/val_day.parquet"), on="feed_id", how="left",
                                                    maintain_order="left")["day"].to_numpy()
    ndf = ndcg_per_feed(vf, s_val.astype(np.float64), vt)
    params = {"cmd": " ".join(sys.argv), "g_kwargs": g_kw, "e049": {k: (list(v) if isinstance(v, tuple) else v) for k, v in gnet.E049_KW.items()},
              "seed": args.seed, "epochs": args.epochs, "bs": args.bs, "lr_w": args.lr_w, "lr_scalar": args.lr_scalar, "lr_net": args.lr_net,
              "budget_hist": budgets, "train_feeds": len(tr_ids), "found_random_train": int(group[tr_ids].sum()), "r_share": share, "steps": steps,
              "init_val": init, "epochs_log": epochs_log, "ndcg_val": nd_val, "ndcg_22": float(ndf[vday == 22].mean()), "ndcg_24": float(ndf[vday == 24].mean()),
              "T": model.log_T.exp().item(), "d": torch.sigmoid(model.raw_d).item(), "a": model.log_a.exp().item(), "u_w": model.u_w.item()}
    if args.smoke_steps:
        params |= {"smoke_steps": args.smoke_steps, "smoke_loss": smoke_log}
    else:
        params["ndcg_train_in"] = nd(gnet.flat_arrays(tr, in_ids), gnet.predict(model, tr, torch.from_numpy(in_ids).to(dev)))
        params["ndcg_train_out"] = nd(gnet.flat_arrays(tr, out_ids), gnet.predict(model, tr, torch.from_numpy(out_ids).to(dev)))
    save_atomic(gnet.ckpt_dict(model, g_kw, gnet.E049_KW, {"train_args": train_args(args)}), out / "model.pt")
    del tr
    torch.cuda.empty_cache()
    n_te, nan_te = predict_test_into(model, out, dev)
    params |= {"test_rows": n_te, "test_nan": nan_te, "val_rows": int(len(s_val)), "val_nan": int(np.isnan(s_val).sum()),
               "sec": round(time.time() - t0), "sec_pred": round(time.time() - tp), "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in params.items() if k not in ("epochs_log", "smoke_loss")}, ensure_ascii=False), flush=True)


def predict_run(run, g_kw=None, targs=None, dev="cuda"):
    """Предсказания из готового model.pt тем же кодом, что в конце train: val_pred.parquet (float64), затем test_pred.parquet
    (float32), те же строки и порядок. g_kw / targs (из train) сверяются с чекпойнтом; params.json обучения не трогается,
    итог пишется в predict.json (и в params.json, если его нет)."""
    from lab import ndcg_per_feed

    torch.set_num_threads(5)
    run = Path(run)
    t0 = time.time()
    model, ck = gnet.load_net(run / "model.pt", dev)
    e049 = {k: (list(v) if isinstance(v, tuple) else v) for k, v in gnet.E049_KW.items()}
    bad = {}
    if g_kw is not None and ck["e049"] != e049:  # из train: пресет сети этого сценария (gf_train — E049, g47_train — E047)
        bad["e049"] = (ck["e049"], e049)
    if g_kw is not None and ck["g_kwargs"] != dict(g_kw):
        bad["g_kwargs"] = (ck["g_kwargs"], dict(g_kw))
    if targs is not None and "train_args" in ck and ck["train_args"] != targs:
        bad["train_args"] = (ck["train_args"], targs)
    if bad:
        raise SystemExit(f"{run / 'model.pt'}: чекпойнт от других настроек (было, сейчас) {bad}; удалите его, чтобы обучить заново")
    va = gnet.Split("val", dev, True, cache=VAL_CACHE)
    va_ids = np.arange(len(va.feed))
    vf, vt, _ = gnet.flat_arrays(va, va_ids)
    s_val = gnet.predict(model, va, torch.from_numpy(va_ids).to(dev))
    write_pred(va, va_ids, s_val, run / "val_pred.parquet")
    vday = pl.DataFrame({"feed_id": va.feed}).join(pl.read_parquet(DR / "runs/064_random_train/val_day.parquet"), on="feed_id", how="left",
                                                    maintain_order="left")["day"].to_numpy()
    ndf = ndcg_per_feed(vf, s_val.astype(np.float64), vt)
    del va
    torch.cuda.empty_cache()
    n_te, nan_te = predict_test_into(model, run, dev)
    res = {"cmd": " ".join(sys.argv), "from_checkpoint": str(run / "model.pt"), "g_kwargs": ck["g_kwargs"], "e049": ck["e049"],
           "train_args": ck.get("train_args"), "ndcg_val": float(ndf.mean()), "ndcg_22": float(ndf[vday == 22].mean()),
           "ndcg_24": float(ndf[vday == 24].mean()), "val_rows": int(len(s_val)), "val_nan": int(np.isnan(s_val).sum()),
           "test_rows": n_te, "test_nan": nan_te, "sec": round(time.time() - t0),
           "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    txt = json.dumps(res, ensure_ascii=False, indent=1)
    (run / "predict.json").write_text(txt, encoding="utf-8")
    if not (run / "params.json").exists():
        (run / "params.json").write_text(txt, encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False), flush=True)


def predict(args):
    predict_run(Path(args.run))


def predict_test(args):
    dev = "cuda"
    model, _ = gnet.load_net(Path(args.run) / "model.pt", dev)
    predict_test_into(model, Path(args.run), dev)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--bs", type=int, default=512)
    t.add_argument("--lr-w", type=float, default=3e-4)
    t.add_argument("--lr-scalar", type=float, default=1e-2)
    t.add_argument("--lr-net", type=float, default=1e-3)
    t.add_argument("--budget", type=int, default=14000, help="предел B*M в одном куске батча (та же математика)")
    t.add_argument("--root", required=True)
    t.add_argument("--tag", default="gfull")
    t.add_argument("--g-kwargs", default="", help="JSON поверх E049; по умолчанию gnet.G_KW (конфигурация G)")
    t.add_argument("--smoke-steps", type=int, default=0)
    q = sp.add_parser("predict-test")
    q.add_argument("--run", required=True)
    q2 = sp.add_parser("predict", help="val_pred + test_pred из готового model.pt, без обучения")
    q2.add_argument("--run", required=True)
    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "predict":
        predict(args)
    else:
        predict_test(args)


if __name__ == "__main__":
    main()
