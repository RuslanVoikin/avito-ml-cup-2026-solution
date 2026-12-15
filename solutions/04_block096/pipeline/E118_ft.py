"""E118 (H21): копия analysis/E064_nn.py для дообучения E070 с лоссом E114 (--loss mix --lam 0.065: softmax + λ·NDCG-Loss2++,
функции из analysis/E118_nn.py = дословно E114), выход в runs/118_full_mix; модель с --shape грузится классом из analysis/E118_nn.py.

  python -I pipeline/E118_ft.py --cache data/cache/E064/s3 --emb-cpu --budget 14000 --list runs/064_random_train/ft_A_R.parquet --half A --seed 0 \
      --epochs 2 --eval-every 1000 --init runs/118_full_mix/fullmix_s0/model.pt --lr-mult 0.1 --loss mix --lam 0.065 --tag FMR_A_s0 --test

Ниже — исходное описание E064.
E064: L2 (E041, модель и параметры без изменений; код модели берётся из analysis/E046_nn.py) на заданном наборе лент.

  python -I pipeline/E064_nn.py --cache data/cache/E064/s2 --set R30 --half A --seed 0 --epochs 16 --tag R30_A_s0
  python -I pipeline/E064_nn.py --cache data/cache/E064/s2 --set V6 --half A ...       # ленты val дня h (6 000, n >= 10)
  python -I pipeline/E064_nn.py --cache data/cache/E064/s3 --list runs/064_random_train/step3_A_R1.parquet ...  # feed_id, w

Наборы R, C, O из runs/064_random_train/sets.parquet (E064_sets.py). Половина A = обучение отбора по 22.09, оценка на 24.09; B — наоборот.
Вес ленты w умножает её лосс, среднее по батчу берётся по числу лент (вес 3 значит втрое больший вклад).
Оценка: NDCG на днях val 22 и 24 отдельно и на отложенных лентах train h250 == 1, по эпохам только в журнал.
Выход runs/064_random_train/<tag>/: val_pred.parquet (весь val), params.json.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

spec = importlib.util.spec_from_file_location("e046", ROOT / "pipeline" / "E046_nn.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
OUT = ROOT / "runs" / "118_full_mix"
SEL = ROOT / "runs" / "064_random_train"
sp3 = importlib.util.spec_from_file_location("e118", ROOT / "pipeline" / "E118_nn.py")
N118 = importlib.util.module_from_spec(sp3)
sp3.loader.exec_module(N118)
LOSS = {"kind": "sm", "lam": 0.065, "mu": 10.0}
VAL_CACHE = ROOT / "data" / "cache" / "b1"


def feed_losses(model, b):
    """Как Net.loss, но лосс на ленту (для весов)."""
    L = model(b)
    m = b["in_m"]
    if LOSS["kind"] == "mix":
        return N118.mix_feed_losses(L, m, b["y"], LOSS["lam"], LOSS["mu"])
    pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
    neg_ls = torch.logsumexp(L.masked_fill(~neg, -float("inf")), dim=1, keepdim=True)
    lp = F.softplus(neg_ls - L.masked_fill(~pos, 0.0)) * pos
    return lp.sum(1) / pos.sum(1)


def build_model(ck, dev, model):
    """Класс сети по ключам чекпойнта; model — сеть по умолчанию (L2 E046), если ни один ключ не подходит.
    Один и тот же выбор при старте дообучения (--init) и при выводе из готового model.pt дообучения (--predict-only)."""
    if ck.get("copy"):  # E076: L2 + путь для копий, класс из analysis/E076_nn.py
        sp2 = importlib.util.spec_from_file_location("e076", ROOT / "pipeline" / "E076_nn.py")
        M2 = importlib.util.module_from_spec(sp2)
        sp2.loader.exec_module(M2)
        model = M2.CopyNet(2, copy=ck["copy"], copy_lesion=tuple(ck.get("copy_lesion", ()))).to(dev)
    elif ck.get("shape"):  # E049: E047 + сеть на пару (событие, кандидат), класс из analysis/E118_nn.py
        sp2 = importlib.util.spec_from_file_location("e118b", ROOT / "pipeline" / "E118_nn.py")
        M2 = importlib.util.module_from_spec(sp2)
        sp2.loader.exec_module(M2)
        model = M2.Net(2, heads=ck["heads"], t_init=tuple(ck["t_init"]), pair=ck["pair"], pair_only=ck["pair_only"], shape=ck["shape"],
                       conv_k=ck["conv_k"], conv_lesion=tuple(ck["conv_lesion"])).to(dev)
    elif ck.get("pair"):  # E047: та же L2 плюс попарная сеть, класс из analysis/E047_nn.py
        sp2 = importlib.util.spec_from_file_location("e047", ROOT / "pipeline" / "E047_nn.py")
        M2 = importlib.util.module_from_spec(sp2)
        sp2.loader.exec_module(M2)
        model = M2.Net(2, heads=ck["heads"], t_init=tuple(ck["t_init"]), pair=ck["pair"], pair_only=ck["pair_only"]).to(dev)
    return model


def write_test(model, out, dev):
    """test_pred.parquet (test из data/cache/b1/test): после обучения и при выводе из готового model.pt — один код."""
    te = M.Split("test", dev, True, cache=VAL_CACHE)
    ids = np.arange(len(te.feed))
    st = M.predict(model, te, torch.from_numpy(ids).to(dev))
    f, _, it = M.flat_arrays(te, ids)
    pl.DataFrame({"feed_id": te.feed[f].astype(np.int32), "item_id": it.astype(np.int32), "score": st.astype(np.float32)}).write_parquet(out / "test_pred.parquet")
    print("test строк", len(st), "NaN", int(np.isnan(st).sum()), flush=True)


def predict_only(a, out, dev):
    """--predict-only: дообучение уже сделано, есть <out>/model.pt. Без обучения пишет то, что читают следующие шаги:
    val_pred.parquet (весь val, те же строки, порядок, столбцы и типы, что после обучения) и с --test — test_pred.parquet.
    params.json пишется, только если его нет (журнал эпох и NDCG на отложенных лентах train без обучения не восстановить).
    Класс сети — по ключам самого model.pt (ключи базы пишутся туда при обучении); у старых чекпойнтов без них — по ключам --init."""
    from lab import ndcg_per_feed

    ck = torch.load(out / "model.pt", map_location=dev, weights_only=True)
    arch = ck if "init" in ck else (torch.load(ROOT / a.init, map_location=dev, weights_only=True) if a.init else {})
    model = build_model(arch, dev, M.Net(2).to(dev))
    model.load_state_dict(ck["state"])
    print("дообучение есть:", out / "model.pt", "— обучение пропущено, только вывод", flush=True)
    va = M.Split("val", dev, True, cache=VAL_CACHE)
    vday = pl.DataFrame({"feed_id": va.feed}).join(pl.read_parquet(SEL / "val_day.parquet"), on="feed_id", how="left", maintain_order="left")["day"].to_numpy()
    va_ids = np.arange(len(va.feed))
    if a.limit:
        va_ids = va_ids[:2000]
    vf, vt, vi = M.flat_arrays(va, va_ids)
    s_val = M.predict(model, va, torch.from_numpy(va_ids).to(dev))
    pl.DataFrame({"feed_id": va.feed[vf].astype(np.int32), "item_id": vi.astype(np.int32), "score": s_val}).write_parquet(out / "val_pred.parquet")
    fin = {f"val{d}": float(ndcg_per_feed(vf[vday[vf] == d], s_val[vday[vf] == d].astype(np.float64), vt[vday[vf] == d]).mean()) for d in (22, 24)}
    day_eval = 24 if a.half == "A" else 22
    print("val из чекпойнта", {k: round(v, 5) for k, v in fin.items()}, flush=True)
    if not (out / "params.json").exists():
        params = {"loss": a.loss, "lam": a.lam, "mu": a.mu, "init": a.init, "lr_mult": a.lr_mult, "set": a.set or a.list, "half": a.half, "seed": a.seed, "epochs": a.epochs, "bs": a.bs,
                  "day_eval": day_eval, "final": fin, "ndcg_eval_day": fin[f"val{day_eval}"], "из_чекпойнта": True}
        (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.test:
        del va
        if dev == "cuda":
            torch.cuda.empty_cache()
        write_test(model, out, dev)


def main():
    from lab import ndcg_per_feed

    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--set", default="")
    p.add_argument("--list", default="")
    p.add_argument("--half", required=True, choices=["A", "B"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr-w", type=float, default=3e-4)
    p.add_argument("--lr-scalar", type=float, default=1e-2)
    p.add_argument("--lr-net", type=float, default=1e-3)
    p.add_argument("--budget", type=int, default=40000)
    p.add_argument("--emb-cpu", action="store_true")
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--tag", required=True)
    p.add_argument("--init", default="", help="дообучение: старт с весов model.pt (E046), шаги lr умножаются на --lr-mult")
    p.add_argument("--lr-mult", type=float, default=1.0)
    p.add_argument("--loss", default="sm", choices=["sm", "mix"])
    p.add_argument("--lam", type=float, default=0.065)
    p.add_argument("--mu", type=float, default=10.0)
    p.add_argument("--dev", default="cuda", help="cpu — только для проверки")
    p.add_argument("--limit", type=int, default=0, help="проверка: столько лент обучения и 2000 лент val")
    p.add_argument("--test", action="store_true", help="после обучения сохранить model.pt и test_pred.parquet (test из data/cache/b1/test)")
    p.add_argument("--predict-only", action="store_true", help="не обучать: val_pred (и с --test test_pred) из готового <выход>/<tag>/model.pt")
    a = p.parse_args()

    torch.set_num_threads(5)
    torch.manual_seed(a.seed)
    dev = a.dev
    LOSS.update(kind=a.loss, lam=a.lam, mu=a.mu)
    print("лосс", LOSS, flush=True)
    out = OUT / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if a.predict_only:
        return predict_only(a, out, dev)
    t0 = time.time()
    va = M.Split("val", dev, True, cache=VAL_CACHE)
    vday = pl.DataFrame({"feed_id": va.feed}).join(pl.read_parquet(SEL / "val_day.parquet"), on="feed_id", how="left", maintain_order="left")["day"].to_numpy()
    use_val = a.set.startswith("V")
    tr = va if use_val else M.Split(str(ROOT / a.cache), dev, True, cache="/", emb_cpu=a.emb_cpu)
    print("загружено", round(time.time() - t0), "сек, GPU", round((torch.cuda.memory_allocated() if dev == "cuda" else 0) / 2**30, 2), "ГБ", flush=True)

    usable = (tr.npos_all > 0) & (tr.nneg_all > 0)
    day_train = 22 if a.half == "A" else 24
    day_eval = 24 if a.half == "A" else 22
    w_all = np.ones(len(tr.feed), np.float32)
    if use_val:
        cand = np.flatnonzero(usable & (vday == day_train) & (tr.mlen_np >= 10))
        k = int(a.set[1:]) * 1000
        tr_ids = np.sort(np.random.default_rng(0).permutation(cand)[:k])
    else:
        if a.list:
            lst = pl.read_parquet(ROOT / a.list)
        else:
            s = pl.read_parquet(SEL / "sets.parquet")
            lst = s.filter((pl.col("set") == a.set) & pl.col("half").is_in([a.half, "-"])).select("feed_id", pl.lit(1.0).alias("w"))
        pos = pl.DataFrame({"feed_id": tr.feed, "i": np.arange(len(tr.feed))}).join(lst, on="feed_id")
        assert pos.height == lst.height, (pos.height, lst.height)
        tr_ids = pos["i"].to_numpy()
        w_all[tr_ids] = pos["w"].to_numpy().astype(np.float32)
        tr_ids = np.sort(tr_ids[usable[tr_ids]])
        assert not (tr.h250[tr_ids] == 1).any(), "отложенные ленты train попали в обучение"
    if a.limit:
        tr_ids = np.sort(np.random.default_rng(0).permutation(tr_ids)[: a.limit])
    print("лент обучения", len(tr_ids), "средний вес", round(float(w_all[tr_ids].mean()), 4), flush=True)
    w_t = torch.from_numpy(w_all).to(dev)

    va_ids = np.arange(len(va.feed))
    if a.limit:
        va_ids = va_ids[:2000]
    vf, vt, vi = M.flat_arrays(va, va_ids)
    dmask = {d: vday[vf] == d for d in (22, 24)}
    if use_val:
        ho = None
    else:
        ho_ids = np.flatnonzero(tr.h250 == 1)
        if a.limit:
            ho_ids = ho_ids[:500]
        hof = M.flat_arrays(tr, ho_ids)
        ho_t = torch.from_numpy(ho_ids).to(dev)
    va_t = torch.from_numpy(va_ids).to(dev)

    def evaluate():
        s = M.predict(model, va, va_t)
        r = {f"val{d}": float(ndcg_per_feed(vf[m], s[m].astype(np.float64), vt[m]).mean()) for d, m in dmask.items()}
        if not use_val:
            sh = M.predict(model, tr, ho_t)
            r["train_ho"] = float(ndcg_per_feed(hof[0], sh.astype(np.float64), hof[1]).mean())
        return r, s

    model = M.Net(2).to(dev)
    init_arch = {}  # ключи архитектуры базы: пишутся в model.pt дообучения, чтобы вывод из него не зависел от --init
    if a.init:
        ck = torch.load(ROOT / a.init, map_location=dev, weights_only=True)
        assert ck["level"] == 2 and not ck.get("lesion") and not ck.get("comp"), "ожидается L2 без лесионов"
        init_arch = {k: v for k, v in ck.items() if k != "state"}
        model = build_model(ck, dev, model)
        model.load_state_dict(ck["state"])
        a.lr_w, a.lr_scalar, a.lr_net = a.lr_w * a.lr_mult, a.lr_scalar * a.lr_mult, a.lr_net * a.lr_mult
        print("старт с", a.init, "lr x", a.lr_mult, "val до дообучения", {k: round(v, 5) for k, v in evaluate()[0].items()}, flush=True)
    scal = [model.log_T, model.raw_d, model.log_a, model.u_w]
    rest = [q for n, q in model.named_parameters() if n != "W" and not any(q is x for x in scal)]
    opt = torch.optim.Adam([{"params": scal, "lr": a.lr_scalar}, {"params": [model.W], "lr": a.lr_w}, {"params": rest, "lr": a.lr_net}])
    spe = len(tr_ids) // a.bs
    steps = a.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * min(t, steps) / max(steps, 1))))
    every = a.eval_every or max(1, a.epochs // 4)
    log = []
    for ep in range(a.epochs):
        bl = M.batches(tr_ids, tr.mlen_np, a.bs, a.seed + ep)
        run, n, te = 0.0, 0, time.time()
        for ids in bl:
            opt.zero_grad(set_to_none=True)
            nsub = int(np.ceil(len(ids) * tr.mlen_np[ids].max() / a.budget))
            loss = 0.0
            for part in np.array_split(ids, nsub):
                pt = torch.from_numpy(part).to(dev)
                li = (feed_losses(model, tr.batch(pt)) * w_t[pt]).sum() / len(ids)
                li.backward()
                loss += li.item()
            nn.utils.clip_grad_norm_(rest, 5.0)
            opt.step()
            sched.step()
            run, n = run + loss, n + 1
            if not np.isfinite(run):
                raise RuntimeError("лосс не конечен")
        row = {"epoch": ep, "train_loss": run / max(n, 1), "sec": round(time.time() - te)}
        if (ep + 1) % every == 0 and ep + 1 < a.epochs:
            row.update(evaluate()[0])
        log.append(row)
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    fin, s_val = evaluate()
    pl.DataFrame({"feed_id": va.feed[vf].astype(np.int32), "item_id": vi.astype(np.int32), "score": s_val}).write_parquet(out / "val_pred.parquet")
    params = {"loss": a.loss, "lam": a.lam, "mu": a.mu, "init": a.init, "lr_mult": a.lr_mult, "set": a.set or a.list, "half": a.half, "seed": a.seed, "epochs": a.epochs, "bs": a.bs, "train_feeds": int(len(tr_ids)), "steps": steps,
              "mean_w": float(w_all[tr_ids].mean()), "day_eval": day_eval, "final": fin, "ndcg_eval_day": fin[f"val{day_eval}"], "epochs_log": log,
              "sec": round(time.time() - t0), "gpu_peak_gb": round((torch.cuda.max_memory_allocated() if dev == "cuda" else 0) / 2**30, 1)}
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in params.items() if k != "epochs_log"}, ensure_ascii=False), flush=True)
    if a.test:
        torch.save({**init_arch, "level": 2, "loss": a.loss, "pair": getattr(model, "pair", 0), "copy": getattr(model, "copy", None), "copy_lesion": sorted(getattr(model, "copy_lesion", ())),
                    "init": a.init, "state": model.state_dict()}, out / "model.pt")
        del tr, va
        if dev == "cuda":
            torch.cuda.empty_cache()
        write_test(model, out, dev)


if __name__ == "__main__":
    main()
