"""Стенд T, GPU: быстрое дообучение готовой полной модели семейства E070 с крючком для нового компонента (нулевой старт).

Протокол E070 (pipeline/run_all.sh, step3 / ft): старт с полной E049 (runs/048_profile/fullk1pair_s{0,1}/model.pt),
2 эпохи, шаг ×0.1, косинус, вес ленты post, 100 тыс. найденных случайных лент своей половины (ft_{A,B}_R.parquet).
Половина A — отбор по 22.09, оценка на 24.09; B — наоборот. Модель для дня B не видит меток дня B.

  python -I bench/ft.py --name ctrl_s0                       # контроль без правки
  python -I bench/ft.py --name H301 --hook bench/hooks/linear.py --feat F.parquet          # новый компонент
  python -I bench/ft.py --name H302 --train-set RV                                          # + метки val дня подгонки
  затем:  python -I bench/eval.py --member E070=DATA_ROOT/runs/bench/ft/<name> --name <name>  (замена члена E070)
     или  python -I bench/eval.py --add-member NEW=DATA_ROOT/runs/bench/ft/<name> --name <name>  (восьмой член WA)

--starts 2 (по умолчанию) — 4 прогона (A, B × старты seed 0 и 1), как у члена E070; --starts 1 — 2 прогона (A с s0, B с s1), вдвое быстрее,
сравнивать тогда с контролем --starts 1.
--train-set: R — найденные ленты train (как E070); V — ленты val дня подгонки (22 для A, 24 для B; метки другого дня — честно);
RV — оба набора вперемешку (вес лент val --v-weight).
--feat: parquet (feed_id, item_id, колонки) для строк train-кэша s3, val и test; в батче b["x"] [B, M, k] (пропуск = 0).
--hook: файл с build(model, n_feat) -> nn.Module; его forward(b, L) возвращает добавку к логитам [B, M] и на старте должен давать 0.
  Крючок может вернуть None из build и/или задать feed_losses(model, b) -> [B] вместо лосса по умолчанию (метки из b["x"]).
  Без --hook, но с --feat — линейная добавка с нулевым стартом (bench/hooks/linear.py).
Выход DATA_ROOT/runs/bench/ft/<name>/: val_pred.parquet (честная склейка половин, среднее стартов), test_pred.parquet (среднее всех прогонов),
params.json (NDCG каждого прогона на дне оценки, время).
Чекпойнты: после обучения каждого прогона — model_<половина>_s<старт>.pt (веса дообученной сети, настройки сети из чекпойнта
старта, состояние крючка, настройки прогона и sha256 файла старта). Если чекпойнт прогона уже есть, прогон не обучается: сеть
собирается из чекпойнта и даёт предсказания тем же кодом (val дня оценки, test целиком), остальные прогоны обучаются как обычно.
Чекпойнт от других настроек или другого старта — ошибка (удалить файл, чтобы обучить заново).
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

spec = importlib.util.spec_from_file_location("e048", core.CODE / "pipeline" / "E048_nn.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
D = core.DROOT
R64 = D / "runs" / "064_random_train"
FAMILY = {"E070": {"init": "runs/048_profile/fullk1pair_s{k}/model.pt", "budget": 14000, "list": "runs/064_random_train/ft_{h}_R.parquet",
                   "cache": "data/cache/E064/s3"}}
# порядок прогонов как в run_all.sh ft(): (половина, старт)
SPECS = {1: [("A", 0), ("B", 1)], 2: [("A", 0), ("B", 1), ("A", 1), ("B", 0)]}


class Wrapped(nn.Module):
    def __init__(self, base, extra):
        super().__init__()
        self.base, self.extra, self.level = base, extra, base.level

    def forward(self, b):
        L = self.base(b)
        return L if self.extra is None else L + self.extra(b, L)


def load_hook(path):
    sp = importlib.util.spec_from_file_location("bench_hook", path)
    h = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(h)
    return h


def attach_feat(split, feat, cols, dev):
    """Колонки feat в порядке кандидатов кэша (лента повторена mlen раз, item_np) -> split.X на GPU, пропуск 0."""
    keys = pl.DataFrame({"feed_id": np.repeat(split.feed, split.mlen_np).astype(np.int32), "item_id": split.item_np.astype(np.int32)})
    j = keys.join(feat, on=core.K, how="left", maintain_order="left")
    X = np.nan_to_num(j.select(cols).to_numpy().astype(np.float32), nan=0.0)
    split.X = torch.from_numpy(X).to(dev)


def make_batch(split):
    base_batch = split.batch

    def batch(ids):
        b = base_batch(ids)
        if getattr(split, "X", None) is not None:
            Mx = split.mlen[ids]
            ar = torch.arange(int(Mx.max()), device=split.dev)
            cp = (split.coff[ids, None] + ar).clamp_max(len(split.cidx) - 1)
            b["x"] = split.X[cp] * b["in_m"][..., None]
        return b
    split.batch = batch


def feed_losses(model, b):
    """Лосс на ленту (как E064_nn.feed_losses)."""
    L = model(b)
    m = b["in_m"]
    pos, neg = m & (b["y"] > 0), m & (b["y"] == 0)
    neg_ls = torch.logsumexp(L.masked_fill(~neg, -float("inf")), dim=1, keepdim=True)
    lp = F.softplus(neg_ls - L.masked_fill(~pos, 0.0)) * pos
    return lp.sum(1) / pos.sum(1)


def build_model(ck, dev):
    m = M.Net(2, heads=ck["heads"], t_init=tuple(ck["t_init"]), pair=ck["pair"], pair_only=ck["pair_only"], shape=ck["shape"],
              conv_k=ck["conv_k"], conv_lesion=tuple(ck["conv_lesion"])).to(dev)
    m.load_state_dict(ck["state"])
    return m


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def ckpt_path(out, h, k):
    return out / f"model_{h}_s{k}.pt"


def run_cfg(a, fam, h, k, init_sha):
    """Всё, от чего зависят веса прогона (--budget только режет батч на куски, математика та же, поэтому не входит)."""
    return {"family": a.family, "half": h, "start": k, "seed": k + a.seed_offset, "init_sha256": init_sha, "list": fam["list"],
            "cache": fam["cache"], "train_set": a.train_set, "v_weight": a.v_weight, "epochs": a.epochs, "lr_mult": a.lr_mult,
            "hook": a.hook, "hook_lr": a.hook_lr, "feat": a.feat, "max_feeds": a.max_feeds}


def load_ft_ckpt(path, cfg, dev):
    """Чекпойнт прогона; настройки должны совпасть с текущими (без файла старта — сверка только по настройкам)."""
    ck = torch.load(path, map_location=dev, weights_only=True)
    old, new = dict(ck.get("ft_cfg") or {}), dict(cfg)
    if new["init_sha256"] is None:
        print(f"{path.name}: файла старта нет, сверка без sha256 старта", flush=True)
        old.pop("init_sha256", None)
        new.pop("init_sha256")
    if old != new:
        diff = {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}
        raise SystemExit(f"{path}: чекпойнт от других настроек или другого старта (было, сейчас) {diff}; "
                         f"удалите его, чтобы обучить прогон заново")
    return ck


def save_atomic(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    from lab import ndcg_per_feed

    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--family", default="E070", choices=list(FAMILY))
    p.add_argument("--starts", type=int, default=2, choices=[1, 2])
    p.add_argument("--seed-offset", type=int, default=0, help="0 = сиды исходного протокола; иначе seed = старт + offset")
    p.add_argument("--train-set", default="R", choices=["R", "V", "RV"])
    p.add_argument("--v-weight", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr-mult", type=float, default=0.1)
    p.add_argument("--hook", default="")
    p.add_argument("--hook-lr", type=float, default=1e-3)
    p.add_argument("--feat", default="")
    p.add_argument("--budget", type=int, default=0)
    p.add_argument("--max-feeds", type=int, default=0, help="отладка: обрезать набор лент обучения")
    p.add_argument("--no-test", action="store_true", help="отладка: без test")
    a = p.parse_args()
    fam = FAMILY[a.family]
    budget = a.budget or fam["budget"]
    torch.set_num_threads(5)
    dev = "cuda"
    out = core.BENCH / "ft" / a.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    have_ck = {(h, k): ckpt_path(out, h, k).exists() for h, k in SPECS[a.starts]}
    need_train = not all(have_ck.values())  # все чекпойнты есть -> только предсказания, кэш train не нужен
    print("чекпойнты прогонов:", {f"{h}_s{k}": v for (h, k), v in have_ck.items()},
          "-> обучение нужно" if need_train else "-> только предсказания", flush=True)
    va = M.Split("val", dev, True, cache=D / "data/cache/b1")
    te = None if a.no_test else M.Split("test", dev, True, cache=D / "data/cache/b1")
    tr = M.Split(str(D / fam["cache"]), dev, True, cache="/", emb_cpu=True) if "R" in a.train_set and need_train else None
    vday = pl.DataFrame({"feed_id": va.feed}).join(pl.read_parquet(R64 / "val_day.parquet"), on="feed_id", how="left", maintain_order="left")["day"].to_numpy()
    n_feat, fcols = 0, []
    if a.feat:
        feat = pl.read_parquet(a.feat)
        fcols = [c for c in feat.columns if c not in core.K]
        feat = feat.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), *[pl.col(c).cast(pl.Float32) for c in fcols])
        for s_ in (va, te, tr):
            if s_ is not None:
                attach_feat(s_, feat, fcols, dev)
        n_feat = len(fcols)
    for s_ in (va, te, tr):
        if s_ is not None:
            make_batch(s_)
    print("загружено", round(time.time() - t0), "с, GPU", round(torch.cuda.memory_allocated() / 2**30, 2), "ГБ", flush=True)
    hook = load_hook(a.hook) if a.hook else (load_hook(HERE / "hooks" / "linear.py") if a.feat else None)
    loss_fn = getattr(hook, "feed_losses", None) or feed_losses  # крючок может заменить лосс: feed_losses(model, b) -> [B]

    v_usable = (va.npos_all > 0) & (va.nneg_all > 0)
    preds_val, preds_test, runs = {}, [], []
    for h, k in SPECS[a.starts]:
        tr_seed = k + a.seed_offset
        torch.manual_seed(tr_seed)
        init_path = D / fam["init"].format(k=k)
        cfg = run_cfg(a, fam, h, k, file_sha256(init_path) if init_path.exists() else None)
        cpath, from_ck = ckpt_path(out, h, k), have_ck[(h, k)]
        # с чекпойнтом прогона сеть собирается из него (те же настройки сети, дообученные веса), иначе — из старта, как раньше
        ck = load_ft_ckpt(cpath, cfg, dev) if from_ck else torch.load(init_path, map_location=dev, weights_only=True)
        base = build_model(ck, dev)
        extra = hook.build(base, n_feat) if hook else None
        extra = extra.to(dev) if extra is not None else None  # крючок может вернуть None (только лосс)
        if from_ck and extra is not None:
            extra.load_state_dict(ck["extra_state"])
        model = Wrapped(base, extra)
        day_train, day_eval = (22, 24) if h == "A" else (24, 22)
        if from_ck:  # готовый чекпойнт: без обучения, сразу предсказания тем же кодом, что после обучения
            print(f"{h} s{k}: дообученная сеть из {cpath.name}, обучение пропущено", flush=True)
            opt, steps, n_train = None, ck["ft_run"]["steps"], ck["ft_run"]["train_feeds"]
            te_ = time.time()
        else:
            # набор обучения: (split, индексы лент, веса)
            sets = []
            if "R" in a.train_set:
                lst = pl.read_parquet(D / fam["list"].format(h=h))
                pos = pl.DataFrame({"feed_id": tr.feed, "i": np.arange(len(tr.feed))}).join(lst, on="feed_id")
                assert pos.height == lst.height
                w = np.ones(len(tr.feed), np.float32)
                ids = pos["i"].to_numpy()
                w[ids] = pos["w"].to_numpy().astype(np.float32)
                usable = (tr.npos_all > 0) & (tr.nneg_all > 0)
                ids = np.sort(ids[usable[ids]])
                assert not (tr.h250[ids] == 1).any()
                sets.append((tr, ids, torch.from_numpy(w).to(dev)))
            if "V" in a.train_set:
                ids = np.flatnonzero(v_usable & (vday == day_train))
                sets.append((va, ids, torch.full((len(va.feed),), a.v_weight, device=dev)))
            if a.max_feeds:
                sets = [(s_, np.sort(np.random.default_rng(0).permutation(i)[:a.max_feeds]), w) for s_, i, w in sets]
            # оптимизатор как E064_nn: скаляры, W, остальная сеть; новый компонент — свой шаг
            scal = [base.log_T, base.raw_d, base.log_a, base.u_w]
            rest = [q for n, q in base.named_parameters() if n != "W" and not any(q is x for x in scal)]
            groups = [{"params": scal, "lr": 1e-2 * a.lr_mult}, {"params": [base.W], "lr": 3e-4 * a.lr_mult}, {"params": rest, "lr": 1e-3 * a.lr_mult}]
            if extra is not None and len(list(extra.parameters())):
                groups.append({"params": list(extra.parameters()), "lr": getattr(extra, "lr", a.hook_lr)})
            opt = torch.optim.Adam(groups)
            bs = 512
            plan = []
            for ep in range(a.epochs):
                bl = []
                for si, (s_, ids, _) in enumerate(sets):
                    bl += [(si, x) for x in M.batches(ids, s_.mlen_np, bs, tr_seed + ep)]
                if len(sets) > 1:
                    order = np.random.default_rng(1000 + tr_seed + ep).permutation(len(bl))
                    bl = [bl[i] for i in order]
                plan.append(bl)
            steps = sum(len(x) for x in plan)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * min(t, steps) / max(steps, 1))))
            te_ = time.time()
            for ep, bl in enumerate(plan):
                run = 0.0
                for si, ids in bl:
                    s_, _, w_t = sets[si]
                    opt.zero_grad(set_to_none=True)
                    nsub = int(np.ceil(len(ids) * s_.mlen_np[ids].max() / budget))
                    loss = 0.0
                    for part in np.array_split(ids, nsub):
                        pt = torch.from_numpy(part).to(dev)
                        li = (loss_fn(model, s_.batch(pt)) * w_t[pt]).sum() / len(ids)
                        li.backward()
                        loss += li.item()
                    nn.utils.clip_grad_norm_(rest, 5.0)
                    opt.step()
                    sched.step()
                    run += loss
                if not np.isfinite(run):
                    raise RuntimeError("лосс не конечен")
                print(f"{h} s{k} эпоха {ep} loss {run / max(len(bl), 1):.5f} {time.time() - te_:.0f} с", flush=True)
            n_train = int(sum(len(i) for _, i, _ in sets))
            # чекпойнт прогона: настройки сети из чекпойнта старта + дообученные веса (+ крючок), настройки прогона
            save_atomic({**{kk: v for kk, v in ck.items() if kk != "state"}, "state": base.state_dict(),
                         "extra_state": None if extra is None else extra.state_dict(), "ft_cfg": cfg,
                         "ft_run": {"steps": steps, "train_feeds": n_train, "sec_train": round(time.time() - te_)}}, cpath)
            print(f"{h} s{k}: чекпойнт {cpath}", flush=True)
        # предсказания: val только дня оценки, test целиком
        ev_ids = np.flatnonzero(vday == day_eval)
        sv = M.predict(model, va, torch.from_numpy(ev_ids).to(dev))
        f, yv, it = M.flat_arrays(va, ev_ids)
        nd = float(ndcg_per_feed(f, sv.astype(np.float64), yv).mean())
        preds_val.setdefault(h, []).append(pl.DataFrame({"feed_id": va.feed[f].astype(np.int32), "item_id": it.astype(np.int32), "score": sv.astype(np.float64)}))
        if te is not None:
            tids = np.arange(len(te.feed))
            stt = M.predict(model, te, torch.from_numpy(tids).to(dev))
            ft_, _, itt = M.flat_arrays(te, tids)
            preds_test.append(pl.DataFrame({"feed_id": te.feed[ft_].astype(np.int32), "item_id": itt.astype(np.int32), "score": stt.astype(np.float32)}))
        runs.append({"half": h, "start": k, "seed": tr_seed, "day_eval": day_eval, "ndcg_eval_day": nd, "steps": steps,
                     "train_feeds": n_train, "sec": round(time.time() - te_)} | ({"from_checkpoint": True} if from_ck else {}))
        print(runs[-1], flush=True)
        del model, base, extra, opt
        torch.cuda.empty_cache()
    # склейка: половина -> среднее стартов (как blend.wa.honest), test — среднее всех прогонов (как E041_mean)
    parts = []
    for h, lst in preds_val.items():
        x = pl.concat(lst).group_by(core.K).agg(pl.col("score").mean()).sort(core.K)
        parts.append(x)
    pl.concat(parts).sort(core.K).write_parquet(out / "val_pred.parquet")
    if preds_test:
        pl.concat(preds_test).group_by(core.K).agg(pl.col("score").cast(pl.Float64).mean().cast(pl.Float32)).sort(core.K) \
            .write_parquet(out / "test_pred.parquet")
    params = {k: v for k, v in vars(a).items()} | {"runs": runs, "sec": round(time.time() - t0),
                                                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "feat_cols": fcols}
    (out / "params.json").write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(out), "sec": params["sec"], "gpu_peak_gb": params["gpu_peak_gb"],
                      "ndcg_eval_day": [round(r["ndcg_eval_day"], 5) for r in runs]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
