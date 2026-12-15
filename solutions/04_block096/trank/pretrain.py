#! /usr/bin/env python3
"""Предобучение trank на событиях истории (без меток показов): псевдо-ленты «следующее событие пользователя».

Из истории ленты берётся событие № k (k случаен среди K_MAX самых свежих событий с эмбеддингом) — это позитив; контекст —
события старше него (k + 1, k + 2, ...; номера давности сдвигаются, будто позитива и более свежих событий ещё не было).
Негативы — позитивы других лент батча: половина — соседи по батчу, упорядоченному по категории позитива (та же категория,
другой пользователь — трудные), половина — случайные. Модель та же, что в train.py (TRank), плотные признаки X — нули,
user_embedding — нули (он посчитан по всей истории и выдаёт позитив). Лосс — softmax по псевдо-ленте.

Событий истории на два порядка больше, чем кликов в лентах; цель — выучить на них проекции эмбеддингов, блок истории,
выборку и внимание кандидата к истории, а затем начать обычное обучение с этих весов: `train.py --set INIT_W=<model.pt>`.

    python trank/pretrain.py --name PT_M --set STEPS=30000 [--set TVAL_DAYS=(17,18,19)]

Источник историй — ленты train (DATASET) тех же дней, что в обучении (с TVAL_DAYS — только дни раньше), без отложенных.
Результат: runs/trank/<имя>/model.pt (state, config), журнал — точность top-1 и NDCG на псевдо-лентах историй val.
"""
import json
import sys
import time
from pathlib import Path

import train as T

# ---- настройки предобучения (остальное — настройки train.py: WIDTH, HEADS, LAYERS, DENSE, DATASET, LR, WD, ...) ----
STEPS = 30000
NEG = 63                    # негативов в псевдо-ленте
HARD = 0.5                  # доля негативов той же категории (соседи в батче, упорядоченном по категории позитива)
K_MAX = 32                  # позитив — одно из стольких самых свежих событий
MIN_CTX = 4                 # событий контекста не меньше
NEG_SRC = "batch"           # "batch" — негативы из позитивов других лент; "feed" — некликнутые кандидаты СВОЕЙ ленты (их отобрал прод для
                            # этого пользователя — трудные; позитив тогда стоит брать из кликов в ленте: SRC_ONLY=1, TYPE_ONLY=1, малый K_MAX)
TYPE_ONLY = -1              # >= 0: позитивом берутся только события этого типа (hev), если такие есть
NEW_COS = 0.98              # позитивом не берётся событие, чей предмет уже есть в контексте (косинус с более старым событием выше порога):
                            # повтор предмета угадывается тривиально; 0 — брать любые
SRC_ONLY = -1               # >= 0: позитивом берутся только события с этим источником (hsrc), если такие есть
TYPE_SKIP = ()              # типы событий (hev), которые позитивом не берутся
PT_WARMUP = 1000
PT_COOL = 0.2
PT_EVAL = 5000              # шагов между оценками на историях val
SPLITS = ("train",)         # истории каких сплитов: "train", "val", "test"; у val и test метки не читаются — с NEG_SRC="feed" негативами
                            # идут все кандидаты ленты (кликнутых среди них ~1.6%)
SCALER_FROM = ""            # model.pt обычного прогона с теми же DENSE: его среднее и std признаков. Задан — у псевдо-лент считаются на лету
                            # признаки близости к урезанной истории (sim, heur, h2_*; train.pseudo_x), иначе X нулевой
SPLIT_W = ()                # веса сплитов при выборе батча; пусто — пропорционально числу лент
PT_TASK = "next"            # "next" — следующее событие истории (pseudo.make); "comp" — состав ленты (pseudo.comp: свой кандидат против
                            # кандидатов других лент батча, метки не читаются); "both" — сумма лоссов next + COMP_W·comp (два прохода)
COMP_W = 1.0                # вес лосса «состав ленты» при PT_TASK="both"
COMP_U = True               # в «составе ленты» user_embedding настоящий (позитив он не выдаёт); False — нули, как в next
PT_DAY = False              # батч из лент train одного дня (негативы «состава» — кандидаты того же дня: свежесть не подсказка)

_PT = ("PT_TASK", "COMP_W", "COMP_U", "PT_DAY", "SCALER_FROM", "SPLIT_W", "NEG_SRC", "TYPE_ONLY", "NEW_COS", "STEPS", "NEG", "HARD", "K_MAX", "MIN_CTX", "SRC_ONLY", "TYPE_SKIP", "PT_WARMUP", "PT_COOL", "PT_EVAL", "SPLITS")


def _cli():
    a = sys.argv[1:]
    i = 0
    while i < len(a):
        if a[i] == "--name":
            T.NAME = a[i + 1]
        elif a[i] == "--set":
            k, v = a[i + 1].split("=", 1)
            try:
                v = T.ast.literal_eval(v)
            except (ValueError, SyntaxError):
                pass
            if k in _PT:
                globals()[k] = v
            else:
                assert hasattr(T, k) and k.isupper(), f"нет настройки {k}"
                setattr(T, k, v)
        else:
            raise SystemExit(f"неизвестный аргумент {a[i]}")
        i += 2


import numpy as np  # noqa: E402
import torch  # noqa: E402

import pseudo as PS  # noqa: E402

D, log = T.D, T.log


def pseudo(b, gen, x_dim):
    return PS.make(b, gen, x_dim, neg=NEG, hard=HARD, k_max=K_MAX, min_ctx=MIN_CTX, new_cos=NEW_COS, src_only=SRC_ONLY,
                   type_only=TYPE_ONLY, type_skip=TYPE_SKIP, neg_src=NEG_SRC)


def comp(b, gen, x_dim):
    return PS.comp(b, gen, x_dim, neg=NEG, hard=HARD, keep_u=COMP_U)


@torch.no_grad()
def evaluate(model, c, ids, gen, x_dim, make=None):
    model.eval()
    hit, nd, tot = 0.0, 0.0, 0
    for s in range(0, len(ids), 512):
        b = (make or pseudo)(D.gather(c, ids[s:s + 512], T.DEVICE), gen, x_dim)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.AMP):
            sc, _ = model(b, b["X"])
        sc = sc.float().masked_fill(~b["in_m"], -1e9)
        r = (sc > sc[:, :1]).sum(1)
        hit, nd, tot = hit + (r == 0).sum().item(), nd + (1 / torch.log2(r.float() + 2)).sum().item(), tot + len(r)
    model.train()
    return hit / tot, nd / tot


@torch.no_grad()
def real_ndcg(model, c, x_dim, n=4000):
    """NDCG настоящих лент (метки кликов) при X = 0 и u = 0 — насколько псевдо-задача совпадает с ранжированием ленты."""
    model.eval()
    ids = np.flatnonzero((c.npos > 0) & (c.nneg > 0))[:n]
    out, order = [], np.argsort(c.mlen[ids], kind="stable")
    for s in range(0, len(ids), 128):
        bid = ids[order[s:s + 128]]
        b = D.gather(c, bid, T.DEVICE)
        b["u"] = torch.zeros_like(b["u"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.AMP):
            sc, _ = model(b, torch.zeros(*b["in_m"].shape, x_dim, device=T.DEVICE))
        sc = sc.float().masked_fill(~b["in_m"], -1e9)
        rk = (sc[:, None, :] > sc[:, :, None]).sum(-1).float()                                     # место кандидата, 0 — верх
        dcg = (b["y"] / torch.log2(rk + 2)).sum(1)
        k = torch.arange(b["y"].shape[1], device=T.DEVICE).float()
        idcg = ((k[None] < b["y"].sum(1, keepdim=True)) / torch.log2(k[None] + 2)).sum(1)
        out.append((dcg / idcg).cpu())
    model.train()
    return float(torch.cat(out).mean())


def main():
    t0 = time.time()
    torch.manual_seed(T.SEED)
    name = T.NAME or f"PT_{T.DATASET}_{time.strftime('%m%d_%H%M%S')}"
    out = T.RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(T).items() if k.isupper() and k not in ("HERE", "RUNS", "KEEP", "H2")
           and isinstance(v, (int, float, str, bool, list, tuple, type(None)))} | {k: globals()[k] for k in _PT}
    log(f"предобучение {name} -> {out}")
    log("настройки:", json.dumps(cfg, ensure_ascii=False, default=str))
    D.PACK_TAG, D.USE_PACK, D.USE_H2, D.USE_H3 = "", False, False, []          # плотные признаки не читаются
    xd = sum(D.DENSE_DIMS[g] for g in T.DENSE) * (2 if T.X_REL else 1)
    srcs = []
    assert PT_TASK in ("next", "comp", "both"), PT_TASK
    for sp in SPLITS:
        c = D.load_split(sp, T.DATASET)
        ids = np.flatnonzero(c.hlen > MIN_CTX)
        days = None
        if sp == "train":
            dom, _ = D.train_meta(c)
            ok = ~np.isin(c.h250, T.HOLDOUT_H250)
            if len(T.TVAL_DAYS):
                ok &= dom < min(T.TVAL_DAYS)
            ids = ids[ok[ids]]
            if PT_DAY:
                days = [ids[dom[ids] == d] for d in np.unique(dom[ids])]
                days = [x for x in days if len(x) >= T.MAX_FEEDS]
        srcs.append((c, ids, days))
        log(f"истории {sp}: лент {len(ids):,}" + (f", дней {len(days)}" if days else ""))
    va = D.load_split("val")
    va_ids = np.flatnonzero(va.hlen > MIN_CTX)[:8192]

    model = T.TRank(xd, d=T.WIDTH, heads=T.HEADS, layers=T.LAYERS, dropout=T.DROPOUT, retrieval=T.RETRIEVAL, cand_attn=T.CAND_ATTN,
                    cos_bias=T.COS_BIAS, gates=T.GATES, aux_head=T.AUX_HEAD, domain=T.DOMAIN, topk=T.TOPK, dom_lin=T.DOM_LIN,
                    cc_bias=T.CC_BIAS, hist_layers=T.HIST_LAYERS, num_emb=T.NUM_EMB, x_layers=T.X_LAYERS, retr_sig=T.RETR_SIG).to(T.DEVICE)
    mu, rest = T.split_params(model)
    decay, plain = [p for p in rest if p.ndim >= 2], [p for p in rest if p.ndim < 2]
    opts = [torch.optim.Muon(mu, lr=T.LR, weight_decay=T.WD, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"),
            torch.optim.AdamW([{"params": decay, "weight_decay": T.WD}, {"params": plain, "weight_decay": 0.0}], lr=T.LR, betas=(0.9, 0.98))]
    log(f"TRank: параметров {sum(p.numel() for p in model.parameters()):,}; шагов {STEPS:,}")

    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor
    q, stop = queue.Queue(maxsize=4), threading.Event()

    def task(c, bid):
        b = D.gather(c, bid, T.DEVICE)
        if c.name != "train":       # метки val не используются (у test их нет): негативы — все кандидаты ленты, как будет на test
            b["y"] = torch.zeros_like(b["y"])
        return b

    def feeder():
        rng = np.random.default_rng(T.SEED + 5)
        w = np.array(SPLIT_W or [len(i) for _, i, _ in srcs], np.float64)
        w /= w.sum()
        try:
            with ThreadPoolExecutor(T.PREP_THREADS) as ex:
                futs = []
                for _ in range(STEPS):
                    c, ids, days = srcs[rng.choice(len(srcs), p=w)]
                    if days:
                        dl = np.array([len(x) for x in days], np.float64)
                        ids = days[rng.choice(len(days), p=dl / dl.sum())]
                    bid = np.sort(rng.choice(ids, min(T.MAX_FEEDS, len(ids)), replace=False))
                    futs.append(ex.submit(task, c, bid))
                    if len(futs) >= T.PREFETCH:
                        q.put(futs.pop(0).result())
                    if stop.is_set():
                        return
                for f in futs:
                    q.put(f.result())
            q.put(None)
        except BaseException as e:  # noqa: BLE001
            q.put(e)

    threading.Thread(target=feeder, daemon=True).start()
    gen = torch.Generator(device=T.DEVICE)
    gen.manual_seed(T.SEED)
    scaler = None
    if SCALER_FROM:
        sc = torch.load(SCALER_FROM, map_location=T.DEVICE, weights_only=True)
        scaler = (sc["mean"].float().to(T.DEVICE), sc["std"].float().to(T.DEVICE))
        assert scaler[0].shape[0] == xd, "SCALER_FROM от другого набора DENSE"
    step, run, hist, tl = 0, 0.0, [], time.time()
    model.train()
    while True:
        b = q.get()
        if b is None:
            break
        if isinstance(b, BaseException):
            raise b
        lr = T.lr_at(step, STEPS, T.LR, PT_WARMUP, PT_COOL, T.LR_FLOOR)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = lr
        loss = torch.zeros((), device=T.DEVICE)
        if PT_TASK in ("next", "both"):
            p = pseudo(b, gen, xd)
            if scaler is not None and p["y"].shape[0] > 0:
                with torch.no_grad():
                    p["X"] = T.pseudo_x(p, scaler)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.AMP):
                s, _ = model(p, p["X"])
            loss = loss + T.feed_ce(s, p["y"], p["in_m"]).mean()
        if PT_TASK in ("comp", "both"):
            pc = comp(b, gen, xd)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.AMP):
                sc_, _ = model(pc, pc["X"])
            loss = loss + (COMP_W if PT_TASK == "both" else 1.0) * T.feed_ce(sc_, pc["y"], pc["in_m"]).mean()
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), T.CLIP)
        for o in opts:
            o.step()
        run += loss.item()
        step += 1
        if step % T.LOG_EVERY == 0:
            log(f"шаг {step:>6}/{STEPS}  лосс {run / T.LOG_EVERY:.4f}  шаг обучения {lr:.2e}  {T.LOG_EVERY / (time.time() - tl):5.2f} шаг/с  "
                f"GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
            hist.append({"step": step, "loss": run / T.LOG_EVERY})
            run, tl = 0.0, time.time()
        if step % PT_EVAL == 0 or step == STEPS:
            eg = torch.Generator(device=T.DEVICE)
            eg.manual_seed(123)
            acc, nd = evaluate(model, va, va_ids, eg, xd)
            log(f"шаг {step}: псевдо-ленты историй val — top-1 {acc:.4f}, NDCG {nd:.4f}")
            if PT_TASK != "next":
                eg.manual_seed(123)
                ca, cn = evaluate(model, va, va_ids, eg, xd, comp)
                log(f"шаг {step}: «состав ленты» val — top-1 {ca:.4f}, NDCG {cn:.4f}")
                hist.append({"step": step, "comp_top1": ca, "comp_ndcg": cn})
            rn = real_ndcg(model, va, xd)
            log(f"шаг {step}: настоящие ленты val при X = 0, u = 0 — NDCG {rn:.4f}")
            hist.append({"step": step, "val_top1": acc, "val_ndcg": nd, "real_ndcg": rn})
            tl = time.time()
    stop.set()
    torch.save({"state": model.state_dict(), "config": cfg}, out / "model.pt")
    (out / "result.json").write_text(json.dumps({"run": name, "sec": round(time.time() - t0), "config": cfg, "history": hist},
                                                ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log(f"готово за {time.time() - t0:.0f} с: {out / 'model.pt'}")


if __name__ == "__main__":
    _cli()
    main()
