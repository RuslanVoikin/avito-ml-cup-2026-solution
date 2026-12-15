#! /usr/bin/env python3
"""Учитель для дистилляции: средний логит нескольких готовых прогонов trank на каждой строке кэша train.

Логиты каждого прогона центрируются внутри ленты и усредняются по прогонам; результат — float16 по строкам кэша
(`runs/trank/teachers/<имя>.npy`, для A — 247 млн строк, 0.5 ГБ) и `<имя>.json` со списком прогонов.
Ученик: `train.py --set TEACHER=<файл>`. Скоры учителя на лентах, на которых он сам учился, — внутривыборочные.
Если прогоны обучены с `FOLD=(k, K)` (у всех одно K, на каждую часть есть прогон), строку ленты части k размечают только
прогоны, не видевшие эту часть: `<имя>.npy` — учитель «вне выборки», рядом пишется `<имя>_in.npy` — те же прогоны, но
каждый на своих обучающих лентах (контроль той же силы, внутривыборочный).

    python trank/teacher.py <имя> <прогон> [<прогон> ...] [EVAL_CAND=16384]     (каталоги в runs/trank с model.pt; один DATASET, DENSE и PACK_TAG)
    python trank/teacher.py mix <имя> <учитель> [<учитель> ...]                 (среднее готовых учителей с весами по числу прогонов:
                                                                                 так собирается учитель из прогонов с разным PACK_TAG)"""
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import train as T
from train import D, RUNS, TRank, log

CHUNK = 20_000      # лент в куске: внутри куска ленты сортируются по длине, куски идут подряд — чтение с диска почти линейное


def member(run, x_dim):
    ck = torch.load(RUNS / run / "model.pt", map_location=T.DEVICE, weights_only=True)
    c = ck["config"]
    assert not c["DOMAIN"], "вектор типа ленты здесь не поддержан"
    m = TRank(x_dim, d=c["WIDTH"], heads=c["HEADS"], layers=c["LAYERS"], dropout=c["DROPOUT"], retrieval=c["RETRIEVAL"],
              cand_attn=c["CAND_ATTN"], cos_bias=c["COS_BIAS"], gates=c["GATES"], aux_head=c["AUX_HEAD"], domain=False,
              topk=c["TOPK"], gn=c.get("GN", 0) > 0, gn_adj=c.get("GN_ADJ", 0), gn_lean=c.get("GN_LEAN", False)).to(T.DEVICE).eval()
    m.load_state_dict(ck["state"])
    return m, ck["mean"].to(T.DEVICE), ck["std"].to(T.DEVICE), c


def batches(c):
    for s in range(0, len(c), CHUNK):
        ids = np.arange(s, min(s + CHUNK, len(c)))
        order = ids[np.argsort(c.mlen[ids], kind="stable")]
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and (j - i + 1) * c.mlen[order[j]] <= T.EVAL_CAND and j - i < 2048:
                j += 1
            yield np.sort(order[i:j])
            i = j


@torch.no_grad()
def main():
    name, runs = sys.argv[1], [a for a in sys.argv[2:] if "=" not in a]
    for a in sys.argv[2:]:
        if "=" in a:    # настройка train.py, напр. EVAL_CAND=16384
            k, v = a.split("=", 1)
            assert hasattr(T, k), k
            setattr(T, k, type(getattr(T, k))(v))
    cfgs = [torch.load(RUNS / r / "model.pt", map_location="cpu", weights_only=True)["config"] for r in runs]
    assert len({(c["DATASET"], tuple(c["DENSE"]), c["X_CLAMP"], c.get("PACK_TAG", "")) for c in cfgs}) == 1, "прогоны с разными данными или признаками"
    T.DATASET, T.DENSE, T.X_CLAMP = cfgs[0]["DATASET"], list(cfgs[0]["DENSE"]), cfgs[0]["X_CLAMP"]
    D.PACK_TAG = cfgs[0].get("PACK_TAG", "")
    D.USE_PACK = "pack" in T.DENSE
    D.USE_H2 = any(g in D.H2_GROUPS for g in T.DENSE)
    D.USE_H3 = [g for g in T.DENSE if g in D.H3_GROUPS]
    tr = D.load_split("train", T.DATASET)
    ms = [member(r, T.x_dim()) for r in runs]
    folds = [tuple(c.get("FOLD", ())) for c in cfgs]
    fold = None
    if any(folds):
        K = folds[0][1]
        assert all(f and f[1] == K for f in folds) and {f[0] for f in folds} == set(range(K)), f"части прогонов: {folds}"
        fold = torch.as_tensor(D.train_fold(tr, K))
        kk = torch.tensor([f[0] for f in folds])
    prep = T.Prep()     # без нормировки: у каждого прогона она своя
    gn = {(c.get("GN", 0), c.get("GN_ADJ", 0), c.get("GN_POOL", 0)) for c in cfgs}
    assert len(gn) == 1, f"у прогонов разный графовый блок: {gn}"
    gn, gn_adj, gn_pool = gn.pop()
    assert not gn_pool, "GN_POOL здесь не поддержан"
    if gn:              # № 378: без держателей в батче модель молча пропускает графовый блок — подключаем их, как train.py
        prep.gn = T.Neigh(gn, gn_adj)
        log(f"графовый блок: до {gn} держателей кандидата; доля строк train с держателем {prep.gn.add(tr):.3f}")
    out = np.zeros(int(tr.mlen.sum()), np.float32)
    out_in = np.zeros(len(out), np.float32) if fold is not None else None
    plan = list(batches(tr))
    log(f"учитель {name}: прогонов {len(runs)}, лент {len(tr):,}, строк {len(out):,}, батчей {len(plan):,}")
    t0, futs, done = time.time(), deque(), 0

    def score(ids, b):
        im, X, acc, acc_in = b["in_m"], b["X"], 0.0, 0.0
        n = im.sum(-1, keepdim=True).clamp_min(1)
        if fold is not None:    # (прогон, лента): 1 — лента вне обучения этого прогона
            w = (fold[ids][None, :] == kk[:, None]).float().to(T.DEVICE)
        for j, (m, mean, std, c) in enumerate(ms):
            Xm = ((X - mean) / std).clamp(-T.X_CLAMP, T.X_CLAMP) * im[..., None]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=T.AMP):
                s, _ = m(b, Xm, None)
            s = s.float().masked_fill(~im, 0.0)
            s = s - s.sum(-1, keepdim=True) / n
            if fold is None:
                acc = acc + s / len(ms)
            else:
                acc = acc + s * (w[j] / w.sum(0))[:, None]
                acc_in = acc_in + s * ((1 - w[j]) / (1 - w).sum(0))[:, None]
        out[tr.rows(ids)] = acc[im].cpu().numpy()
        if fold is not None:
            out_in[tr.rows(ids)] = acc_in[im].cpu().numpy()

    with ThreadPoolExecutor(max_workers=T.PREP_THREADS) as ex:
        for ids in plan:
            T.advise(tr, ids)
            futs.append((ids, ex.submit(prep, tr, ids)))
            if len(futs) >= T.PREFETCH:
                i, f = futs.popleft()
                score(i, f.result())
                done += 1
                if done % 500 == 0:
                    log(f"батч {done:>6}/{len(plan)}  {done / (time.time() - t0):5.1f} батч/с")
        while futs:
            i, f = futs.popleft()
            score(i, f.result())

    (RUNS / "teachers").mkdir(exist_ok=True)
    np.save(RUNS / "teachers" / f"{name}.npy", out.astype(np.float16))
    hold = np.flatnonzero(np.isin(tr.h250, cfgs[0]["HOLDOUT_H250"]) & (tr.npos > 0) & (tr.nneg > 0))
    rest = np.flatnonzero(~np.isin(tr.h250, cfgs[0]["HOLDOUT_H250"]) & (tr.npos > 0) & (tr.nneg > 0))
    rest = np.sort(np.random.default_rng(0).choice(rest, min(100_000, len(rest)), replace=False))
    nd = {k: float(T.ndcg_of(tr, ids, out[tr.rows(ids)])[3].mean()) for k, ids in (("holdout", hold), ("train_sample", rest))}
    meta = {"runs": runs, "rows": len(out), "ndcg": nd, "std_in_feed": float(np.sqrt((out.astype(np.float64) ** 2).mean())),
            "sec": round(time.time() - t0)}
    if fold is not None:
        meta["folds"] = folds
        np.save(RUNS / "teachers" / f"{name}_in.npy", out_in.astype(np.float16))
        nd_in = {k: float(T.ndcg_of(tr, ids, out_in[tr.rows(ids)])[3].mean()) for k, ids in (("holdout", hold), ("train_sample", rest))}
        (RUNS / "teachers" / f"{name}_in.json").write_text(json.dumps(
            meta | {"ndcg": nd_in, "in_fold": True, "std_in_feed": float(np.sqrt((out_in.astype(np.float64) ** 2).mean()))},
            ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"по частям {folds}: train вне выборки {nd['train_sample']:.5f}, те же прогоны на своих лентах {nd_in['train_sample']:.5f} "
            f"(holdout {nd['holdout']:.5f} / {nd_in['holdout']:.5f})")
    (RUNS / "teachers" / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"готово за {meta['sec']} с: NDCG учителя holdout {nd['holdout']:.5f}, train (100 тыс. лент, внутривыборочно) {nd['train_sample']:.5f}; "
        f"файл {RUNS / 'teachers' / (name + '.npy')}")


def mix():
    name, parts = sys.argv[2], sys.argv[3:]
    metas = [json.loads((RUNS / "teachers" / f"{p}.json").read_text()) for p in parts]
    w = np.array([len(m["runs"]) for m in metas], np.float64)
    out = sum(np.load(RUNS / "teachers" / f"{p}.npy").astype(np.float32) * (k / w.sum()) for p, k in zip(parts, w))
    np.save(RUNS / "teachers" / f"{name}.npy", out.astype(np.float16))
    meta = {"runs": sum((m["runs"] for m in metas), []), "rows": len(out), "mix": parts,
            "std_in_feed": float(np.sqrt((out.astype(np.float64) ** 2).mean()))}
    (RUNS / "teachers" / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"учитель {name}: среднее {parts} с весами {(w / w.sum()).round(3).tolist()}, прогонов {len(meta['runs'])}")


if __name__ == "__main__":
    mix() if sys.argv[1] == "mix" else main()
