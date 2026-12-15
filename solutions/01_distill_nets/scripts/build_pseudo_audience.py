"""Pseudo-audience tables for COLD items (2026-11-14; ColdLLM-style simulated users, see runs/EXPERIMENTS.md
"Cold-start research"): per split, every candidate / history item WITHOUT a real audience (no row in the multi table) gets
    pseudo = (n * exposure_audience_mean + lam * twin_audience) / (n + lam)     (n = exposures over all splits, >= 3)
    pseudo = twin_audience                                                      (n < 3, twin content cosine >= --twin-min)
where exposure_audience_mean = mean unit user embedding of the feeds that showed the item (candidate lists of all splits)
and twin_audience = the real audience (multi table columns 64:192) of the nearest WARM item of the same category in the
same split by content cosine (exact search, per category, torch matmul on --device). Rows are unit vectors (float16) like
the audience part of the multi table, so `--i2v-fill 0:1:64` can put them into that slot. Output per split:
<out>/<split>_i2v.npz with table / cand_idx / hist_idx (last row = no vector), the --i2v-dir layout.
Label-free check on warm val items: residual (item-specific) alignment with the real audience 0.318 vs 0.271 for the plain
exposure audience (runs/proposals/pseudo_audience_shrink.py).

    python -I scripts/build_pseudo_audience.py --multi runs/multi_clean_tables --out runs/pseudoaud_tables \
        --split data/compact/train_000_063 ... --split data/compact/val --split data/compact/test [--lam 10] [--device cuda]
"""
import time
from pathlib import Path

import click
import numpy as np
import scipy.sparse as sp
import torch


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def split_items(path: str):
    ci = np.load(f"{path}/cand_item.npy").astype(np.int64); hi = np.load(f"{path}/hist_item.npy").astype(np.int64)
    ce = np.load(f"{path}/cand_emb.npy"); he = np.load(f"{path}/hist_emb.npy")
    cc = np.load(f"{path}/cand_cat.npy"); hc = np.load(f"{path}/hist_cat.npy")
    allit = np.concatenate([ci, hi]); alle = np.concatenate([ce, he]); allc = np.concatenate([cc, hc])
    u, first = np.unique(allit, return_index=True)
    return ci, hi, u, alle[first], allc[first]


def topk_search(q_vec, q_cat, w_vec, w_cat, k, dev, fdt):
    """Exact per-category top-k cosine search: q_vec(idx) / w_vec(idx) return unit float32 rows; returns indices into the
    w arrays (-1 = none) and the similarities."""
    nb = np.full((len(q_cat), k), -1, np.int64); ns = np.full((len(q_cat), k), -2.0, np.float32)
    for c in np.unique(q_cat):
        q = np.flatnonzero(q_cat == c); w = np.flatnonzero(w_cat == c)
        if len(w) == 0:
            continue
        kk = min(k, len(w)); W = torch.from_numpy(w_vec(w)).to(dev, fdt)
        for s0 in range(0, len(q), 2048):
            qq = q[s0:s0 + 2048]; Q = torch.from_numpy(q_vec(qq)).to(dev, fdt)
            best_v = torch.full((len(qq), kk), -2.0, device=dev); best_i = torch.zeros((len(qq), kk), dtype=torch.long, device=dev)
            for t in range(0, len(w), 262144):
                sim = (Q @ W[t:t + 262144].T).float()
                v, j = sim.topk(min(kk, sim.shape[1]), dim=1)
                cat_v = torch.cat([best_v, v], 1); cat_i = torch.cat([best_i, j + t], 1)
                top_v, pos = cat_v.topk(kk, dim=1)
                best_v, best_i = top_v, torch.gather(cat_i, 1, pos)
            ns[qq, :kk] = best_v.cpu().numpy(); nb[qq, :kk] = w[best_i.cpu().numpy()]
    return nb, ns


@click.command()
@click.option("--multi", required=True, help="dir of the multi tables (audience = columns 64:192)")
@click.option("--out", required=True, type=click.Path(path_type=Path))
@click.option("--split", "splits", multiple=True, required=True)
@click.option("--lam", default=10.0, show_default=True)
@click.option("--min-count", default=3, show_default=True)
@click.option("--twin-min", default=0.9, show_default=True, help="content cosine needed for a twin-only pseudo-audience")
@click.option("--device", default="cuda" if torch.cuda.is_available() else "cpu", show_default=True)
@click.option("--only", multiple=True, help="write tables only for these split names (all --split are still used for the exposure sums)")
@click.option("--knn", default=1, show_default=True, help="prior = similarity-weighted mean of the K nearest warm items' audiences (exp(20 cos) weights); 10 is best on the label-free check")
@click.option("--numerator/--normalized", default=False, show_default=True,
              help="--numerator: store the UNNORMALIZED P = S + lam * prior (S = exposure sum) for every cold item with a prior or an exposure; GpuSplit i2v_loo subtracts the row's user and renormalizes")
@click.option("--global-pool/--split-pool", default=False, show_default=True,
              help="--global-pool: neighbours come from ONE pool = every item with a non-zero audience in any --split's multi table "
                   "(first split that holds it), the same for every split; the split pool makes train neighbours much closer than "
                   "test ones (top-1 cos median 0.972 in a train chunk vs 0.949 in val, runs/proposals/nbr_prior_train_check.py)")
@click.option("--group-feeds", default=0, show_default=True,
              help="every split is cut into max(1, round(feeds / N)) random groups (train chunks: many; val / test: one); each group's cold "
                   "items get neighbours from the warm items of the group's OWN feeds (candidates + histories) -> per (group, item) "
                   "table rows. Mirrors how a test-sized split pool is built (density and the user's own history items in the pool; "
                   "runs/EXPERIMENTS.md 'Consequence for the trainable fill arm'); ~20000 sits between val (14.4K) and test (28.6K)")
@click.option("--temp", default=20.0, show_default=True,
              help="temperature of the neighbour weights exp(T cos); 80 is best for the post-hoc term (runs/EXPERIMENTS.md, 11-14); "
                   "the group path always uses the overflow-safe form exp(T (cos - max))")
def main(multi, out, splits, lam, min_count, twin_min, device, only, knn, numerator, global_pool, group_feeds, temp):
    t0 = time.time(); out.mkdir(parents=True, exist_ok=True); dev = torch.device(device)
    fdt = torch.float16 if dev.type == "cuda" else torch.float32   # fp16 matmul is slow on the CPU
    table_splits = [p for p in splits if not only or Path(p).name in only]
    # 1. cold items of every table split (no audience row in that split's multi table)
    per_split, cold_all = {}, []
    for path in table_splits:
        ci, hi, u, emb_idx, cat = split_items(path)
        z = np.load(f"{multi}/{Path(path).name}_i2v.npz")
        cidx, hidx, table = z["cand_idx"], z["hist_idx"], z["table"]; k = table.shape[0] - 1
        row_of = np.full(len(u), k, np.int64)
        row_of[np.searchsorted(u, ci)] = cidx; row_of[np.searchsorted(u, hi)] = hidx
        warm = row_of < k
        per_split[path] = (ci, hi, u, emb_idx, cat, row_of, warm, table)
        cold_all.append(u[~warm])
        print(f"{Path(path).name}: items {len(u)}, warm {int(warm.sum())}, cold {int((~warm).sum())} ({time.time() - t0:.0f} s)", flush=True)
    cold_items = np.unique(np.concatenate(cold_all))
    # 2. exposure sums of the cold items over the candidate lists of all splits
    S = np.zeros((len(cold_items), 128), np.float32); n = np.zeros(len(cold_items), np.int64)
    for path in splits:
        off = np.load(f"{path}/cand_off.npy"); it = np.load(f"{path}/cand_item.npy").astype(np.int64)
        feed = np.repeat(np.arange(len(off) - 1), np.diff(off))
        pos = np.minimum(np.searchsorted(cold_items, it), len(cold_items) - 1); ok = cold_items[pos] == it
        U = unit(np.load(f"{path}/user_emb.npy", mmap_mode="r"))
        A = sp.csr_matrix((np.ones(int(ok.sum()), np.float32), (pos[ok], feed[ok])), shape=(len(cold_items), len(off) - 1))
        S += np.asarray(A @ U, np.float32); n += np.bincount(pos[ok], minlength=len(cold_items))
    print(f"exposure sums for {len(cold_items)} cold items ({time.time() - t0:.0f} s); with >= {min_count} exposures {np.mean(n >= min_count):.3f}", flush=True)
    if global_pool:  # 2b. one warm pool for all splits: content (int8), category, audience (float16)
        pool_cat, pool_emb, pool_aud, seen = [], [], [], np.zeros(0, np.int64)
        for path in splits:
            if path in per_split:
                _, _, u, emb_idx, cat, row_of, _, table = per_split[path]
            else:
                ci_, hi_, u, emb_idx, cat = split_items(path)
                z = np.load(f"{multi}/{Path(path).name}_i2v.npz"); table = z["table"]; k_ = table.shape[0] - 1
                row_of = np.full(len(u), k_, np.int64); row_of[np.searchsorted(u, ci_)] = z["cand_idx"]; row_of[np.searchsorted(u, hi_)] = z["hist_idx"]
            k_ = table.shape[0] - 1
            a = table[np.minimum(row_of, k_), 64:192]
            new = (row_of < k_) & (emb_idx >= 0) & (np.linalg.norm(a.astype(np.float32), axis=1) > 0.5) & ~np.isin(u, seen)
            E = np.load(f"{path}/emb.npy", mmap_mode="r")
            pool_cat.append(cat[new]); pool_emb.append(np.asarray(E[emb_idx[new]])); pool_aud.append(a[new].astype(np.float16))
            seen = np.union1d(seen, u[new])
            print(f"  global pool += {Path(path).name}: {int(new.sum())} (total {len(seen)}) ({time.time() - t0:.0f} s)", flush=True)
        pool_cat = np.concatenate(pool_cat); pool_emb = np.concatenate(pool_emb); pool_aud = np.concatenate(pool_aud)
    # 3. per split: twins + pseudo-audience table
    for path in table_splits:
        ci, hi, u, emb_idx, cat, row_of, warm, table = per_split[path]
        E = np.load(f"{path}/emb.npy", mmap_mode="r")
        aud = table[:, 64:192]
        cold = np.flatnonzero(~warm)
        K = max(int(knn), 1)
        off = np.load(f"{path}/cand_off.npy"); hoff = np.load(f"{path}/hist_off.npy"); nfe = len(off) - 1
        if group_feeds:  # per-feed-group pools for EVERY split (val / test: one group = their own split pool, built by the same
            # code, so items without an embedding are kept out of the pool everywhere); takes precedence over --global-pool
            G = max(1, int(round(nfe / group_feeds))); fg = np.empty(nfe, np.int64)
            fg[np.random.default_rng(1234).permutation(nfe)] = np.arange(nfe) % G
            cand_g = np.repeat(fg, np.diff(off)); hist_g = np.repeat(fg, np.diff(hoff))
            cu = np.searchsorted(u, ci); hu = np.searchsorted(u, hi)
            cidx = np.full(len(ci), -1, np.int64); hidx = np.full(len(hi), -1, np.int64); parts, nrows, n_exp = [], 0, 0
            for g in range(G):
                rc = np.flatnonzero(cand_g == g); rh = np.flatnonzero(hist_g == g)
                ug = np.unique(np.concatenate([cu[rc], hu[rh]]))
                wg = ug[warm[ug] & (emb_idx[ug] >= 0)]; cg = ug[~warm[ug]]
                ce_ok = emb_idx[cg] >= 0
                nb = np.full((len(cg), K), -1, np.int64); ns = np.full((len(cg), K), -2.0, np.float32)
                if ce_ok.any() and len(wg):
                    qi = np.flatnonzero(ce_ok)
                    nb_q, ns_q = topk_search(lambda i: unit(np.asarray(E[emb_idx[cg[qi[i]]]])), cat[cg[qi]],
                                             lambda i: unit(np.asarray(E[emb_idx[wg[i]]])), cat[wg], K, dev, fdt)
                    nb[qi] = nb_q; ns[qi] = ns_q
                ok_nb = nb >= 0
                top = np.where(ok_nb, ns, -np.inf).max(1, keepdims=True); top = np.where(np.isfinite(top), top, 0.0)
                wts = np.where(ok_nb, np.exp(temp * (np.clip(ns, -1, 1) - top)), 0.0); wts = wts / np.maximum(wts.sum(1, keepdims=True), 1e-12)
                nb_rows = np.full(nb.shape, table.shape[0] - 1, np.int64)   # the multi table's last row is the zero row
                nb_rows[ok_nb] = row_of[wg[nb[ok_nb]]]
                prior = np.einsum("ik,ikd->id", wts, aud[nb_rows].astype(np.float32)).astype(np.float32)
                pc = np.searchsorted(cold_items, u[cg]); nn_ = n[pc]; has_tw = ok_nb[:, 0]
                if numerator:
                    pseudo = S[pc] + lam * has_tw[:, None] * prior; keep = (nn_ >= 1) | has_tw
                else:
                    mean_exp = S[pc] / np.maximum(nn_, 1)[:, None]; use_exp = nn_ >= min_count
                    pseudo = np.where(use_exp[:, None], (nn_[:, None] * mean_exp + lam * has_tw[:, None] * prior) / (nn_[:, None] + lam * has_tw[:, None]), prior)
                    keep = use_exp | (has_tw & (ns[:, 0] >= twin_min))
                rows_g = np.full(len(u), -1, np.int64); rows_g[cg[keep]] = nrows + np.arange(int(keep.sum()))
                nrows += int(keep.sum()); n_exp += int((keep & (nn_ >= min_count)).sum())
                parts.append((pseudo[keep] if numerator else unit(pseudo[keep])).astype(np.float16))
                cidx[rc] = rows_g[cu[rc]]; hidx[rh] = rows_g[hu[rh]]
            tab = np.vstack(parts + [np.zeros((1, 128), np.float16)]); miss = tab.shape[0] - 1
            cidx = np.where(cidx >= 0, cidx, miss).astype(np.int32); hidx = np.where(hidx >= 0, hidx, miss).astype(np.int32)
            np.savez(out / f"{Path(path).name}_i2v.npz", table=tab, cand_idx=cidx, hist_idx=hidx)
            print(f"{Path(path).name}: {G} feed groups of ~{nfe // G} feeds, pseudo rows {nrows} (with exposures {n_exp}); "
                  f"candidates with a pseudo-audience {np.mean(cidx < miss):.3f}, history events {np.mean(hidx < miss):.3f} ({time.time() - t0:.0f} s)", flush=True)
            continue
        nb_row = np.full((len(u), K), -1, np.int64); nb_sim = np.full((len(u), K), -2.0, np.float32)
        for c in np.unique(cat[cold]):
            q = cold[cat[cold] == c]
            w = np.flatnonzero(pool_cat == c) if global_pool else np.flatnonzero(warm & (cat == c))
            if len(w) == 0:
                continue
            kk = min(K, len(w))
            W = torch.from_numpy(unit(pool_emb[w] if global_pool else np.asarray(E[emb_idx[w]]))).to(dev, fdt)
            for s0 in range(0, len(q), 2048):
                qq = q[s0:s0 + 2048]
                Q = torch.from_numpy(unit(np.asarray(E[emb_idx[qq]]))).to(dev, fdt)
                best_v = torch.full((len(qq), kk), -2.0, device=dev); best_i = torch.zeros((len(qq), kk), dtype=torch.long, device=dev)
                for t in range(0, len(w), 262144):
                    sim = (Q @ W[t:t + 262144].T).float()
                    v, j = sim.topk(min(kk, sim.shape[1]), dim=1)
                    cat_v = torch.cat([best_v, v], 1); cat_i = torch.cat([best_i, j + t], 1)
                    top_v, pos = cat_v.topk(kk, dim=1)
                    best_v, best_i = top_v, torch.gather(cat_i, 1, pos)
                nb_sim[qq, :kk] = best_v.cpu().numpy(); nb_row[qq, :kk] = (w if global_pool else row_of[w])[best_i.cpu().numpy()]
        twin_row = nb_row[:, 0]; twin_cos = nb_sim[:, 0]
        pc = np.searchsorted(cold_items, u[cold]); nn_ = n[pc]
        ok_nb = nb_row[cold] >= 0
        if temp == 20.0:  # the original form (default path byte-identical)
            wts = np.where(ok_nb, np.exp(20.0 * np.clip(nb_sim[cold], -1, 1)), 0.0)
        else:
            top = np.where(ok_nb, nb_sim[cold], -np.inf).max(1, keepdims=True); top = np.where(np.isfinite(top), top, 0.0)
            wts = np.where(ok_nb, np.exp(temp * (np.clip(nb_sim[cold], -1, 1) - top)), 0.0)
        wts = wts / np.maximum(wts.sum(1, keepdims=True), 1e-12)
        src = pool_aud if global_pool else aud   # global pool: nb_row holds pool positions
        prior = np.einsum("ik,ikd->id", wts, src[np.maximum(nb_row[cold], 0)].astype(np.float32)).astype(np.float32)
        has_tw = ok_nb[:, 0]
        if numerator:  # P = S + lam * prior: GpuSplit i2v_loo removes the row's own exposure and renormalizes
            pseudo = S[pc] + lam * has_tw[:, None] * prior
            keep = (nn_ >= 1) | has_tw
        else:
            mean_exp = S[pc] / np.maximum(nn_, 1)[:, None]
            use_exp = nn_ >= min_count
            pseudo = np.where(use_exp[:, None], (nn_[:, None] * mean_exp + lam * has_tw[:, None] * prior) / (nn_[:, None] + lam * has_tw[:, None]), prior)
            keep = use_exp | (has_tw & (twin_cos[cold] >= twin_min))
        rows = np.full(len(u), -1, np.int64); rows[cold[keep]] = np.arange(int(keep.sum()))
        tab = np.vstack([(pseudo[keep] if numerator else unit(pseudo[keep])).astype(np.float16), np.zeros((1, 128), np.float16)])
        miss = tab.shape[0] - 1
        cidx = rows[np.searchsorted(u, ci)]; hidx = rows[np.searchsorted(u, hi)]
        cidx = np.where(cidx >= 0, cidx, miss).astype(np.int32); hidx = np.where(hidx >= 0, hidx, miss).astype(np.int32)
        np.savez(out / f"{Path(path).name}_i2v.npz", table=tab, cand_idx=cidx, hist_idx=hidx)
        print(f"{Path(path).name}: pseudo rows {int(keep.sum())} (with exposures {int((keep & (nn_ >= min_count)).sum())}); "
              f"candidates with a pseudo-audience {np.mean(cidx < miss):.3f}, history events {np.mean(hidx < miss):.3f} ({time.time() - t0:.0f} s)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
