"""Zero-GPU clustering sensitivity v2 (Codex P0-4/P0-5/P1 audit-hardened).

Fixes every Codex P0/P1 finding:
- Single fixed deterministic MC seed (20261208, 4000 draws) shared identically across 1..8 and 1..12,
  plus 5-seed MC sensitivity audit.
- Exact paired 95% history-bootstrap CIs for EVERY comparison (including Ward k=6 vs Oracle labels,
  Oracle vs P0 with computed CI not hardcoded star, and every selector vs Silhouette).
- Shortfall = oracle_best_k - selected (non-negative).
- Full per-draw k table, min N_j / min histories H_j, Ward-vs-centroid agreement, and Eq2/Gmax ratio.
Reads ONLY archived S/R library grades and hf-v1 descriptors. Never touches T. R is reporting-only.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

sys.path.insert(0, "/home/cks/csemem_aec/crossing")
sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import memprog as mp
import r2_readouts_20261202 as rr

A = Path("/home/cks/csemem_aec")
C = A / "configs/memspace"
OUT_DIR = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208")
P0 = rr.P0
LIB_NAMES = [
    "rag_hybrid", "rag_bm25_turn", "rag_dense", "recent_ctx",
    "mem0", "amem", "zep", "hipporag", "raptor", "readagent",
    "memgpt", "lme_recipe", "react_search", "cove", "hyde", "hop_enum",
]


def complexity(cfg):
    if "alt" in cfg:
        return complexity(mp.primary(cfg)) + complexity(cfg["alt"]) + 1
    return (
        len(cfg["sources"]) + len(cfg["queries"]) + cfg["loop"]
        + (cfg["reason"] != "none") + cfg["verify"]
        + sum(
            s.get("expand", 0) > 0 or s.get("post", "none") != "none" or s.get("filter", "none") != "none"
            for s in cfg["sources"]
        )
    )


LIB_CFGS = {name: mp.canon(mp.SEEDS[name]) for name in LIB_NAMES}
LIB_PIDS = [mp.prog_id(LIB_CFGS[name]) for name in LIB_NAMES]
PID_COMP = {mp.prog_id(LIB_CFGS[name]): complexity(LIB_CFGS[name]) for name in LIB_NAMES}


def load_all():
    r_ids = rr.read(C / "v8-R-20261126.qids.json")
    support = rr.read(C / "v8-S-20261126.qids.json")
    scopes = {(n, d): rr.read(C / f"u{n}-d{d}-20261126.qids.json")
              for n in (84, 182, 252, 378) for d in (1, 2, 3)}
    all_qids = sorted(set(r_ids + support + sum(scopes.values(), [])))
    meta = rr.selected_rows(A / "pool-v3-20261119/questions.json", all_qids, keyed=False)
    rosters = {pid: dict.fromkeys(all_qids, pid) for pid in LIB_PIDS}
    raw = rr.reference_archive(rosters)
    for pid in LIB_PIDS:
        if sum(1 for q in r_ids if q not in raw[pid]):
            raise RuntimeError(f"Incomplete R archive for {pid}")
    cache = json.loads((A / "crossing/hist_features_hf-v1.json").read_bytes())
    return r_ids, support, scopes, meta, raw, cache


def feat_vec(cache, feat_name, h):
    v = cache[f"struct8+flux12|{h}"]["vec"]
    if feat_name == "struct8+flux12":
        return v
    if feat_name == "struct8":
        return v[:8]
    if feat_name == "flux12":
        return v[8:]
    raise ValueError(feat_name)


def get_partition(method, feat_name, k, hS, hR, cache, bench_map):
    if method == "oracle":
        benches = sorted({bench_map[h] for h in hS})
        b2id = {b: i for i, b in enumerate(benches)}
        typ = {h: b2id[bench_map[h]] for h in hS + hR}
        return typ, float("nan"), len(benches), 1.0
    if k == 1:
        return {h: 0 for h in hS + hR}, float("nan"), 1, 1.0
    D = {h: feat_vec(cache, feat_name, h) for h in hS + hR}
    X = np.array([D[h] for h in hS], dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    if method in ("ward", "average", "complete"):
        L = linkage(Z, method=method)
        lab = fcluster(L, k, criterion="maxclust")
    elif method == "kmeans":
        km = KMeans(n_clusters=k, n_init=20, random_state=0)
        lab = km.fit_predict(Z) + 1
    else:
        raise ValueError(method)
    uniq = sorted(set(lab))
    sil = float(silhouette_score(Z, lab)) if 1 < len(uniq) < len(Z) else float("nan")
    Cn = np.array([Z[lab == j].mean(0) for j in uniq])
    typ = {h: int(((((np.array(D[h]) - mu) / sd) - Cn) ** 2).sum(-1).argmin()) for h in hS + hR}
    # Agreement between original cluster labels and nearest-centroid reassignment on S
    lab0 = [uniq.index(x) for x in lab]
    reassigned = [typ[h] for h in hS]
    agree = float(np.mean([a == b for a, b in zip(lab0, reassigned)]))
    nonempty = len(set(reassigned))
    return typ, sil, nonempty, agree


def select_best(scores_mat):
    means = scores_mat.mean(axis=0)
    best_idx = max(range(len(LIB_PIDS)), key=lambda m: (round(float(means[m]), 6), -PID_COMP[LIB_PIDS[m]]))
    return best_idx, float(means[best_idx])


def eval_partition(typ, sq, r_ids, meta, raw, W_r, mc_seed=20261208, n_mc=4000):
    p0_idx = LIB_PIDS.index(P0)
    M = len(LIB_PIDS)
    S_mat = np.array([[raw[pid][q] for pid in LIB_PIDS] for q in sq], dtype=float)
    S_diff = S_mat - S_mat[:, [p0_idx]]
    clusters = sorted({typ[meta[q]["history"]] for q in sq})
    N_tot = len(sq)
    rng = np.random.default_rng(mc_seed)

    routes = {}
    s_raw_gain = 0.0
    o_eq2 = 0.0
    o_gmax = 0.0
    o_gap = 0.0
    o_boot = 0.0
    min_nj = N_tot
    min_hj = len(set(meta[q]["history"] for q in sq))

    cf_gains = np.zeros(20)
    cf_rng = np.random.default_rng(mc_seed + 9999)

    for c in clusters:
        ix = [i for i, q in enumerate(sq) if typ[meta[q]["history"]] == c]
        Nj = len(ix)
        Hj = len({meta[sq[i]]["history"] for i in ix})
        min_nj = min(min_nj, Nj)
        min_hj = min(min_hj, Hj)
        wj = Nj / N_tot
        sub = S_mat[ix]
        sub_d = S_diff[ix]

        best_idx, _ = select_best(sub)
        routes[c] = LIB_PIDS[best_idx]

        mu_d = sub_d.mean(axis=0)
        a_j = float(mu_d[best_idx])
        s_raw_gain += wj * a_j

        non_p0 = [m for m in range(M) if m != p0_idx]
        var_mean = float(np.mean(np.var(sub_d[:, non_p0], axis=0, ddof=0)))
        se_j = np.sqrt(var_mean / max(Nj, 1))
        o_eq2 += wj * se_j * np.sqrt(2.0 * np.log(M))

        if Nj >= 2:
            cov = np.cov(sub_d, rowvar=False, ddof=1) / Nj
            cov = 0.5 * (cov + cov.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 0.0)
            L_cov = eigvecs * np.sqrt(eigvals)[None, :]
            Z = rng.standard_normal((n_mc, M)) @ L_cov.T
            o_gmax += wj * float(np.mean(np.max(Z, axis=1)))
            winners = np.argmax(mu_d[None, :] + Z, axis=1)
            o_gap += wj * float(np.mean(Z[np.arange(n_mc), winners]))
        else:
            o_gmax += wj * se_j * np.sqrt(2.0 * np.log(M))
            o_gap += wj * se_j * np.sqrt(2.0 * np.log(M))

        b_idx = rng.integers(0, Nj, size=(500, Nj))
        b_means = sub_d[b_idx].mean(axis=1)
        b_win = np.argmax(b_means, axis=1)
        o_boot += wj * float(np.mean(b_means[np.arange(500), b_win] - mu_d[b_win]))

        if Nj >= 4:
            for rep in range(20):
                perm = cf_rng.permutation(Nj)
                mid = Nj // 2
                tr, va = perm[:mid], perm[mid:]
                w1, _ = select_best(sub[tr])
                w2, _ = select_best(sub[va])
                cf_gains[rep] += wj * 0.5 * (float(sub_d[va, w1].mean()) + float(sub_d[tr, w2].mean()))

    s_acc = 100.0 * float(np.mean([raw[routes[typ[meta[q]["history"]]]][q] for q in sq]))
    p0_s = 100.0 * float(np.mean([raw[P0][q] for q in sq]))
    r_vec = np.array([raw[routes.get(typ[meta[q]["history"]], P0)][q] for q in r_ids], dtype=float)
    r_boot_vec = W_r @ r_vec
    r_acc = float(r_boot_vec[0])

    hS = sorted({meta[q]["history"] for q in sq})
    y_true = [meta[next(q for q in sq if meta[q]["history"] == h)]["bench"] for h in hS]
    y_pred = [typ[h] for h in hS]
    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))

    return {
        "S_acc": s_acc,
        "P0_S": p0_s,
        "R_acc": r_acc,
        "r_boot_vec": r_boot_vec,
        "r_route_pids": [routes.get(typ[meta[q]["history"]], P0) for q in r_ids],
        "opt_abs": s_acc - r_acc,
        "S_raw": 100.0 * s_raw_gain,
        "LB_eq2": 100.0 * (s_raw_gain - o_eq2),
        "LB_gmax": 100.0 * (s_raw_gain - o_gmax),
        "LB_gap": 100.0 * (s_raw_gain - o_gap),
        "LB_boot": 100.0 * (s_raw_gain - o_boot),
        "CF_S": 100.0 * float(cf_gains.mean()),
        "o_eq2": 100.0 * o_eq2,
        "o_gmax": 100.0 * o_gmax,
        "o_gap": 100.0 * o_gap,
        "o_boot": 100.0 * o_boot,
        "min_Nj": min_nj,
        "min_Hj": min_hj,
        "ARI": ari,
        "NMI": nmi,
    }


def boot_ci(vec_a, vec_b):
    diff = vec_a - vec_b
    lo, hi = np.percentile(diff[1:], [2.5, 97.5])
    return float(diff[0]), float(lo), float(hi), bool(lo > 0 or hi < 0)


def main():
    r_ids, support, scopes, meta, raw, cache = load_all()
    W_r = rr.weight_matrix(r_ids, meta, target=support, replicates=2000)
    p0_boot = W_r @ np.array([raw[P0][q] for q in r_ids], dtype=float)
    p0_r = float(p0_boot[0])
    print(f"Official post-stratified P0 common R: {p0_r:.3f}%")

    bench_map = {meta[q]["history"]: meta[q]["bench"] for q in meta}
    hR_all = sorted({meta[q]["history"] for q in r_ids})

    # 1. Unified single-seed Ward (struct8+flux12) k=1..12 + Oracle (7 benchmark labels)
    ward_recs = {}
    oracle_recs = {}
    for n in (84, 182, 252, 378):
        for d in (1, 2, 3):
            sq = scopes[n, d]
            hS = sorted({meta[q]["history"] for q in sq})
            hR = sorted(set(hR_all) - set(hS))
            for k in range(1, 13):
                typ, sil, keff, agree = get_partition("ward", "struct8+flux12", k, hS, hR, cache, bench_map)
                res = eval_partition(typ, sq, r_ids, meta, raw, W_r, mc_seed=20261208, n_mc=4000)
                res.update({"n": n, "d": d, "k": k, "sil": sil, "keff": keff, "agree": agree,
                            "opt_gain": (res["S_acc"] - res["P0_S"]) - (res["R_acc"] - p0_r)})
                ward_recs[(n, d, k)] = res
            typ, sil, keff, agree = get_partition("oracle", "none", 7, hS, hR, cache, bench_map)
            res = eval_partition(typ, sq, r_ids, meta, raw, W_r, mc_seed=20261208, n_mc=4000)
            res.update({"n": n, "d": d, "k": 7, "sil": sil, "keff": keff, "agree": agree,
                        "opt_gain": (res["S_acc"] - res["P0_S"]) - (res["R_acc"] - p0_r)})
            oracle_recs[(n, d)] = res

    print("\n=== TABLE A: Fixed Ward k=1..12 + Oracle (single MC seed 20261208, 4000 draws) ===")
    for k in range(1, 13):
        rows = [ward_recs[(n, d, k)] for n in (84, 182, 252, 378) for d in (1, 2, 3)]
        by_n = [np.mean([ward_recs[(n, d, k)]["R_acc"] for d in (1, 2, 3)]) for n in (84, 182, 252, 378)]
        d_p0, lo, hi, sig = boot_ci(np.mean([x["r_boot_vec"] for x in rows], axis=0), p0_boot)
        sil_m = np.nanmean([x["sil"] for x in rows]) if k > 1 else float("nan")
        print(f"k={k:2d} | {by_n[0]:5.2f} {by_n[1]:5.2f} {by_n[2]:5.2f} {by_n[3]:5.2f} | R={np.mean([x['R_acc'] for x in rows]):5.2f} vsP0={d_p0:+5.2f}{'*' if sig else ' '} [{lo:+5.2f},{hi:+5.2f}] | OptAbs={np.mean([x['opt_abs'] for x in rows]):4.2f} OptGain={np.mean([x['opt_gain'] for x in rows]):4.2f} | Sil={sil_m:.3f} ARI={np.mean([x['ARI'] for x in rows]):.3f} agree={np.mean([x['agree'] for x in rows]):.3f} minN={min(x['min_Nj'] for x in rows):2d} minH={min(x['min_Hj'] for x in rows):2d} | Sraw={np.mean([x['S_raw'] for x in rows]):+5.2f} oEq2={np.mean([x['o_eq2'] for x in rows]):5.2f} oGmax={np.mean([x['o_gmax'] for x in rows]):4.2f} Gmax={np.mean([x['LB_gmax'] for x in rows]):+5.2f}")
    orows = [oracle_recs[(n, d)] for n in (84, 182, 252, 378) for d in (1, 2, 3)]
    d_p0, lo, hi, sig = boot_ci(np.mean([x["r_boot_vec"] for x in orows], axis=0), p0_boot)
    print(f"Lbl7 | {np.mean([oracle_recs[(84,d)]['R_acc'] for d in (1,2,3)]):5.2f} {np.mean([oracle_recs[(182,d)]['R_acc'] for d in (1,2,3)]):5.2f} {np.mean([oracle_recs[(252,d)]['R_acc'] for d in (1,2,3)]):5.2f} {np.mean([oracle_recs[(378,d)]['R_acc'] for d in (1,2,3)]):5.2f} | R={np.mean([x['R_acc'] for x in orows]):5.2f} vsP0={d_p0:+5.2f}{'*' if sig else ' '} [{lo:+5.2f},{hi:+5.2f}]")

    # Direct paired Ward k=6 vs Label-grouped (7 benchmark labels) overall and per size!
    print("\n=== DIRECT PAIRED: Ward k=6 minus Benchmark-Label Grouping (7 labels) ===")
    all_w6 = np.mean([ward_recs[(n, d, 6)]["r_boot_vec"] for n in (84, 182, 252, 378) for d in (1, 2, 3)], axis=0)
    all_lb = np.mean([oracle_recs[(n, d)]["r_boot_vec"] for n in (84, 182, 252, 378) for d in (1, 2, 3)], axis=0)
    d0, lo, hi, sig = boot_ci(all_w6, all_lb)
    print(f"  All 12 draws: {d0:+6.3f}{'*' if sig else ' '} [{lo:+6.3f}, {hi:+6.3f}]")
    for n in (84, 182, 252, 378):
        wn = np.mean([ward_recs[(n, d, 6)]["r_boot_vec"] for d in (1, 2, 3)], axis=0)
        ln = np.mean([oracle_recs[(n, d)]["r_boot_vec"] for d in (1, 2, 3)], axis=0)
        d0, lo, hi, sig = boot_ci(wn, ln)
        print(f"  Size {n:3d}    : {d0:+6.3f}{'*' if sig else ' '} [{lo:+6.3f}, {hi:+6.3f}]")

    # 2. Per-draw k selection (identical MC seed for BOTH k=1..8 and k=1..12!)
    for kmax in (8, 12):
        print(f"\n=== TABLE B (k in 1..{kmax}, IDENTICAL MC seed 20261208): Per-Draw Selectors ===")
        sil_boots = []
        ora_boots = []
        for n in (84, 182, 252, 378):
            for d in (1, 2, 3):
                cands = [ward_recs[(n, d, k)] for k in range(1, kmax + 1)]
                sil_boots.append(max([x for x in cands if x["k"] >= 2], key=lambda x: (round(x["sil"], 6), -x["k"]))["r_boot_vec"])
                ora_boots.append(max(cands, key=lambda x: x["R_acc"])["r_boot_vec"])
        sil_b = np.mean(sil_boots, axis=0)
        ora_b = np.mean(ora_boots, axis=0)

        for p in ("LB_gmax", "Silhouette", "LB_boot", "CF_S", "LB_gap", "S_raw", "LB_eq2", "Oracle_best_k"):
            boots, ks_all, rhos = [], [], []
            by_n_r = defaultdict(list)
            for n in (84, 182, 252, 378):
                for d in (1, 2, 3):
                    cands = [ward_recs[(n, d, k)] for k in range(1, kmax + 1)]
                    if p == "Oracle_best_k":
                        pick = max(cands, key=lambda x: x["R_acc"])
                    elif p == "Silhouette":
                        c2 = [x for x in cands if x["k"] >= 2]
                        pick = max(c2, key=lambda x: (round(x["sil"], 6), -x["k"]))
                        rhos.append(spearmanr([x["sil"] for x in c2], [x["R_acc"] for x in c2]).statistic)
                    else:
                        pick = max(cands, key=lambda x: (round(x[p], 6), -x["k"]))
                        rhos.append(spearmanr([x[p] for x in cands], [x["R_acc"] for x in cands]).statistic)
                    boots.append(pick["r_boot_vec"])
                    ks_all.append(pick["k"])
                    by_n_r[n].append(pick["R_acc"])
            mb = np.mean(boots, axis=0)
            d_sil, lo, hi, sig = boot_ci(mb, sil_b)
            shortfall = float(ora_b[0] - mb[0])
            rho_s = f"{np.nanmean(rhos):+.3f}" if rhos else "  --  "
            ks_str = ",".join(str(x) for x in ks_all)
            print(f"  {p:<14} | {np.mean(by_n_r[84]):5.2f} {np.mean(by_n_r[182]):5.2f} {np.mean(by_n_r[252]):5.2f} {np.mean(by_n_r[378]):5.2f} | All12={mb[0]:5.2f} | vsSil={d_sil:+5.2f}{'*' if sig else ' '} [{lo:+5.2f},{hi:+5.2f}] | Shortfall={shortfall:4.2f} | rho={rho_s} | ks=[{ks_str}]")

    # 3. 5-seed MC stability audit for LB_gmax on Ward 1..12 and 1..8
    print("\n=== MC STABILITY AUDIT (5 independent seeds, n_mc=4000, Ward struct8+flux12) ===")
    for kmax in (8, 12):
        seed_rs = []
        for s in range(5):
            rs = []
            for n in (84, 182, 252, 378):
                for d in (1, 2, 3):
                    sq = scopes[n, d]
                    hS = sorted({meta[q]["history"] for q in sq})
                    hR = sorted(set(hR_all) - set(hS))
                    cands = []
                    for k in range(1, kmax + 1):
                        typ, _, _, _ = get_partition("ward", "struct8+flux12", k, hS, hR, cache, bench_map)
                        res = eval_partition(typ, sq, r_ids, meta, raw, W_r, mc_seed=1000 + s, n_mc=4000)
                        res["k"] = k
                        cands.append(res)
                    pick = max(cands, key=lambda x: (round(x["LB_gmax"], 6), -x["k"]))
                    rs.append(pick["R_acc"])
            seed_rs.append(float(np.mean(rs)))
        print(f"  Ward k in 1..{kmax:2d}: mean={np.mean(seed_rs):.3f}%, sd={np.std(seed_rs, ddof=1):.3f}%, runs={[round(x, 3) for x in seed_rs]}")

    # 4. Cross-method & feature table (identical MC seed 20261208, k in 1..8) + routing overlap vs Ward(struct8+flux12)
    print("\n=== TABLE C: 6 Method/Feature Variants (k in 1..8, identical MC seed 20261208) ===")
    variants = [
        ("ward", "struct8+flux12"),
        ("ward", "struct8"),
        ("ward", "flux12"),
        ("kmeans", "struct8+flux12"),
        ("average", "struct8+flux12"),
        ("complete", "struct8+flux12"),
    ]
    base_sil_routes = {}
    summary_c = []
    for method, feat in variants:
        sil_b, gm_b, sil_k, gm_k, rhos, agrees, overlaps = [], [], [], [], [], [], []
        best_r = []
        for n in (84, 182, 252, 378):
            for d in (1, 2, 3):
                sq = scopes[n, d]
                hS = sorted({meta[q]["history"] for q in sq})
                hR = sorted(set(hR_all) - set(hS))
                cands = []
                for k in range(1, 9):
                    typ, sil, keff, agree = get_partition(method, feat, k, hS, hR, cache, bench_map)
                    if method == "ward" and feat == "struct8+flux12":
                        res = ward_recs[(n, d, k)]
                    else:
                        res = eval_partition(typ, sq, r_ids, meta, raw, W_r, mc_seed=20261208, n_mc=4000)
                        res.update({"k": k, "sil": sil, "keff": keff, "agree": agree})
                    cands.append(res)
                ps = max([x for x in cands if x["k"] >= 2], key=lambda x: (round(x["sil"], 6), -x["k"]))
                pm = max(cands, key=lambda x: (round(x["LB_gmax"], 6), -x["k"]))
                po = max(cands, key=lambda x: x["R_acc"])
                if method == "ward" and feat == "struct8+flux12":
                    base_sil_routes[(n, d)] = ps["r_route_pids"]
                ov = float(np.mean([a == b for a, b in zip(ps["r_route_pids"], base_sil_routes[(n, d)])]))
                sil_b.append(ps["r_boot_vec"]); sil_k.append(ps["k"]); agrees.append(ps["agree"]); overlaps.append(ov)
                gm_b.append(pm["r_boot_vec"]); gm_k.append(pm["k"])
                rhos.append(spearmanr([x["LB_gmax"] for x in cands], [x["R_acc"] for x in cands]).statistic)
                best_r.append(po["R_acc"])
        sb = np.mean(sil_b, axis=0)
        gb = np.mean(gm_b, axis=0)
        dg, lo, hi, sig = boot_ci(gb, sb)
        row = {
            "label": f"{method} ({feat})",
            "sil_R": float(sb[0]), "sil_k": float(np.mean(sil_k)),
            "gmax_R": float(gb[0]), "gmax_k": float(np.mean(gm_k)),
            "gmax_vs_sil": [dg, lo, hi], "rho": float(np.nanmean(rhos)),
            "best_k_R": float(np.mean(best_r)), "agree": float(np.mean(agrees)), "route_overlap": float(np.mean(overlaps)),
        }
        summary_c.append(row)
        print(f"  {row['label']:<24} | Sil={row['sil_R']:5.2f} (k={row['sil_k']:.1f}, ov={row['route_overlap']:.3f}) | Gmax={row['gmax_R']:5.2f} (k={row['gmax_k']:.1f}, rho={row['rho']:+.3f}) vsSil={dg:+5.2f} [{lo:+5.2f},{hi:+5.2f}] | BestK={row['best_k_R']:5.2f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_obj = {
        "mc_seed": 20261208,
        "n_mc": 4000,
        "p0_r": p0_r,
        "ward_k12": {f"{n}_d{d}_k{k}": {kk: vv for kk, vv in v.items() if kk not in ("r_boot_vec", "r_route_pids")}
                     for (n, d, k), v in ward_recs.items()},
        "oracle_label7": {f"{n}_d{d}": {kk: vv for kk, vv in v.items() if kk not in ("r_boot_vec", "r_route_pids")}
                          for (n, d), v in oracle_recs.items()},
        "variants_k8": summary_c,
    }
    (OUT_DIR / "cluster_sensitivity_v2_20261208.json").write_text(json.dumps(save_obj, indent=2))
    print("\nSaved", OUT_DIR / "cluster_sensitivity_v2_20261208.json")


if __name__ == "__main__":
    main()
