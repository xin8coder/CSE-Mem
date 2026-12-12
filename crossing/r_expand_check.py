"""Reporting-only check (nothing is selected on R; T not read): do the R conclusions change when R is expanded?
Programs: P0, the four library elites of the iteration-0 archive (chosen on S), and the best single library program on
S (lme_recipe). Systems: P0, best single, library routing (each R question goes to the elite of its niche).
Estimators per R version:
  raw      benchmark-balanced mean accuracy (as before)
  strat    within each benchmark, accuracy post-stratified to the v3-S type mix, then benchmark-balanced
CIs: 2000 bootstrap draws resampling users within each benchmark (types missing in a draw: weights renormalised).
R versions: v3-R (types table), v4-R, v5-R (S types only, 1328), v5-R-strict (exact-proportion subsample)."""
import collections
import json
import sys

import numpy as np

sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import memprog as mp  # noqa: E402
import memspace as ms  # noqa: E402

X = "/mnt/data2/cks/csemem-memspace-experiments/"
C = "/home/cks/csemem_aec/configs/memspace/"
P = ms.Pool("/home/cks/csemem_aec/pool-v2-20261113")
h = json.load(open(X + "mpsearch-cse4eb-g15-v3s-s1-20261115-v1/htypes.json"))["types"]
NAMES = ["rag_hybrid", "rag_bm25_turn", "lme_recipe", "recent_ctx", "hop_enum"]
pid = {n: mp.prog_id(mp.canon(mp.SEEDS[n])) for n in NAMES}
sc = collections.defaultdict(dict)
for d in ("memprog-seeds-v2R-20261113-v1", "memprog-seeds-v4Rnew-20261115-v1", "memprog-seeds-v5Rnew-core-20261116-v1",
          "memprog-seeds-v5Rnew-20261116-v1"):
    try:
        for line in open(X + d + "/per_question.jsonl"):
            r = json.loads(line, strict=False)
            sc[r["id"]].update(r["scores"])
    except FileNotFoundError:
        pass
route = {"h0": "rag_bm25_turn", "h1": "lme_recipe", "h2": "recent_ctx", "h3": "hop_enum", "h4": "lme_recipe"}
S = json.load(open(C + "v3-S-20261114.qids.json"))
wS = collections.defaultdict(collections.Counter)
for q in S:
    wS[P.questions[q]["bench"]][P.questions[q]["type"]] += 1


def niche(q):
    return h[P.questions[q]["history"]].split("=")[-1]


def systems(qs):
    return {"P0": np.array([sc[pid["rag_hybrid"]][q] for q in qs], float),
            "best_single(lme_recipe)": np.array([sc[pid["lme_recipe"]][q] for q in qs], float),
            "library_routing": np.array([sc[pid[route[niche(q)]]][q] for q in qs], float)}


def est(u, bench, typ, user, idx, strat):
    vals = []
    for b in sorted(set(bench[idx])):
        ib = idx[bench[idx] == b]
        if strat:
            w = wS[b]
            num = den = 0.0
            for t, c in w.items():
                it = ib[typ[ib] == t]
                if len(it):
                    num += c * u[it].mean()
                    den += c
            if den:
                vals.append(num / den)
        else:
            vals.append(u[ib].mean())
    return 100 * float(np.mean(vals))


def run(name, qs):
    qs = [q for q in qs if all(q in sc[pid[n]] for n in NAMES)]
    bench = np.array([P.questions[q]["bench"] for q in qs])
    typ = np.array([P.questions[q]["type"] for q in qs])
    user = np.array([str(P.questions[q].get("cluster", P.questions[q]["history"])) for q in qs])
    sysu = systems(qs)
    rng = np.random.default_rng(0)
    byb = {b: sorted(set(user[bench == b])) for b in set(bench)}
    ui = {u: np.where(user == u)[0] for u in set(user)}
    draws = []
    for _ in range(2000):
        ix = np.concatenate([ui[u] for b in byb for u in rng.choice(byb[b], len(byb[b]))])
        draws.append(ix)
    full = np.arange(len(qs))
    out = {"questions": len(qs)}
    for strat in (False, True):
        key = "strat" if strat else "raw"
        res = {}
        for s, u in sysu.items():
            res[s] = round(est(u, bench, typ, user, full, strat), 1)
        for s in ("best_single(lme_recipe)", "library_routing"):
            d = [est(sysu[s], bench, typ, user, ix, strat) - est(sysu["P0"], bench, typ, user, ix, strat)
                 for ix in draws]
            res[s + " - P0"] = [round(res[s] - res["P0"], 1), round(float(np.percentile(d, 2.5)), 1),
                                round(float(np.percentile(d, 97.5)), 1), round(float(np.mean(np.array(d) > 0)), 3)]
        d = [est(sysu["library_routing"], bench, typ, user, ix, strat) -
             est(sysu["best_single(lme_recipe)"], bench, typ, user, ix, strat) for ix in draws]
        res["routing - best_single"] = [round(res["library_routing"] - res["best_single(lme_recipe)"], 1),
                                        round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1),
                                        round(float(np.mean(np.array(d) > 0)), 3)]
        per = {}
        for nb in sorted(set(niche(q) for q in qs)):
            m = np.array([niche(q) == nb for q in qs])
            ix = full[m]
            el = sysu["library_routing"]
            per[nb] = [round(est(sysu["P0"], bench, typ, user, ix, strat), 1), round(est(el, bench, typ, user, ix, strat), 1)]
        res["per_niche P0 -> elite"] = per
        out[key] = res
    print(name, json.dumps(out), flush=True)
    return out


R = {}
for f in ("v3-R-20261114", "v4-R-20261115", "v5-R-20261116", "v5-R-strict-20261116"):
    R[f] = run(f, json.load(open(C + f + ".qids.json")))
json.dump(R, open("/home/cks/csemem_aec/crossing/r_expand_check.json", "w"), indent=1)
