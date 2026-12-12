"""Reporting-only (nothing selected on R; T not read): v5-R scores of the baselines' final programs next to P0, the best
single library program on S (lme_recipe) and library routing. Estimator 'strat' as in r_expand_check.py: within each
benchmark post-stratified to the v3-S type mix, then benchmark-balanced; 'raw' = benchmark-balanced mean.
CIs: 2000 bootstrap draws resampling users within each benchmark.  usage: python baselines_v5r.py [extra_exp_dir ...]"""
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
DIRS = ["memprog-seeds-v2R-20261113-v1", "memprog-seeds-v4Rnew-20261115-v1", "memprog-seeds-v5Rnew-core-20261116-v1",
        "memprog-seeds-v5Rnew-20261116-v1", "baseline-finals-v5R-20261116-v1"] + sys.argv[1:]
for d in DIRS:
    try:
        for line in open(X + d + "/per_question.jsonl"):
            r = json.loads(line, strict=False)
            sc[r["id"]].update(r["scores"])
    except FileNotFoundError:
        pass
BASE = {"EvolveMem": "p2666b18a671", "M*": "p6a5155f5c3a", "PrisMem": "p12e553c6b08"}
route = {"h0": "rag_bm25_turn", "h1": "lme_recipe", "h2": "recent_ctx", "h3": "hop_enum", "h4": "lme_recipe"}
S = json.load(open(C + "v3-S-20261114.qids.json"))
wS = collections.defaultdict(collections.Counter)
for q in S:
    wS[P.questions[q]["bench"]][P.questions[q]["type"]] += 1


def niche(q):
    return h[P.questions[q]["history"]].split("=")[-1]


def est(u, bench, typ, idx, strat, only=None):
    vals = []
    for b in sorted(set(bench[idx])):
        if only and b != only:
            continue
        ib = idx[bench[idx] == b]
        if strat:
            num = den = 0.0
            for t, c in wS[b].items():
                it = ib[typ[ib] == t]
                if len(it):
                    num += c * u[it].mean()
                    den += c
            if den:
                vals.append(num / den)
        else:
            vals.append(u[ib].mean())
    return 100 * float(np.mean(vals))


qs = json.load(open(C + "v5-R-20261116.qids.json"))
ids = {n: pid[n] for n in NAMES}
ids.update({k: v for k, v in BASE.items() if v and v in sc})
qs = [q for q in qs if all(q in sc[p] for p in ids.values())]
bench = np.array([P.questions[q]["bench"] for q in qs])
typ = np.array([P.questions[q]["type"] for q in qs])
user = np.array([str(P.questions[q].get("cluster", P.questions[q]["history"])) for q in qs])
sysu = {"P0": np.array([sc[pid["rag_hybrid"]][q] for q in qs], float),
        "best_single(lme_recipe)": np.array([sc[pid["lme_recipe"]][q] for q in qs], float),
        "library_routing": np.array([sc[pid[route[niche(q)]]][q] for q in qs], float)}
for k, v in BASE.items():
    if v and v in sc:
        sysu[k] = np.array([sc[v][q] for q in qs], float)
rng = np.random.default_rng(0)
byb = {b: sorted(set(user[bench == b])) for b in set(bench)}
ui = {u: np.where(user == u)[0] for u in set(user)}
draws = [np.concatenate([ui[u] for b in byb for u in rng.choice(byb[b], len(byb[b]))]) for _ in range(2000)]
full = np.arange(len(qs))
print("questions", len(qs), "benches", sorted(byb))
for strat in (True, False):
    print("== strat" if strat else "== raw")
    pt = {s: est(u, bench, typ, full, strat) for s, u in sysu.items()}
    for s in sysu:
        line = f"{s:26s} {pt[s]:6.1f}"
        for ref in ("P0", "library_routing"):
            if s == ref:
                continue
            d = np.array([est(sysu[s], bench, typ, ix, strat) - est(sysu[ref], bench, typ, ix, strat) for ix in draws])
            line += f"   vs {ref}: {pt[s] - pt[ref]:+5.1f} [{np.percentile(d, 2.5):+5.1f},{np.percentile(d, 97.5):+5.1f}]"
        print(line)
    print("per benchmark:", {b: {s: round(est(u, bench, typ, full, strat, only=b), 1) for s, u in sysu.items()}
                             for b in sorted(byb)})
