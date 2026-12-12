"""v8 main table at u378-d1 (user 2026-11-29: same-user protocol; copy of score_main378.py with v8-R, v8-S weights,
S = u378-d1, pair tags u378d1{cse,ev,lo}, M*/PrisMem b8u378{ms,pm}, ablations b8u378{nr,nc}).
Main table at experiment 2, small378-d1 (user 2026-11-23: in the style of the earlier main table, every baseline).
Reporting only: nothing is selected on R; T is not read. For every system: benchmark-balanced accuracy on the 378 search
questions (S), the R 'strat' estimate (as score_r_small.py: per benchmark post-stratified to the question-type mix of
v7-S, benchmark-balanced), per-benchmark R, difference to P0 and to CSE-Mem on R with a 95% history bootstrap
(2,000 draws, histories within benchmark). Systems with R cells still missing are reported as pending.
Selection rows use only S: 'best library program on S' (libonly plan), 'benchmark routes over the library' (best
library program per benchmark on the 378 search questions; uses benchmark labels, reference only).
Usage: python -I score_main378.py > main378.json"""
import collections
import json
import os
import sys

import numpy as np

X = "/mnt/data2/cks/csemem-memspace-experiments/"
A = "/home/cks/csemem_aec/"
C = A + "configs/memspace/"
Q = {q["qid"]: q for q in json.load(open(A + "pool-v3-20261119/questions.json"))}
R = json.load(open(C + "v8-R-20261126.qids.json"))
SV = json.load(open(C + "v8-S-20261126.qids.json"))
S = json.load(open(C + "u378-d1-20261126.qids.json"))
P0 = "p502e46ee3a1"
LIB = ["rag_hybrid", "rag_bm25_turn", "rag_dense", "recent_ctx", "mem0", "amem", "zep", "hipporag", "raptor",
       "readagent", "memgpt", "lme_recipe", "react_search", "cove", "hyde", "hop_enum"]
names = json.load(open(A + "crossing/r_small/mainu378/names.json"))  # pid -> seed name
names.update(json.load(open(A + "crossing/r_small/mainu378x/names.json")))
pid = {n: p for p, n in names.items()}
plans = {}
for tag in ("u378d1cse", "u378d1ev", "u378d1lo", "b8u378ms", "b8u378pm", "b8u378nr", "b8u378nc"):
    f = A + f"crossing/r_small/{tag}/plan.json"
    if os.path.exists(f):
        for k, v in json.load(open(f)).items():
            if not k.startswith("_"):
                plans[k] = v
sc = collections.defaultdict(dict)
for e in sorted(os.listdir(X)):
    f = X + e + "/per_question.jsonl"
    if not os.path.exists(f):
        continue
    for line in open(f):
        try:
            r = json.loads(line, strict=False)
        except ValueError:
            continue
        sc[r["id"]].update(r["scores"])
route = {}  # system -> (qid -> program), over S and R
for n in list(names.values()):
    route[f"seed:{n}"] = (lambda p: (lambda q: p))(pid[n])
for k, p in plans.items():
    run = p.get("run", k)
    if p["kind"] == "single":
        route[k] = (lambda pr: (lambda q: pr))(p["program"])
    else:
        ht = json.load(open(X + f"mpsearch-{run}-20261118-v1/htypes.json"))["types"]
        route[k] = (lambda ro, h: (lambda q: ro.get(h[Q[q]["history"]], P0)))(p["routes"], ht)
rd = X + "mpsearch-random-small378-d1-20261118-v1/search_log.jsonl"
if os.path.exists(rd):
    rec = [json.loads(line, strict=False) for line in open(rd)]
    rec = [r for r in rec if r.get("iteration") == 15 and "best" in r]
    if rec:
        route["random-small378-d1"] = (lambda pr: (lambda q: pr))(rec[-1]["best"])
# benchmark routes over the library: best library program per benchmark on the 378 search questions
bq = collections.defaultdict(list)
for q in S:
    bq[Q[q]["bench"]].append(q)
broute = {}
for b, qs in bq.items():
    cand = [pid[n] for n in LIB if all(q in sc[pid[n]] for q in qs)]
    broute[b] = max(cand, key=lambda p: np.mean([sc[p][q] for q in qs]))
route["bench-routes-library"] = lambda q: broute[Q[q]["bench"]]
bench = np.array([Q[q]["bench"] for q in R])
typ = np.array([Q[q]["type"] for q in R])
user = np.array([str(Q[q].get("cluster", Q[q]["history"])) for q in R])
wS = collections.defaultdict(collections.Counter)
for q in SV:
    wS[Q[q]["bench"]][Q[q]["type"]] += 1


def est(u, idx):
    vals = []
    for b in sorted(set(bench[idx])):
        ib = idx[bench[idx] == b]
        num = den = 0.0
        for t, c in wS[b].items():
            it = ib[typ[ib] == t]
            if len(it):
                num += c * u[it].mean()
                den += c
        if den:
            vals.append(num / den)
    return 100 * float(np.mean(vals))


rng = np.random.default_rng(0)
byb = {b: sorted(set(user[bench == b])) for b in set(bench)}
ui = {x: np.where(user == x)[0] for x in set(user)}
draws = [np.concatenate([ui[x] for b in byb for x in rng.choice(byb[b], len(byb[b]))]) for _ in range(2000)]
full = np.arange(len(R))
U, out = {}, {"pending": {}, "rows": {}, "bench_routes": broute}
CSE = "cse4plain-u378-d1"
for s, f in route.items():
    miss = [q for q in R if q not in sc[f(q)]]
    sS = [sc[f(q)].get(q) for q in S]
    by = collections.defaultdict(list)
    for q, v in zip(S, sS):
        if v is not None:
            by[Q[q]["bench"]].append(v)
    Sv = (100 * float(np.mean([np.mean(v) for v in by.values()]))
          if len(by) == len(bq) and all(len(by[b]) == len(bq[b]) for b in bq) else None)
    mb = {Q[q]["bench"] for q in miss}
    u = np.array([sc[f(q)].get(q, np.nan) for q in R], float)
    row = {"S": Sv, "bench": {b: est(u, np.where(bench == b)[0]) for b in sorted(set(bench)) if b not in mb}}
    if miss:
        out["pending"][s] = len(miss)
        row["pending"] = len(miss)
    else:
        U[s] = u
        row["R"] = est(u, full)
    out["rows"][s] = row
for s in U:
    row = out["rows"][s]
    for ref, key in ((f"seed:rag_hybrid", "vsP0"), (CSE, "vsCSE")):
        if ref in U and s != ref:
            d = np.array([est(U[s], ix) - est(U[ref], ix) for ix in draws])
            row[key] = [row["R"] - est(U[ref], full), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
json.dump(out, sys.stdout, indent=1)
