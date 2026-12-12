"""Reporting-only v5-R scores of routed systems (current tables of the paired searches) next to the baselines.
Nothing is selected on R; T is not read. Same estimator as baselines_v5r.py: 'strat' = within each benchmark
post-stratified to the v3-S question-type mix, then benchmark-balanced. CIs: 2000 bootstrap draws of users within
benchmark. Each R question is routed by the history type of its history (htypes.json of the paired runs)."""
import collections
import json

import numpy as np

X = "/mnt/data2/cks/csemem-memspace-experiments/"
C = "/home/cks/csemem_aec/configs/memspace/"
Q = {q["qid"]: q for q in json.load(open("/home/cks/csemem_aec/pool-v2-20261113/questions.json"))}
ht = json.load(open(X + "mpsearch-cse4plain-v2-g15-v3s-s1-20261117-v1/htypes.json"))["types"]
tables = {k: v["table"] for k, v in json.load(open("/home/cks/csemem_aec/crossing/routed-tables-20261118.json")).items()}
sc = collections.defaultdict(dict)
for d in ["memprog-seeds-v2R-20261113-v1", "memprog-seeds-v4Rnew-20261115-v1", "memprog-seeds-v5Rnew-core-20261116-v1",
          "memprog-seeds-v5Rnew-20261116-v1", "memprog-seeds-v5Rnew-rest-20261116-v1", "baseline-finals-v5R-20261116-v1",
          "baseline-finals-prismem-v5R-20261116-v1", "routed-evolved-v5R-20261118-v1",
          "routed-evolved-v5R-20261118-rh1", "routed-evolved-v5R-20261118-rh3", "routed-evolved-v5R-20261118-rh12",
          "routed-evolved-v5R-20261118-rh4"]:
    try:
        for line in open(X + d + "/per_question.jsonl"):
            r = json.loads(line, strict=False)
            sc[r["id"]].update(r["scores"])
    except FileNotFoundError:
        pass
P0, LME = "p502e46ee3a1", "p5f04df2098c"
# library routing = the library route every paired run starts from (table0 of the uncorrected rule on S)
LIBROUTE = {"htype=h0": "p67a54816134", "htype=h1": LME, "htype=h2": "p975cb35ec2a", "htype=h3": "pd6a11c580df",
            "htype=h4": LME}
SYSTEMS = {"P0 (hybrid RAG)": {"*": P0}, "EvolveMem": {"*": "p2666b18a671"}, "M*": {"*": "p6a5155f5c3a"},
           "PrisMem": {"*": "p12e553c6b08"},
           "library routing": LIBROUTE,
           "uncorrected (plain, interim it14)": tables["plain"],
           "lcb v2 (paused it22)": tables["lcb"], "pool_lcb (paused it11)": tables["pool"]}
qs = json.load(open(C + "v5-R-20261116.qids.json"))
S = json.load(open(C + "v3-S-20261114.qids.json"))
wS = collections.defaultdict(collections.Counter)
for q in S:
    wS[Q[q]["bench"]][Q[q]["type"]] += 1


def prog(system, q):
    t = SYSTEMS[system]
    return t["*"] if "*" in t else t.get(ht[Q[q]["history"]], P0)


need = {prog(s, q) for s in SYSTEMS for q in qs}
missing = {p: sum(q not in sc[p] for q in qs) for p in need if any(q not in sc[p] for q in qs)}
print("programs with missing R scores:", missing)
qs = [q for q in qs if all(q in sc[prog(s, q)] for s in SYSTEMS)]
bench = np.array([Q[q]["bench"] for q in qs])
typ = np.array([Q[q]["type"] for q in qs])
user = np.array([str(Q[q].get("cluster", Q[q]["history"])) for q in qs])
niche = np.array([ht[Q[q]["history"]][-2:] for q in qs])
U = {s: np.array([sc[prog(s, q)][q] for q in qs], float) for s in SYSTEMS}


def est(u, idx, only=None):
    vals = []
    for b in sorted(set(bench[idx])):
        if only and b != only:
            continue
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
full = np.arange(len(qs))
print("questions", len(qs), "users per benchmark", {b: len(v) for b, v in byb.items()})
pt = {s: est(U[s], full) for s in SYSTEMS}
print("\nv5-R strat (points); differences with 95% user-bootstrap CI")
for s in SYSTEMS:
    line = f"  {s:34s} {pt[s]:5.1f}"
    for ref in ("P0 (hybrid RAG)", "EvolveMem", "library routing"):
        if s != ref:
            d = np.array([est(U[s], ix) - est(U[ref], ix) for ix in draws])
            line += f" | vs {ref.split(' ')[0]} {pt[s] - pt[ref]:+5.1f} [{np.percentile(d, 2.5):+5.1f},{np.percentile(d, 97.5):+5.1f}]"
    print(line)
print("\nper benchmark (strat):")
for b in sorted(byb):
    print(f"  {b:12s} " + " ".join(f"{s.split(' ')[0]}={est(U[s], full, b):5.1f}" for s in SYSTEMS))
print("\nper history type (raw accuracy on R, users):")
for n in sorted(set(niche)):
    m = niche == n
    print(f"  {n} ({len(set(user[m]))} users, {int(m.sum())} q) " +
          " ".join(f"{s.split(' ')[0]}={100 * U[s][m].mean():5.1f}" for s in SYSTEMS))
