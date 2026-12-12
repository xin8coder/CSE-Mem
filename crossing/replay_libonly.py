"""Step 2 of the 2026-11-19 mechanism plan, attribution only (nothing is selected on R; T is not read).
Step 1 (crossing/rules_sim_20261119.txt) showed that stricter admission rules only cost held-out gain when the
candidates are good, so per the pre-specified criterion no stricter rule is adopted.  The open question is
therefore how much of the small-S damage comes from the NEW programs a search generates (adaptive proposals,
components 1 and 3) rather than from choosing among fixed programs (component 2).
Counterfactual per finished small-S run: the same decision on the same small S, but restricted to the 16 library
programs (no evolution):
  - EvolveMem runs: the library program with the best benchmark-balanced mean on the small S, for everyone;
  - cse runs: per history type (the run's own htypes.json) the library program with the best mean on that type's
    small-S questions; P0 is in the library, so a type keeps P0 unless a library program beats it.
Writes crossing/r_small/<tag>/ like prep_r_small.py (plan entries "libonly:<run>" with a "run" field) and lists
only the (program, R question) cells the routed systems need that are not scored anywhere yet.
Usage: python -I replay_libonly.py <tag> <run> [<run> ...]"""
import collections
import json
import os
import sys

import numpy as np

X = "/mnt/data2/cks/csemem-memspace-experiments/"
A = "/home/cks/csemem_aec/"
P0 = "p502e46ee3a1"
Q = {q["qid"]: q for q in json.load(open(os.environ.get("CSE_POOL", A + "pool-v2-20261113") + "/questions.json"))}
R = json.load(open(os.environ.get("CSE_R", A + "configs/memspace/v5-R-20261116.qids.json")))
tag, runs = sys.argv[1], sys.argv[2:]
out = A + f"crossing/r_small/{tag}/"
os.makedirs(out, exist_ok=True)
lib, conf = [], {}
for run in runs:
    for line in open(X + f"mpsearch-{run}-20261118-v1/designs.jsonl"):
        x = json.loads(line, strict=False)
        conf.setdefault(x["id"], x["config"])
        if x.get("origin") == "library" and x["id"] not in lib:
            lib.append(x["id"])
assert P0 in lib and len(lib) == 16, lib
small = {run: json.load(open(X + f"mpsearch-{run}-20261118-v1/qids.json")) for run in runs}
allq = set(R) | {q for v in small.values() for q in v}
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
        if r["id"] in lib:
            sc[r["id"]].update({q: v for q, v in r["scores"].items() if q in allq})
plan, need = {}, collections.defaultdict(set)
for run in runs:
    qs = small[run]
    miss = [p for p in lib if any(q not in sc[p] for q in qs)]
    assert not miss, (run, "library programs without full small-S scores", miss)
    if run.startswith("evolvemem"):
        def bal(p):
            by = collections.defaultdict(list)
            for q in qs:
                by[Q[q]["bench"]].append(sc[p][q])
            return float(np.mean([np.mean(v) for v in by.values()]))
        best = max(lib, key=lambda p: (bal(p), p == P0))
        route = {q: best for q in R}
        plan[f"libonly:{run}"] = {"kind": "single", "program": best, "run": run, "q_best_S": bal(best),
                                  "n_new_evaluated": 0}
    else:
        ht = json.load(open(X + f"mpsearch-{run}-20261118-v1/htypes.json"))["types"]
        routes = {}
        for t in sorted(set(ht[Q[q]["history"]] for q in qs)):
            tq = [q for q in qs if ht[Q[q]["history"]] == t]
            best = max(lib, key=lambda p: (np.mean([sc[p][q] for q in tq]), p == P0))
            if best != P0:
                routes[t] = best
        route = {q: routes.get(ht[Q[q]["history"]], P0) for q in R}
        plan[f"libonly:{run}"] = {"kind": "routed", "routes": routes, "run": run, "n_new_evaluated": 0}
    plan[f"libonly:{run}"]["route_counts"] = dict(collections.Counter(route.values()))
    for q, p in route.items():
        if q not in sc[p]:
            need[p].add(q)
jobs = []
for p in sorted(need):
    json.dump(sorted(need[p]), open(out + f"qids_{p}.json", "w"))
    json.dump({f"rsmall_{p}": conf[p]}, open(out + f"progs_{p}.json", "w"), indent=1)
    jobs.append((p, len(need[p])))
plan["_jobs"] = jobs
json.dump(plan, open(out + "plan.json", "w"), indent=1)
for k, v in plan.items():
    if not k.startswith("_"):
        print(k, v.get("program") or v["routes"], v["route_counts"])
print("eval jobs (program, missing R cells):", jobs, "total", sum(j[1] for j in jobs))
