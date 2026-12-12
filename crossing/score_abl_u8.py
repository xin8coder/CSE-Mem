"""v8 ablations per size and draw (user 2026-11-30 "补跑消融不同规模和seed", "Yes, run k=2/3").
Reporting only: nothing selected on R; T not read. For draw u<N>-d<d>: CSE-Mem (u<N>d<d>cse), EvolveMem (u<N>d<d>ev),
library routing (libonly:cse4plain, u<N>d<d>lo), P0, and every finished ablation tag b8u<N>d<d>{nr,nc,k2,k3}
(d1 at u378 uses the older tags b8u378{nr,nc}). R estimate as score_main_u8.py (v8-R, per benchmark post-stratified to
the v8-S type mix, benchmark-balanced); differences with a 95% history bootstrap (2,000 draws within benchmark).
Coverage: a system with any R cell missing is listed as pending with the count.
Usage: python -I crossing/score_abl_u8.py <N> <d>"""
import collections
import json
import os
import sys

import numpy as np

N, D = int(sys.argv[1]), int(sys.argv[2])
X = "/mnt/data2/cks/csemem-memspace-experiments/"
A = "/home/cks/csemem_aec/"
C = A + "configs/memspace/"
Q = {q["qid"]: q for q in json.load(open(A + "pool-v3-20261119/questions.json"))}
R = json.load(open(C + "v8-R-20261126.qids.json"))
SV = json.load(open(C + "v8-S-20261126.qids.json"))
S = json.load(open(C + f"u{N}-d{D}-20261126.qids.json"))
P0 = "p502e46ee3a1"
abl = ["nr", "nc", "n4", "k2", "k3"]
tags = [f"u{N}d{D}cse", f"u{N}d{D}ev", f"u{N}d{D}lo"] + [f"b8u{N}d{D}{k}" for k in abl]
if N == 378 and D == 1:
    tags += ["b8u378nr", "b8u378nc"]
plans = {"P0": {"kind": "single", "program": P0}}
for tag in tags:
    f = A + f"crossing/r_small/{tag}/plan.json"
    if os.path.exists(f):
        for k, v in json.load(open(f)).items():
            if not k.startswith("_"):
                plans[k] = v
want = {f"cse4plain-u{N}-d{D}": "CSE-Mem", f"evolvemem-u{N}-d{D}": "EvolveMem",
        f"libonly:cse4plain-u{N}-d{D}": "library routing", "P0": "P0",
        f"cse4noroute-u{N}-d{D}": "w/o niches", f"cse4nocross-u{N}-d{D}": "w/o crossover",
        f"cse4nocross4-u{N}-d{D}": "w/o cross, 4 refl",
        f"cse4k2-u{N}-d{D}": "k=2", f"cse4k3-u{N}-d{D}": "k=3"}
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
route = {}
for k, p in plans.items():
    if k not in want:
        continue
    run = p.get("run", k)
    if p["kind"] == "single":
        route[k] = (lambda pr: (lambda q: pr))(p["program"])
    else:
        ht = json.load(open(X + f"mpsearch-{run}-20261118-v1/htypes.json"))["types"]
        route[k] = (lambda ro, h: (lambda q: ro.get(h[Q[q]["history"]], P0)))(p["routes"], ht)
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
bq = collections.defaultdict(list)
for q in S:
    bq[Q[q]["bench"]].append(q)
U, rows = {}, {}
for k, f in route.items():
    miss = [q for q in R if q not in sc[f(q)]]
    by = collections.defaultdict(list)
    for q in S:
        v = sc[f(q)].get(q)
        if v is not None:
            by[Q[q]["bench"]].append(v)
    Sv = (100 * float(np.mean([np.mean(v) for v in by.values()]))
          if len(by) == len(bq) and all(len(by[b]) == len(bq[b]) for b in bq) else None)
    row = {"S": Sv, "programs": len({f(q) for q in R})}
    if miss:
        row["pending"] = len(miss)
    else:
        U[k] = np.array([sc[f(q)][q] for q in R], float)
        row["R"] = est(U[k], full)
    rows[k] = row
refs = [(f"cse4plain-u{N}-d{D}", "vsCSE"), (f"evolvemem-u{N}-d{D}", "vsEv"), (f"libonly:cse4plain-u{N}-d{D}", "vsLib")]
for k in U:
    for ref, key in refs:
        if ref in U and ref != k:
            d = np.array([est(U[k], ix) - est(U[ref], ix) for ix in draws])
            rows[k][key] = [rows[k]["R"] - est(U[ref], full), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
print(f"v8 ablations u{N}-d{D}: R = v8-R ({len(R)} q), S = u{N}-d{D} ({len(S)} q); reporting only")
order = sorted(rows, key=lambda k: list(want).index(k))
for k in order:
    r = rows[k]
    s = f"{want[k]:16s} progs {r['programs']:2d}  S {r['S']:.1f}" if r["S"] is not None else f"{want[k]:16s} S --"
    if "pending" in r:
        print(f"{s}  R pending ({r['pending']} cells missing)")
        continue
    s += f"  R {r['R']:.1f}"
    for _, key in refs:
        if key in r:
            v = r[key]
            s += f"  {key} {v[0]:+.1f} [{v[1]:+.1f},{v[2]:+.1f}]"
    print(s)
json.dump(rows, open(A + f"claude_handoff/ABL_U8_{N}_D{D}_20261130.json", "w"), indent=1)
