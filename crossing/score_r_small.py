"""Reporting-only v5-R scores of the small-S systems (plans from crossing/prep_r_small.py), next to the full-S
references.  Nothing is selected on R; T is not read.
For every system:
  S_small  = benchmark-balanced accuracy on the small search set it was selected on (in-sample, what the search saw);
  gain_S   = S_small - P0 on the same questions;
  R        = v5-R 'strat' estimate (same as routed_v5r.py / baselines_v5r.py);
  gain_R   = R - P0 on R;  optimism = gain_S - gain_R;
  95% user-bootstrap CI (2000 draws, users within benchmark) for R differences to P0, full-S EvolveMem and library
  routing.  Systems with R cells still missing are listed and skipped.
Usage: python -I score_r_small.py <tag> [<tag> ...]"""
import collections
import json
import os
import sys

import numpy as np

X = "/mnt/data2/cks/csemem-memspace-experiments/"
A = "/home/cks/csemem_aec/"
C = A + "configs/memspace/"
Q = {q["qid"]: q for q in json.load(open(os.environ.get("CSE_POOL", A + "pool-v2-20261113") + "/questions.json"))}
R = json.load(open(os.environ.get("CSE_R", C + "v5-R-20261116.qids.json")))
S = json.load(open(os.environ.get("CSE_S", C + "v3-S-20261114.qids.json")))
P0, LME, EVO_FULL = "p502e46ee3a1", "p5f04df2098c", "p2666b18a671"
ht_full = json.load(open(X + "mpsearch-cse4plain-v2-g15-v3s-s1-20261117-v1/htypes.json"))["types"]
LIBROUTE = {"htype=h0": "p67a54816134", "htype=h1": LME, "htype=h2": "p975cb35ec2a", "htype=h3": "pd6a11c580df",
            "htype=h4": LME}
plans = {}
for tag in sys.argv[1:]:
    if not os.path.exists(A + f"crossing/r_small/{tag}/plan.json"):
        print(f"(tag {tag}: no plan yet, skipped)")
        continue
    for k, v in json.load(open(A + f"crossing/r_small/{tag}/plan.json")).items():
        if not k.startswith("_"):
            plans[k] = v
_dr = os.environ.get("CSE_DRAWS", "1,2")
if _dr != "all":
    import re
    _keep = set(_dr.split(","))
    plans = {k: v for k, v in plans.items()
             if not re.search(r"-d(\d+)$", k) or re.search(r"-d(\d+)$", k).group(1) in _keep}
# R routing of every system: question -> program
route = {"P0 (hybrid RAG)": {q: P0 for q in R}, "EvolveMem (full S)": {q: EVO_FULL for q in R},
         "library routing (full S)": {q: LIBROUTE.get(ht_full.get(Q[q]["history"]), P0) for q in R}}
small_qids = {}
for run, p in plans.items():
    d = X + f"mpsearch-{p.get('run', run)}-20261118-v1/"
    small_qids[run] = json.load(open(d + "qids.json"))
    if p["kind"] == "single":
        route[run] = {q: p["program"] for q in R}
    else:
        ht = json.load(open(d + "htypes.json"))["types"]
        oos = set(p.get("oos", []))  # scope gate: R histories outside the evidence's support go to P0
        route[run] = {q: P0 if Q[q]["history"] in oos else p["routes"].get(ht[Q[q]["history"]], P0) for q in R}
want = {p for r in route.values() for p in r.values()}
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
        if r["id"] in want:
            sc[r["id"]].update(r["scores"])
ready = [s for s in route if all(q in sc[route[s][q]] for q in R)]
pending = [s for s in route if s not in ready]
if pending:
    print("R cells still missing for:", {s: sum(q not in sc[route[s][q]] for q in R) for s in pending})
bench = np.array([Q[q]["bench"] for q in R])
typ = np.array([Q[q]["type"] for q in R])
user = np.array([str(Q[q].get("cluster", Q[q]["history"])) for q in R])
wS = collections.defaultdict(collections.Counter)
for q in S:
    wS[Q[q]["bench"]][Q[q]["type"]] += 1
U = {s: np.array([sc[route[s][q]][q] for q in R], float) for s in ready}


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


def s_small(run, prog_of):
    """benchmark-balanced accuracy on the run's small S of a question->program map (in-sample)"""
    qs = small_qids[run]
    by = collections.defaultdict(list)
    for q in qs:
        by[Q[q]["bench"]].append(sc[prog_of(q)][q])
    return 100 * float(np.mean([np.mean(v) for v in by.values()]))


rng = np.random.default_rng(0)
byb = {b: sorted(set(user[bench == b])) for b in set(bench)}
ui = {x: np.where(user == x)[0] for x in set(user)}
draws = [np.concatenate([ui[x] for b in byb for x in rng.choice(byb[b], len(byb[b]))]) for _ in range(2000)]
full = np.arange(len(R))
pt = {s: est(U[s], full) for s in ready}
refs = [r for r in ("P0 (hybrid RAG)", "EvolveMem (full S)", "library routing (full S)") if r in ready]
print(f"\nv5-R strat, {len(R)} questions; differences with 95% user-bootstrap CI")
print(f"{'system':28s} {'R':>5s} {'S_small':>7s} {'gain_S':>6s} {'gain_R':>6s} {'optim':>6s} {'new':>4s} | diffs")
for s in ready:
    line = f"{s:28s} {pt[s]:5.1f}"
    if s in plans:
        p = plans[s]
        run = s
        if p["kind"] == "single":
            prog_of = (lambda pr: (lambda q: pr))(p["program"])
        else:
            hts = json.load(open(X + f"mpsearch-{p.get('run', run)}-20261118-v1/htypes.json"))["types"]
            prog_of = (lambda ro, h: (lambda q: ro.get(h[Q[q]["history"]], P0)))(p["routes"], hts)
        ss = s_small(run, prog_of)
        gs = ss - s_small(run, lambda q: P0)
        gr = pt[s] - pt["P0 (hybrid RAG)"]
        nnew = p.get("n_new_evaluated", 15)
        line += f" {ss:7.1f} {gs:+6.1f} {gr:+6.1f} {gs - gr:+6.1f} {nnew:4d}"
    else:
        line += " " * 33
    for ref in refs:
        if s != ref:
            d = np.array([est(U[s], ix) - est(U[ref], ix) for ix in draws])
            line += (f" | vs {ref.split(' ')[0]} {pt[s] - pt[ref]:+5.1f} "
                     f"[{np.percentile(d, 2.5):+5.1f},{np.percentile(d, 97.5):+5.1f}]")
    print(line)
print("\nnew = new programs fully evaluated during the search (budget 15; strict-screen plain runs used fewer)")

# Paired comparison with the EvolveMem baseline searched on the SAME small S (same draw), R differences with the
# same user bootstrap; pooled = mean over the draws available for both systems (joint bootstrap, R users shared).
print("\nvs EvolveMem on the same small S (R difference, 95% user-bootstrap CI)")
for meth in ("cse5", "cse4plain"):
    for size in ("small60", "small130", "small180", "small270", "small480", "small182", "small378", "small672"):
        pairs = [(f"{meth}-{size}-d{d}", f"evolvemem-{size}-d{d}") for d in (1, 2, 3)]
        pairs = [(a, b) for a, b in pairs if a in pt and b in pt]
        if not pairs:
            continue
        for a, b in pairs:
            dd = np.array([est(U[a], ix) - est(U[b], ix) for ix in draws])
            print(f"  {a:24s} - {b:24s} {pt[a] - pt[b]:+5.1f} [{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
        dd = np.array([np.mean([est(U[a], ix) - est(U[b], ix) for a, b in pairs]) for ix in draws])
        m = np.mean([pt[a] - pt[b] for a, b in pairs])
        print(f"  pooled {meth} - evolvemem on {size} ({len(pairs)} draws): {m:+5.1f} "
              f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
# EvolveMem overfitting: small-S EvolveMem vs full-S EvolveMem
print("\nEvolveMem small S vs full S (R difference)")
for size in ("small60", "small130", "small180", "small270", "small480"):
    runs = [f"evolvemem-{size}-d{d}" for d in (1, 2, 3) if f"evolvemem-{size}-d{d}" in pt]
    if runs:
        dd = np.array([np.mean([est(U[r], ix) - est(U["EvolveMem (full S)"], ix) for r in runs]) for ix in draws])
        print(f"  {size} ({len(runs)} draws): {np.mean([pt[r] for r in runs]) - pt['EvolveMem (full S)']:+5.1f} "
              f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")

# Attribution: each search vs its library-only counterfactual (same small S, same decision, no new programs).
lo = [k for k in plans if k.startswith("libonly:") and k in pt and k.split(":", 1)[1] in pt]
if lo:
    print()
    print("search minus its library-only counterfactual (R difference; >0 = the evolved programs helped)")
    for size in ("small60", "small130", "small180", "small270", "small480", "small182", "small378", "small672"):
        for meth in ("evolvemem", "cse4plain", "cse5", "cse4tie"):
            pr = [(k.split(":", 1)[1], k) for k in lo if k.split(":", 1)[1].startswith(f"{meth}-{size}")]
            pr += [(f"{meth}-{size}-d{k[-1]}", k) for k in lo if meth in ("cse5", "cse4tie") and
                   k.startswith(f"libonly:cse4plain-{size}") and f"{meth}-{size}-d{k[-1]}" in pt]
            if not pr:
                continue
            for a, b in pr:
                dd = np.array([est(U[a], ix) - est(U[b], ix) for ix in draws])
                print(f"  {a:24s} - {b:32s} {pt[a] - pt[b]:+5.1f} [{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
            dd = np.array([np.mean([est(U[a], ix) - est(U[b], ix) for a, b in pr]) for ix in draws])
            print(f"  pooled {meth} on {size} ({len(pr)}): {np.mean([pt[a] - pt[b] for a, b in pr]):+5.1f} "
                  f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")

# Scope gate: each routed search vs the same routes with out-of-scope R histories sent to P0.
sg = [k for k in plans if k.startswith("scope:") and k in pt and k.split(":", 1)[1] in pt]
if sg:
    print()
    print("scope-gated minus original (R difference; >0 = the scope gate helped)")
    for size in ("small60", "small130", "small180", "small270", "small480", "small182", "small378", "small672"):
        for meth in ("cse4plain", "cse5"):
            pr = [(k, k.split(":", 1)[1]) for k in sg if k.split(":", 1)[1].startswith(f"{meth}-{size}")]
            if not pr:
                continue
            for a, b in pr:
                dd = np.array([est(U[a], ix) - est(U[b], ix) for ix in draws])
                print(f"  {a:30s} {pt[a]:5.1f} vs {pt[b]:5.1f}: {pt[a] - pt[b]:+5.1f} "
                      f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
            dd = np.array([np.mean([est(U[a], ix) - est(U[b], ix) for a, b in pr]) for ix in draws])
            print(f"  pooled {meth} on {size} ({len(pr)}): {np.mean([pt[a] - pt[b] for a, b in pr]):+5.1f} "
                  f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")

# Scope, holding the candidate pool and the evidence fixed: library-only routing vs library-only single program on
# the same small S (both from replay_libonly.py; no evolution in either).
sc_pairs = [(f"libonly:cse4plain-{s}-d{d}", f"libonly:evolvemem-{s}-d{d}") for s in ("small180",) for d in (1, 2, 3)]
sc_pairs = [(a, b) for a, b in sc_pairs if a in pt and b in pt]
if sc_pairs:
    print()
    print("library-only: per-type routing minus one program for everyone (same pool, same small S)")
    for a, b in sc_pairs:
        dd = np.array([est(U[a], ix) - est(U[b], ix) for ix in draws])
        print(f"  {a:32s} {pt[a]:5.1f} vs {pt[b]:5.1f}: {pt[a] - pt[b]:+5.1f} "
              f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
    dd = np.array([np.mean([est(U[a], ix) - est(U[b], ix) for a, b in sc_pairs]) for ix in draws])
    print(f"  pooled ({len(sc_pairs)}): {np.mean([pt[a] - pt[b] for a, b in sc_pairs]):+5.1f} "
          f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")

# ties-pass vs strict screen on the same draw (user 2026-11-20)
tp = [(f"cse4tie-small270-d{d}", f"cse4plain-small270-d{d}") for d in (1, 2, 3)]
tp = [(a, b) for a, b in tp if a in pt and b in pt]
if tp:
    print()
    print("ties-pass minus strict screen (same draw, R difference)")
    for a, b in tp:
        dd = np.array([est(U[a], ix) - est(U[b], ix) for ix in draws])
        print(f"  {a:24s} {pt[a]:5.1f} vs {pt[b]:5.1f}: {pt[a] - pt[b]:+5.1f} "
              f"[{np.percentile(dd, 2.5):+5.1f},{np.percentile(dd, 97.5):+5.1f}]")
