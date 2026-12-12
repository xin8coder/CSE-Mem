"""Prepare the one-shot v5-R evaluation of finished small-S searches (reporting only: nothing is selected or tuned
on R; T is not read).
Final system of a run:
  - EvolveMem: the best program recorded at iteration 15 (15-generation protocol), served to every R question;
  - M*: the best program (validation half) recorded at iteration 15; PrisMem: its frozen selected base;
  - cse4plain / cse5: routes.json; each R question is routed by the run's own history types (htypes.json, fitted on
    its small S; R histories assigned to the nearest centroid); types without a route get P0.
Only (program, R question) cells a system needs are evaluated; cells already scored anywhere are skipped.
Usage: python -I prep_r_small.py <tag> <run name> [<run name> ...]
Writes crossing/r_small/<tag>/{plan.json, progs_<pid>.json, qids_<pid>.json} and prints the eval jobs."""
import collections
import json
import os
import sys

X = "/mnt/data2/cks/csemem-memspace-experiments/"
A = "/home/cks/csemem_aec/"
P0 = "p502e46ee3a1"
Q = {q["qid"]: q for q in json.load(open(os.environ.get("CSE_POOL", A + "pool-v2-20261113") + "/questions.json"))}
R = json.load(open(os.environ.get("CSE_R", A + "configs/memspace/v5-R-20261116.qids.json")))
tag, runs = sys.argv[1], sys.argv[2:]
out = A + f"crossing/r_small/{tag}/"
os.makedirs(out, exist_ok=True)
plan, need, conf = {}, collections.defaultdict(set), {}
for run in runs:
    d = X + f"mpsearch-{run}-20261118-v1/"
    for line in open(d + "designs.jsonl"):
        x = json.loads(line, strict=False)
        conf.setdefault(x["id"], x["config"])
    if run.startswith("evolvemem"):
        rec = [json.loads(line, strict=False) for line in open(d + "search_log.jsonl")]
        it_ev = int(os.environ.get("EV_ITER", 15))
        reached = any(r.get("iteration") == it_ev for r in rec)
        # a failed proposal (no q_best) keeps the best of the last scored iteration (2026-11-28, u672-d1 it 15)
        rec = [r for r in rec if isinstance(r.get("iteration"), int) and r["iteration"] <= it_ev and "q_best" in r]
        assert reached and rec, f"{run}: no iteration-{it_ev} record"
        best = rec[-1]["best"]
        route = {q: best for q in R}
        plan[run] = {"kind": "single", "program": best, "q_best_S": rec[-1]["q_best"]}
    elif run.startswith("mstar"):
        rec = [json.loads(line, strict=False) for line in open(d + "search_log.jsonl")]
        rec = [r for r in rec if r.get("iteration") == 15 and "q_best_val" in r]
        assert rec, f"{run}: no iteration-15 record"
        best = rec[-1]["best"]
        route = {q: best for q in R}
        plan[run] = {"kind": "single", "program": best, "q_best_val": rec[-1]["q_best_val"]}
    elif run.startswith("prismem"):
        rec = [json.loads(line, strict=False) for line in open(d + "search_log.jsonl")]
        rec = [r for r in rec if "selected" in r]
        if not rec and os.path.exists(d + "final.json"):  # newer PrisMem runs record the frozen base in final.json
            rec = [json.load(open(d + "final.json"))]
        assert rec, f"{run}: no final selection"
        best = rec[-1]["selected"]
        route = {q: best for q in R}
        plan[run] = {"kind": "single", "program": best, "q_all_S": rec[-1].get("q_all")}
    else:
        if os.path.exists(d + "routes.json") and "SNAP_ITER" not in os.environ:
            ro = json.load(open(d + "routes.json"))
        else:  # stopped early: routing table of the last logged round
            rec = [json.loads(line, strict=False) for line in open(d + "search_log.jsonl")]
            cap = int(os.environ.get("SNAP_ITER", 10**9))  # cost-matched snapshot: last table at iteration <= cap
            rec = [r for r in rec if r.get("iteration", 0) <= cap]
            last = [r for r in rec if "table" in r][-1]
            sq = [r for r in rec if "sys_S" in r]
            ro = {"routes": last["table"], "routed_quality_S": sq[-1]["sys_S"] if sq else None,
                  "snapshot_iteration": max(r.get("iteration", 0) for r in rec),
                  "n_new": max([r["evaluated"] for r in rec if "evaluated" in r] + [16]) - 16}
            print(run, "snapshot at iteration", ro["snapshot_iteration"], file=sys.stderr)
        ht = json.load(open(d + "htypes.json"))["types"]
        route = {q: ro["routes"].get(ht[Q[q]["history"]], P0) for q in R}
        plan[run] = {"kind": "routed", "routes": ro["routes"], "routed_quality_S": ro["routed_quality_S"],
                     "n_new_evaluated": ro["n_new"] if "n_new" in ro else sum(1 for line in open(d + "designs.jsonl")) - 16,
                     "snapshot_iteration": ro.get("snapshot_iteration")}
    for q, p in route.items():
        need[p].add(q)
    plan[run]["route_counts"] = dict(collections.Counter(route.values()))
    if os.environ.get("PLAN_SUFFIX"):
        plan[run + os.environ["PLAN_SUFFIX"]] = {**plan.pop(run), "run": run}
# cells already scored anywhere
have = collections.defaultdict(set)
want = set(need)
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
            have[r["id"]].update(q for q in r["scores"] if q in need[r["id"]])
jobs = []
for p in sorted(need):
    miss = sorted(need[p] - have[p])
    if not miss:
        continue
    if p not in conf:
        print("NO CONFIG for", p, file=sys.stderr)
        continue
    json.dump(miss, open(out + f"qids_{p}.json", "w"))
    json.dump({f"rsmall_{p}": conf[p]}, open(out + f"progs_{p}.json", "w"), indent=1)
    jobs.append((p, len(miss), len(need[p])))
plan["_jobs"] = jobs
json.dump(plan, open(out + "plan.json", "w"), indent=1)
for run in runs:
    pr = plan[run + os.environ.get("PLAN_SUFFIX", "")]
    print(run, pr["kind"], pr.get("program") or pr["routes"], pr["route_counts"])
print("eval jobs (program, missing cells, needed cells):")
for j in jobs:
    print("  ", *j)
print("total missing cells", sum(j[1] for j in jobs))
