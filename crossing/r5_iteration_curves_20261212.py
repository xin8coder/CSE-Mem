"""Iteration curves of the nine R5 (CSE-Mem) runs and their single-program EvolveMem_UMSS controls.

CPU-only, read-only: archived per-round search logs and per-question search-set scores; test-set (R)
values only for the frozen final systems and anchors (no R for intermediate rounds, no selection by R,
no model calls, no T). Writes iter_20261212/iteration_curves.json; asserts endpoints against
paper-manifest-20261211.json and MATCHED_ANCHOR_20261211.json.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, "/home/cks/csemem_aec/crossing")
sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import r2_readouts_20261202 as rr  # noqa: E402

A = Path("/home/cks/csemem_aec")
C = A / "configs/memspace"
R5 = Path("/mnt/data2/cks/csemem-paper-r5-min-lf-20261208")
X = Path("/mnt/data2/cks/csemem-memspace-experiments")
OUT = R5 / "iter_20261212"
OUT.mkdir(exist_ok=True)
SIZES, DRAWS = (84, 182, 378), (1, 2, 3)
P0 = rr.P0

r_ids = rr.read(C / "v8-R-20261126.qids.json")
support = rr.read(C / "v8-S-20261126.qids.json")
scopes = {(n, d): rr.read(C / f"u{n}-d{d}-20261126.qids.json") for n in SIZES for d in DRAWS}
all_q = sorted(set(r_ids + support + sum(scopes.values(), [])))
meta = rr.selected_rows(A / "pool-v3-20261119/questions.json", all_q, keyed=False)
MAN = rr.read(R5 / "paper-manifest-20261211.json")
MA = rr.read(A / "claude_handoff/MATCHED_ANCHOR_20261211.json")


def lookup(banks, lib):
    def f(pid, q):
        v = banks.get(pid, {}).get(q)
        return lib[pid][q] if v is None else v
    return f


def system_curve(trajs, route_of, s, sw, look):
    return [float(sw @ np.array([look(trajs(route_of(q), r), q) for q in s])) for r in range(16)]


res = {"runs": {}, "niches378": {}}
for n in SIZES:
    for d in DRAWS:
        root = R5 / f"MINLF-u{n}-d{d}"
        f = rr.read(root / "frozen-S.json")
        s = scopes[n, d]
        ht = rr.read(rr.original(n, d, "cse4plain") / "htypes.json")["types"]
        sw = rr.weight_matrix(s, meta, replicates=0)[0]
        lib = rr.library(n, d, s)
        banks = defaultdict(dict)
        niches = {}
        for nd in sorted(root.glob("niche-*")):
            for pid, bank in rr.collect(nd / "per_question.jsonl", set(s)).items():
                banks[pid].update(bank)
            a = rr.read(nd / "anchor.json")
            log = list(rr.lines(nd / "search_log.jsonl"))
            assert [x["iteration"] for x in log] == list(range(1, 16)), nd
            traj = [a["program"]] + [x["best"] for x in log]
            assert traj[-1] == f["routes"][a["scope"]], (n, d, a["scope"])
            niches[a["scope"]] = {"traj": traj, "anchor": a["seed_name"],
                                  "q_best": [100 * a["mean_score_0_1"]] + [100 * x["q_best"] for x in log],
                                  "q_cand": [None] + [100 * x["q_all"] for x in log],
                                  "origin": [None] + [x["origin"].split("(")[0].split(":")[0] for x in log]}
        look = lookup(banks, lib)
        route_of = lambda q: ht[meta[q]["history"]]  # noqa: E731
        trajs = lambda scope, r: niches[scope]["traj"][r] if scope in niches else f["p0"]  # noqa: E731
        ours = system_curve(trajs, route_of, s, sw, look)
        s_p0 = float(sw @ np.array([lib[P0][q] for q in s]))
        # single-program EvolveMem_UMSS (starts from hybrid RAG)
        ed = X / f"mpsearch-evolvemem-u{n}-d{d}-20261118-v1"
        elog = list(rr.lines(ed / "search_log.jsonl"))
        assert [x["iteration"] for x in elog] == list(range(1, 16)), ed
        ebank = rr.collect(ed / "per_question.jsonl", set(s))
        etraj = [P0] + [x["best"] for x in elog]
        elook = lookup(ebank, lib)
        evo = [float(sw @ np.array([elook(etraj[r], q) for q in s])) for r in range(16)]
        # checks against archived numbers
        o = MA["optimism"]["runs"][str(n)][str(d)]
        ar = MA["anchor_router"][str(n)][str(d)]
        assert abs(ours[-1] - o["ours"]["S"]) < 1e-6, (n, d, ours[-1], o["ours"]["S"])
        assert abs(ours[0] - ar["S"]) < 1e-6, (n, d, ours[0], ar["S"])
        assert abs(s_p0 - ar["S_P0"]) < 1e-6, (n, d)
        assert abs(evo[-1] - o["E_UMSS"]["S"]) < 1e-6, (n, d, evo[-1], o["E_UMSS"]["S"])
        res["runs"][f"{n}-{d}"] = {"S_P0": s_p0, "R_P0": ar["R_P0"], "ours_S": ours, "evo_S": evo,
                                   "ours_R": o["ours"]["R"], "anchor_R": ar["R"], "evo_R": o["E_UMSS"]["R"],
                                   "changed_rounds": {sc: [r for r in range(1, 16) if v["traj"][r] != v["traj"][r - 1]]
                                                      for sc, v in niches.items()}}
        if n != 378:
            continue
        # per-niche raw accuracies on the frozen test set (reporting only)
        g = rr.read(root / "R-scores.json")
        by_niche = defaultdict(list)
        for q in r_ids:
            by_niche[ht[meta[q]["history"]]].append(q)
        for sc, v in niches.items():
            sb = Counter(meta[q]["bench"] for q in s if ht[meta[q]["history"]] == sc)
            src = "+".join(sorted(b for b, c in sb.items() if c >= 0.25 * sum(sb.values())))
            qs = by_niche[sc]
            anc = v["traj"][0]
            ra = rr.reference_archive({"a": dict.fromkeys(qs, anc), "p": dict.fromkeys(qs, P0)})
            arch, p0 = ra["a"], ra["p"]
            fin = g["scores"][v["traj"][-1]] if v["traj"][-1] != anc else arch
            assert all(q in arch and q in p0 and q in fin for q in qs), sc
            row = {"source": src, "anchor": v["anchor"], "q_best": v["q_best"], "q_cand": v["q_cand"],
                   "origin": v["origin"], "n_R": len(qs),
                   "R_P0": 100 * float(np.mean([p0[q] for q in qs])),
                   "R_anchor": 100 * float(np.mean([arch[q] for q in qs])),
                   "R_final": 100 * float(np.mean([fin[q] for q in qs])),
                   "changed": v["traj"][-1] != anc}
            if d == 1:
                ref = MA["niches_378d1"][sc.split("=")[1]]
                assert abs(row["R_anchor"] - ref["R_anchor"]) < 1e-6 and abs(row["R_final"] - ref["R_ours"]) < 1e-6, (sc, row, ref)
            res["niches378"][f"{d}:{sc}"] = row
(OUT / "iteration_curves.json").write_text(json.dumps(res, indent=1))
for k, v in res["runs"].items():
    print(k, "ours S %.2f->%.2f R %.2f | anchor R %.2f | evo S %.2f->%.2f R %.2f" % (
        v["ours_S"][0], v["ours_S"][-1], v["ours_R"], v["anchor_R"], v["evo_S"][0], v["evo_S"][-1], v["evo_R"]))
for k, v in res["niches378"].items():
    print(k, v["source"], v["anchor"], "S %.1f->%.1f" % (v["q_best"][0], v["q_best"][-1]),
          "R P0/anc/fin %.1f/%.1f/%.1f" % (v["R_P0"], v["R_anchor"], v["R_final"]))
print("ITER_OK")
