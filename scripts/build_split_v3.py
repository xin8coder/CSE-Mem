"""Split v3 (2026-11-14): R unchanged; part of the never-opened T moves to S (user decision).

Rule (one rule for every multi-history benchmark): T keeps as many independent clusters as R; the remaining T clusters
move to S (hash order). LongMemEval is left as in v2 (its S already holds 157 histories; moving 99 more costs ~2 h of
fact extraction and adds no new kind of history). FactConsolidation stays T only.
Moved clusters are re-sampled with the S quota of v2 (build_pool_v2.PER[b][0], 2Wiki hard types first), so new S
questions follow the same rule as old S. Same pool root (pool-v2-20261113): content caches and rank shards are reused.
No T score is read; only the cluster membership of T question ids.

  build_split_v3.py plan | write | facts | timeline | encode
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_formal_pool as bf  # noqa: E402
import build_pool_v2 as v2  # noqa: E402
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import order  # noqa: E402

C = "/home/cks/csemem_aec/configs/memspace/"
OLD = {s: C + f"v2-{s}-20261113.qids.json" for s in "SRT"}
NEW = {s: C + f"v3-{s}-20261114.qids.json" for s in "SRT"}
MANIFEST = C + "v3-split-20261114.manifest.json"
MOVE = ("HaluMem", "PersonaMem", "LoCoMo", "2Wiki")


def build():
    pool = ms.Pool(v2.ROOT)
    Q = pool.questions
    old = {s: json.load(open(OLD[s])) for s in "SRT"}
    cl = {s: collections.defaultdict(set) for s in "SRT"}
    for s in "SRT":
        for q in old[s]:
            cl[s][Q[q]["bench"]].add(Q[q]["cluster"])
    moved, add = {}, []
    for b in MOVE:
        t = order(sorted(cl["T"][b]), "v3-move")
        k = len(t) - len(cl["R"][b])
        moved[b] = sorted(t[:max(k, 0)])
        for c in moved[b]:
            ids = [q for q, v in Q.items() if v["bench"] == b and v["cluster"] == c
                   and (b, v["type"]) not in bf.EXCLUDE_TYPES]
            add += v2.rr(ids, Q, v2.PER[b][0], v2.WIKI_HARD if b == "2Wiki" else ())
    mv = {(b, c) for b, cs_ in moved.items() for c in cs_}
    new = {"S": old["S"] + add, "R": list(old["R"]),
           "T": [q for q in old["T"] if (Q[q]["bench"], Q[q]["cluster"]) not in mv]}
    cls = {s: {(Q[q]["bench"], Q[q]["cluster"]) for q in v} for s, v in new.items()}
    assert not (cls["S"] & cls["R"]) and not (cls["S"] & cls["T"]) and not (cls["R"] & cls["T"])
    assert len(set(new["S"])) == len(new["S"])
    stats = {s: {b: {"clusters": sum(1 for x in cls[s] if x[0] == b),
                     "histories": len({Q[q]["history"] for q in v if Q[q]["bench"] == b}),
                     "questions": sum(Q[q]["bench"] == b for q in v)}
                 for b in sorted({Q[q]["bench"] for q in v})} for s, v in new.items()}
    return pool, new, moved, stats


def plan():
    _, new, moved, stats = build()
    print(json.dumps({"moved": moved, "sizes": {s: len(v) for s, v in new.items()}, "stats": stats}, indent=1))


def write():
    _, new, moved, stats = build()
    for s in "SRT":
        assert not os.path.exists(NEW[s]), NEW[s]
        json.dump(new[s], open(NEW[s], "w"))
    json.dump({"rule": "T keeps as many clusters as R; the rest of T moves to S (hash order v3-move); LME unchanged",
               "moved": moved, "sizes": {s: len(v) for s, v in new.items()}, "stats": stats},
              open(MANIFEST, "w"), indent=1)
    print(json.dumps({"written": NEW, "sizes": {s: len(v) for s, v in new.items()}}))


def new_hists(pool):
    return sorted({pool.questions[q]["history"] for s in "SR" for q in json.load(open(NEW[s]))})


def facts():
    pool = ms.Pool(v2.ROOT)
    hs = new_hists(pool)
    todo = [x for x in hs if not ms.facts_available(pool, x)]
    print(json.dumps({"histories": len(hs), "need_facts": len(todo)}), flush=True)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, todo, ms.Dispatcher())}), flush=True)


def timeline():
    pool = ms.Pool(v2.ROOT)
    print(json.dumps({"timeline_calls": ms.ensure_timeline(pool, new_hists(pool), ms.Dispatcher())}), flush=True)


def encode():
    pool = ms.Pool(v2.ROOT)
    hs = set(new_hists(pool))
    texts = [q["question"] for q in pool.questions.values() if q["history"] in hs]
    for hid in sorted(hs):
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
        texts += [u["text"] for u in pr["turns"]]
    texts = list(dict.fromkeys(texts))
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}), flush=True)


if __name__ == "__main__":
    {"plan": plan, "write": write, "facts": facts, "timeline": timeline, "encode": encode}[sys.argv[1]]()
