"""Pool v3 (user decision 2026-11-19: add MuSiQue so that benchmarks outnumber the label-free history types).
pool-v3 = pool-v2 (prep files symlinked, questions / gold copied unchanged) + MuSiQue, built exactly like the new
2Wiki histories of pool v2 (build_pool_v2.wiki): a history is the union of the paragraphs of a group of questions,
one 'document' session per paragraph, paragraphs in hash order; questions keep the original id / answer.
Source: the HippoRAG authors' MuSiQue subset (1,000 answerable dev questions, 20 paragraphs each; the same author
source family as our 2Wiki), read as JSON (untrusted data, python -I).  The official MuSiQue archive could not be
downloaded (see benchmarks/MuSiQue/official-source-access-20261029.json), so this is NOT byte-verified official data.
11 histories x 27 questions (~540 paragraphs, about the size of a 2Wiki history): 8 -> S, 3 -> R, none -> T.
Per history, round-robin over hop counts (4hop, 3hop, 2hop first in this order): S 12, R 16 judged questions.
pool-v2 is not modified.

  build_musique_v3.py prepare | facts | timeline | encode
Writes pool-v3-20261119/{questions.json, gold-private.json, prep/} and configs/memspace/
  musique-{S,R}-20261119.qids.json, v6-S-20261119.qids.json (= v3-S + MuSiQue S), v6-R-20261119.qids.json (= v5-R + MuSiQue R)."""
import collections
import json
import os
import sys

sys.path.insert(0, "/home/cks/csemem_aec/scripts")
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import h, make_units, order  # noqa: E402

A = "/home/cks/csemem_aec/"
V2 = A + "pool-v2-20261113"
ROOT = A + "pool-v3-20261119"
C = A + "configs/memspace/"
SRC = "/mnt/data2/cks/benchmarks/MuSiQue/mirror-source-qualification-20261029-v1/HippoRAG-author-musique-subset.json"
NH, PERH = 11, 27
SPLIT = ["S"] * 8 + ["R"] * 3
PICK = {"S": 12, "R": 16}
HOPS = ["4hop", "3hop", "2hop"]


def hop(rid):
    return rid.split("__")[0][:4]


def build():
    rows = [r for r in json.load(open(SRC)) if r.get("answerable", True)]
    by = collections.defaultdict(list)
    for r in rows:
        by[hop(r["id"])].append(r["id"])
    rid = {r["id"]: r for r in rows}
    # round-robin over hop counts so every history has the same mix; NH*PERH questions in total
    seq = []
    lists = {t: order(by[t], "v3-musique") for t in HOPS}
    while len(seq) < NH * PERH and any(lists.values()):
        for t in HOPS:
            if lists[t] and len(seq) < NH * PERH:
                seq.append(lists[t].pop(0))
    groups = [seq[k::NH] for k in range(NH)]
    hs, qs = [], []
    for k, ids in enumerate(groups):
        hid = f"MuSiQue-V3-{k}"
        paras = {}
        for i in ids:
            for p in rid[i]["paragraphs"]:
                paras.setdefault((p["title"], " ".join(p["paragraph_text"].split())), None)
        paras = sorted(paras, key=lambda x: h("musique-para", *x))
        sess = [{"date": t, "turns": [{"role": "document", "text": f"{t}: {x}"}]} for t, x in paras]
        hs.append({"id": hid, "bench": "MuSiQue", "sessions": sess})
        for i in ids:
            r = rid[i]
            qs.append({"qid": h("musique", i), "bench": "MuSiQue", "history": hid, "type": hop(i),
                       "question": r["question"], "qdate": "n/a", "cutoff": len(sess) - 1, "split": SPLIT[k],
                       "cluster": hid, "gold": {"answer": r["answer"]}})
    return hs, qs


def prepare():
    hs, qs = build()
    os.makedirs(ROOT + "/prep", exist_ok=True)
    n_link = 0
    for f in os.listdir(V2 + "/prep"):
        dst = f"{ROOT}/prep/{f}"
        if not os.path.lexists(dst):
            os.symlink(os.path.realpath(f"{V2}/prep/{f}"), dst)
            n_link += 1
    tk = cs.tk()
    sizes = {}
    for hd in hs:
        dst = f"{ROOT}/prep/{hd['id']}.json"
        turns, chunks, builds = make_units(hd, tk)
        sizes[hd["id"]] = {"paragraphs": len(hd["sessions"]), "tokens": sum(u["n"] for u in turns)}
        if not os.path.exists(dst):
            cs.jsave(dst, {"id": hd["id"], "bench": hd["bench"], "turns": turns, "chunks": chunks, "builds": builds})
    Q2 = cs.jload(V2 + "/questions.json")
    G2 = cs.jload(V2 + "/gold-private.json")
    assert not any(q["bench"] == "MuSiQue" for q in Q2)
    gold = dict(G2)
    for q in qs:
        gold[q["qid"]] = q.pop("gold")
    assert len(gold) == len(G2) + len(qs), "duplicate qid"
    cs.jsave(ROOT + "/gold-private.json", gold)
    cs.jsave(ROOT + "/questions.json", Q2 + qs)
    # judged questions per split
    Q = {q["qid"]: q for q in qs}
    sel = {"S": [], "R": []}
    for hid in sorted({q["history"] for q in qs}):
        mine = [q["qid"] for q in qs if q["history"] == hid]
        sp = Q[mine[0]]["split"]
        byt = collections.defaultdict(list)
        for x in mine:
            byt[Q[x]["type"]].append(x)
        lists = {t: order(byt[t], "v3-musique-pick") for t in HOPS}
        out = []
        while len(out) < PICK[sp] and any(lists.values()):
            for t in HOPS:
                if lists[t] and len(out) < PICK[sp]:
                    out.append(lists[t].pop(0))
        sel[sp] += out
    for sp in ("S", "R"):
        json.dump(sel[sp], open(f"{C}musique-{sp}-20261119.qids.json", "w"))
    json.dump(json.load(open(C + "v3-S-20261114.qids.json")) + sel["S"], open(C + "v6-S-20261119.qids.json", "w"))
    json.dump(json.load(open(C + "v5-R-20261116.qids.json")) + sel["R"], open(C + "v6-R-20261119.qids.json", "w"))
    print(json.dumps({"linked_v2_prep": n_link, "musique_histories": sizes,
                      "musique_questions": dict(collections.Counter(q["split"] for q in qs)),
                      "judged": {s: len(v) for s, v in sel.items()},
                      "judged_types": {s: dict(collections.Counter(Q[x]["type"] for x in v)) for s, v in sel.items()}},
                     indent=1))


def mu_hists():
    return [f"MuSiQue-V3-{k}" for k in range(NH)]


def facts():
    pool = ms.Pool(ROOT)
    todo = [x for x in mu_hists() if not ms.facts_available(pool, x)]
    print(json.dumps({"need_facts": len(todo)}), flush=True)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, todo, ms.Dispatcher())}))


def timeline():
    pool = ms.Pool(ROOT)
    print(json.dumps({"timeline_calls": ms.ensure_timeline(pool, mu_hists(), ms.Dispatcher())}))


def encode():
    pool = ms.Pool(ROOT)
    hs = set(mu_hists())
    texts = [q["question"] for q in pool.questions.values() if q["history"] in hs]
    for hid in sorted(hs):
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
        texts += [u["text"] for u in pr["turns"]]
    texts = list(dict.fromkeys(texts))
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}))


if __name__ == "__main__":
    {"prepare": prepare, "facts": facts, "timeline": timeline, "encode": encode}[sys.argv[1]]()
