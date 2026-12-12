"""Diverse DEV pool: few questions per type, many types (conversation memory + document/knowledge-base memory).

  build_diverse_pool.py prepare     pool root with the crossing questions (symlinked preps) + 2Wiki / QuALITY SEARCH
  build_diverse_pool.py facts       fact extraction for the new histories (local reader, content-addressed cache)
  build_diverse_pool.py encode      dense vectors for new chunks, facts and questions
  build_diverse_pool.py select      qids files: search set and (new benchmarks only) a disjoint screening set

Only internal SEARCH splits are read (2Wiki SEARCH-*.json; QuALITY SEARCH ids from the baseline plan). VALID/TEST/RESERVE
files are never opened.
Questions are concentrated in few histories/documents (fewer indexes, facts and vectors to build):
2Wiki (distractor setting): 2*NEW_PER_TYPE questions per type; one history = the union of their 10 context paragraphs
  (one paragraph = one "session", label = title).
QuALITY: one library of 6 SEARCH articles (one article = one "session", label = title); each question names its
  article, so the memory must first find the right article.
HaluMem / BEAM: the fewest histories (hash order) that still give every type its count; LongMemEval has one history
  per question, so it gets fewer questions. Turns of documents have role "document" (so the user-turn
store is empty for documents by construction). The session label is shown where conversation memory shows a date.
"""
import ast
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossing_screen as cs  # noqa: E402
import memspace as ms  # noqa: E402
from crossing_lib import h, make_units, order  # noqa: E402

ROOT = "/home/cks/csemem_aec/pool-diverse-20261111"
SRC = "/home/cks/csemem_aec/crossing"
WIKI = "/mnt/data2/cks/csemem-2Wiki-author-shared-manifest-20261029-v3"
QPLAN = "/mnt/data2/cks/csemem-main-baselines-QuALITY-SEARCH-20261109-v178/plan.json"
QFILE = "/home/cks/ParetoMem/assets/benchmarks/QuALITY/QuALITY.v1.0.1.htmlstripped.train"
OLD_RECORD = "/mnt/data2/cks/csemem-memspace-experiments/pop-rv-mix-20261111-v1/qids.json"
NEW_HIST = ["2Wiki-SEARCH-distractor64", "QuALITY-SEARCH-lib0"]
LETTERS = "ABCD"

# search-set questions per type (types with no headroom keep a few questions as harm guards)
OLD_COUNTS = {
    "HaluMem": {"Dynamic Update": 10, "Multi-hop Inference": 10, "Generalization & Application": 10,
                "Basic Fact Recall": 3, "Memory Boundary": 3, "Memory Conflict": 3},
    "LongMemEval": {"temporal-reasoning": 6, "knowledge-update": 6, "multi-session": 6, "abstention": 6,
                    "single-session-user": 2, "single-session-assistant": 2, "single-session-preference": 2},
    "BEAM": {"event_ordering": 8, "multi_session_reasoning": 8, "knowledge_update": 8, "temporal_reasoning": 8,
             "contradiction_resolution": 8},
}
NEW_PER_TYPE = 8  # search; plus the same number in the disjoint screening set


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def load_2wiki():
    rows = cs.jload(f"{WIKI}/SEARCH-scoring-private.json")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["type"]].append(r["_id"])
    keep = {i for ids in by.values() for i in order(ids, "diverse-2wiki")[:2 * NEW_PER_TYPE]}
    rows = [r for r in rows if r["_id"] in keep]
    paras = {}
    for r in rows:
        for title, sents in lit(r["context"]):
            text = " ".join(x.strip() for x in sents if x.strip())
            paras.setdefault((title, text), None)
    paras = sorted(paras, key=lambda x: h("2wiki-para", *x))  # deterministic, not grouped by question
    sess = [{"date": t, "turns": [{"role": "document", "text": f"{t}: {x}"}]} for t, x in paras]
    hist = {"id": NEW_HIST[0], "bench": "2Wiki", "sessions": sess}
    qs = [{"qid": h("2wiki", r["_id"]), "bench": "2Wiki", "history": hist["id"], "type": r["type"],
           "question": r["question"], "qdate": "n/a", "cutoff": len(sess) - 1, "gold": {"answer": r["answer"]}} for r in rows]
    return [hist], qs


def paragraphs(text, min_words=80):
    out, cur = [], []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        cur.append(line)
        if sum(len(x.split()) for x in cur) >= min_words:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def load_quality():
    plan = cs.jload(QPLAN)
    want = set(plan["questions"])  # "quality:<article>:<set_unique_id>:<index>"
    arts = sorted({x.split(":")[1] for x in want})
    records = collections.defaultdict(list)
    for line in open(QFILE, encoding="utf-8"):
        a = json.loads(line)
        if str(a["article_id"]) in arts:  # SEARCH articles only
            records[str(a["article_id"])].append(a)
    libs = [order(arts, "quality-lib")[:6]]
    hs, qs = [], []
    for li, lib in enumerate(libs):
        hid = NEW_HIST[1 + li]
        sess = []
        for aid in sorted(lib):
            a = records[aid][0]
            sess.append({"date": a["title"].strip(), "turns": [{"role": "document", "text": p} for p in paragraphs(a["article"])]})
        hs.append({"id": hid, "bench": "QuALITY", "sessions": sess})
        for aid in sorted(lib):
            for a in records[aid]:
                for i, q in enumerate(a["questions"]):
                    sid = f"quality:{aid}:{a['set_unique_id']}:{i:02d}"
                    if sid not in want:
                        continue
                    opts = [o.strip() for o in lit(q["options"])]
                    g = int(lit(q["gold_label"])) - 1
                    text = (f'About the story "{a["title"].strip()}": {q["question"].strip()}\nOptions:\n'
                            + "\n".join(f"({LETTERS[j]}) {o}" for j, o in enumerate(opts))
                            + "\nAnswer with the letter and text of the correct option.")
                    qs.append({"qid": h("quality", sid), "bench": "QuALITY", "history": hid,
                               "type": "hard" if str(q.get("difficult", "0")) == "1" else "easy", "question": text,
                               "qdate": "n/a", "cutoff": len(sess) - 1,
                               "gold": {"answer": f"({LETTERS[g]}) {opts[g]}", "search_id": sid}})
    return hs, qs


def prepare():
    os.makedirs(f"{ROOT}/prep", exist_ok=True)
    qs = cs.jload(f"{SRC}/questions.json")
    gold = cs.jload(f"{SRC}/gold-private.json")
    for f in os.listdir(f"{SRC}/prep"):
        dst = f"{ROOT}/prep/{f}"
        if not os.path.lexists(dst):
            os.symlink(f"{SRC}/prep/{f}", dst)
    stats = collections.Counter()
    for loader in (load_2wiki, load_quality):
        hs, new = loader()
        for hist in hs:
            turns, chunks, builds = make_units(hist, cs.tk())
            cs.jsave(f"{ROOT}/prep/{hist['id']}.json", {"id": hist["id"], "bench": hist["bench"], "turns": turns,
                                                        "chunks": chunks, "builds": builds})
            stats[hist["bench"] + ":sessions"] += len(hist["sessions"])
            stats[hist["bench"] + ":chunks"] += len(chunks)
            stats[hist["bench"] + ":builds"] += len(builds)
            stats[hist["bench"] + ":tokens"] += sum(u["n"] for u in turns)
        for q in new:
            gold[q["qid"]] = q.pop("gold")
            qs.append(q)
            stats[f"{q['bench']}/{q['type']}"] += 1
    cs.jsave(f"{ROOT}/gold-private.json", gold)
    cs.jsave(f"{ROOT}/questions.json", qs)
    print(json.dumps(dict(stats), indent=1))


def facts():
    pool = ms.Pool(ROOT)
    print(json.dumps({"fact_calls": ms.ensure_facts(pool, NEW_HIST, ms.Dispatcher())}))


def encode():
    pool = ms.Pool(ROOT)
    texts = [q["question"] for q in pool.questions.values() if q["bench"] in ("2Wiki", "QuALITY")]
    for hid in NEW_HIST:
        pr = pool.prep(hid)
        texts += [cs.chunk_dense_text(pr, c) for c in pr["chunks"]]
        texts += [f["text"] for f in ms.facts_of(pr)]
    print(json.dumps({"texts": len(texts), "new": ms.ensure_vectors(texts)}))


def select():
    pool = ms.Pool(ROOT)
    old = set(json.load(open(OLD_RECORD)))  # reuse the questions every archived design already answered
    by = collections.defaultdict(list)
    for q in pool.questions.values():
        by[(q["bench"], q["type"])].append(q["qid"])
    search, screen = [], []
    chosen = {}
    for b, counts in OLD_COUNTS.items():
        cand = [q for q in pool.questions.values() if q["bench"] == b and q["qid"] in old]
        hists = order(sorted({q["history"] for q in cand}), "diverse-hist")
        if b == "LongMemEval":
            chosen[b] = set(hists)
            continue
        for k in range(1, len(hists) + 1):  # fewest histories that still give every type its count
            hs = set(hists[:k])
            have = collections.Counter(q["type"] for q in cand if q["history"] in hs)
            if all(have[t] >= n for t, n in counts.items()):
                break
        chosen[b] = hs
    for (b, t), ids in sorted(by.items()):
        if b in OLD_COUNTS:
            n = OLD_COUNTS[b].get(t, 0)
            ids = [i for i in ids if i in old and pool.questions[i]["history"] in chosen[b]]
            search += order(ids, "diverse-search")[:n]
        else:
            o = order(ids, "diverse-search")
            search += o[:NEW_PER_TYPE]
            screen += o[NEW_PER_TYPE:2 * NEW_PER_TYPE]
    out = "/home/cks/csemem_aec/configs/memspace"
    json.dump(search, open(f"{out}/dev-diverse-search-20261111.qids.json", "w"))
    json.dump(screen, open(f"{out}/dev-diverse-screen-20261111.qids.json", "w"))
    c = collections.Counter(f"{pool.questions[q]['bench']}/{pool.questions[q]['type']}" for q in search)
    hs = collections.Counter(b for b, _ in {(pool.questions[x]["bench"], pool.questions[x]["history"]) for x in search + screen})
    print(json.dumps({"search": len(search), "screen": len(screen), "histories_per_bench": dict(hs),
                      "per_type": dict(sorted(c.items()))}, indent=1))


if __name__ == "__main__":
    {"prepare": prepare, "facts": facts, "encode": encode, "select": select}[sys.argv[1]]()
